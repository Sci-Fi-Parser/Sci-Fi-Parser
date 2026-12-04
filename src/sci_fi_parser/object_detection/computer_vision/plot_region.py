"""Plot-area (plot box) detection for line charts, from drawn spines and tick rows.

Method, measured on the dev split of the real Benetech line charts (204 charts):

1. Long thin runs of ink form horizontal bands. A band whose row matches a value-tick
   row is a gridline or a spine; gridlines and spines all span the full plot width, so
   their common extent is the plot's x range even when no vertical spine is drawn.
2. The band at the lowest value-tick row is the bottom spine; the box top mirrors it.
   A band near an anchor must also span the x-label range, so a flat series line that
   happens to cross a tick row never passes as a spine.
3. A vertical band beside the leftmost x label is the left spine, which also pins the
   top and bottom through its own extent.
4. When the top has no drawn evidence at all (the axis extends above the top labelled
   tick), the first ink above the tick that is below every OCR text box bounds the data
   that forced the axis up there.

Signals take pixel-accurate evidence over label positions: on the x axis a spine beats
a tick anchor, whose centre sits tens of pixels inside the plot edge. Per-edge sources
are reported in ``edge_sources`` for diagnosis, and weak-confidence regions can be
flagged downstream. Tuned on dev only; see the benchmark for held-out numbers.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..models import OcrBox, OcrOutput, PlotRegion, RoleInferenceResult

# Ink is anything clearly darker than the image's background brightness.
_INK_BACKGROUND_MIN = 20.0
_INK_BACKGROUND_SHARE = 0.10
# A candidate line must be this long to be more than text or a data stroke.
_BAND_HORIZONTAL_SHARE = 0.30
_BAND_HORIZONTAL_MIN = 50.0
_BAND_VERTICAL_SHARE = 0.25
_BAND_VERTICAL_MIN = 35.0
# Dashes and JPEG blur leave short gaps in a drawn line.
_RUN_GAP = 3
# Neighbouring tick rows merge, and centres sit a couple of pixels off the drawn line.
_ROW_MERGE = 8.0
_ROW_EPS_MIN = 8.0
_ROW_EPS_PITCH_SHARE = 0.3
# How far below the lowest value tick the bottom spine may sit, for an axis that
# continues below its lowest labelled tick.
_BOTTOM_WINDOW_SHARE = 0.15
# How far left of the leftmost x label the left spine may sit.
_LEFT_WINDOW_MIN = 12.0
_LEFT_WINDOW_SHARE = 0.06
# A grid or spine band covers the x labels' span; a series fragment does not.
_COVER_SLACK = 15.0
# Tick marks protrude past the spine's corner, and truth boxes end at the antialiased
# spine edge, so band extents are trimmed back (measured medians on dev).
_LEFT_TRIM = 2.0
_RIGHT_TRIM = 1.0
# How far above the top tick the ink bound on the axis is searched for.
_TOP_INK_SHARE = 0.15
# Ink this close to the image rim is border noise, not data.
_RIM_MARGIN = 2
# Bands spanning the whole image are a figure border, not a plot spine.
_BORDER_MARGIN = 6

# A band is (top, bottom, x_start, x_end) for horizontal lines, and
# (left, right, y_start, y_end) for vertical ones, in pixels.
Band = tuple[int, int, int, int]
_EDGE_KEYS = ("left", "top", "right", "bottom")
_STRONG_SOURCES = ("band", "spine", "spine-ext", "ink", "cv")


def _background(gray: np.ndarray) -> float:
    return float(np.percentile(gray, 90))


def _ink_threshold(gray: np.ndarray) -> float:
    background = _background(gray)
    return background - max(_INK_BACKGROUND_MIN, _INK_BACKGROUND_SHARE * background)


def _runs(mask: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """(start, end) index pairs of True stretches, bridging gaps of ``gap`` or fewer."""

    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs = []
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev - 1 <= gap:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))
    return runs


def _horizontal_bands(mask: np.ndarray, min_len: float) -> list[Band]:
    bands: list[Band] = []
    for y in range(mask.shape[0]):
        for start, end in _runs(mask[y], _RUN_GAP):
            if end - start + 1 < min_len:
                continue
            if bands and y - bands[-1][1] <= 1 and bands[-1][2] <= end and bands[-1][3] >= start:
                top, bottom, x_start, x_end = bands[-1]
                bands[-1] = (top, y, min(x_start, start), max(x_end, end))
            else:
                bands.append((y, y, start, end))
    return bands


def _vertical_bands(mask: np.ndarray, min_len: float) -> list[Band]:
    bands: list[Band] = []
    for x in range(mask.shape[1]):
        for start, end in _runs(mask[:, x], _RUN_GAP):
            if end - start + 1 < min_len:
                continue
            if bands and x - bands[-1][1] <= 1 and bands[-1][2] <= end and bands[-1][3] >= start:
                left, right, y_start, y_end = bands[-1]
                bands[-1] = (left, x, min(y_start, start), max(y_end, end))
            else:
                bands.append((x, x, start, end))
    return bands


def _value_tick_rows(ocr: OcrOutput, roles: RoleInferenceResult) -> list[float]:
    by_role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    centres = sorted(token.box.center_y for token in ocr.tokens if by_role.get(token.token_id) == "y_tick")
    rows: list[float] = []
    for centre in centres:
        if rows and abs(centre - rows[-1]) < _ROW_MERGE:
            rows[-1] = (rows[-1] + centre) / 2
        else:
            rows.append(centre)
    return rows


def _region(
    left: float, top: float, right: float, bottom: float, sources: dict[str, str]
) -> PlotRegion | None:
    if not left < right or not top < bottom:
        return None
    confidence = sum(sources.get(key) in _STRONG_SOURCES for key in _EDGE_KEYS) / len(_EDGE_KEYS)
    return PlotRegion(
        box=OcrBox(left=left, top=top, right=right, bottom=bottom),
        edge_sources=sources,
        confidence=confidence,
    )


def _top_from_ink(
    gray: np.ndarray,
    ocr: OcrOutput,
    left: float,
    right: float,
    top: float,
    height: int,
) -> float | None:
    """The first ink above ``top`` below every OCR box: data that lifted the axis."""

    threshold = _ink_threshold(gray)
    x_lo, x_hi = int(left) + 4, int(right) - 4
    above = [
        token
        for token in ocr.tokens
        if token.box.bottom < top and token.box.right > x_lo and token.box.left < x_hi
    ]
    floor = max((int(token.box.bottom) for token in above), default=-1) + 2
    low = max(floor, int(top - _TOP_INK_SHARE * height), _RIM_MARGIN)
    high = int(top) - 1
    if low > high or x_hi - x_lo < 4:
        return None
    zone = gray[low : high + 1, x_lo:x_hi] < threshold
    rows_with_ink = np.flatnonzero(zone.any(axis=1))
    if rows_with_ink.size:
        return float(low + rows_with_ink[0])
    return None


def _region_from_image_alone(horizontal: list[Band], vertical: list[Band]) -> PlotRegion | None:
    """Without roles, trust the lowest long horizontal band crossed by a vertical one."""

    if not horizontal:
        return None
    lowest = max(horizontal, key=lambda band: (band[0] + band[1]) / 2)
    crossing = [band for band in vertical if band[2] <= (lowest[0] + lowest[1]) / 2 <= band[3]]
    left = min(crossing, key=lambda band: (band[0] + band[1]) / 2) if crossing else None
    bottom = (lowest[0] + lowest[1]) / 2
    left_x = lowest[2] if left is None else (left[0] + left[1]) / 2
    if left is not None:
        top = min(float(left[2]), float(lowest[0]))
        bottom = max(bottom, float(left[3]))
    else:
        top = float(lowest[0])
    return _region(left_x, top, float(lowest[3]), bottom, {key: "cv" for key in _EDGE_KEYS})


def detect_plot_region(image: np.ndarray, ocr: OcrOutput, roles: RoleInferenceResult) -> PlotRegion | None:
    """Find the plotting area of a line chart, or report why it stayed unknown.

    Needs the axis roles from step 1 (value-tick tokens, category-label tokens); when
    role inference found no value ticks at all, a pure image fallback is attempted.
    """

    height, width = image.shape[:2]
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    threshold = _ink_threshold(gray)
    mask = gray < threshold
    horizontal = [
        band
        for band in _horizontal_bands(mask, max(_BAND_HORIZONTAL_MIN, _BAND_HORIZONTAL_SHARE * width))
        if not (band[2] <= _BORDER_MARGIN and band[3] >= width - 1 - _BORDER_MARGIN)
    ]
    vertical = [
        band
        for band in _vertical_bands(mask, max(_BAND_VERTICAL_MIN, _BAND_VERTICAL_SHARE * height))
        if not (band[2] <= _BORDER_MARGIN and band[3] >= height - 1 - _BORDER_MARGIN)
    ]
    by_role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    value_tokens = [token for token in ocr.tokens if by_role.get(token.token_id) == "y_tick"]
    label_tokens = [token for token in ocr.tokens if by_role.get(token.token_id) == "x_label"]

    if not value_tokens:
        return _region_from_image_alone(horizontal, vertical)

    rows = _value_tick_rows(ocr, roles)
    gaps = np.diff(sorted(rows)) if len(rows) > 1 else np.array([10.0])
    row_eps = max(_ROW_EPS_MIN, _ROW_EPS_PITCH_SHARE * float(np.median(gaps)))
    anchor_bottom, anchor_top = rows[-1], rows[0]
    anchor_left = min((token.box.center_x for token in label_tokens), default=None)
    anchor_right = max((token.box.center_x for token in label_tokens), default=None)
    label_x_lo = min((token.box.left for token in label_tokens), default=None)
    label_x_hi = max((token.box.right for token in label_tokens), default=None)

    def covers_labels(band: Band, *, side: str) -> bool:
        """A grid or spine band reaches the whole label span; a series fragment does not."""

        if side == "right":
            return label_x_lo is None or band[2] <= label_x_lo + _COVER_SLACK
        if side == "left":
            return label_x_hi is None or band[3] >= label_x_hi - _COVER_SLACK
        return (label_x_lo is None or band[2] <= label_x_lo + _COVER_SLACK) and (
            label_x_hi is None or band[3] >= label_x_hi - _COVER_SLACK
        )

    def at_row(band: Band) -> bool:
        centre = (band[0] + band[1]) / 2
        return any(abs(centre - row) <= row_eps for row in rows)

    tick_bands = [band for band in horizontal if at_row(band)]
    if label_x_lo is not None and len(tick_bands) < 3:
        tick_bands = [band for band in tick_bands if covers_labels(band, side="both")]

    sources: dict[str, str] = {}

    # ---- bottom and top rows ----
    window = _BOTTOM_WINDOW_SHARE * height
    candidates = [
        band
        for band in horizontal
        if anchor_bottom - row_eps <= (band[0] + band[1]) / 2 <= anchor_bottom + window
    ]
    if candidates:
        band = max(candidates, key=lambda item: (item[0] + item[1]) / 2)
        bottom = (band[0] + band[1]) / 2
        sources["bottom"] = "band"
    else:
        bottom = anchor_bottom
        sources["bottom"] = "tick"
    candidates = [
        band for band in horizontal if anchor_top - window <= (band[0] + band[1]) / 2 <= anchor_top + row_eps
    ]
    # a title banner above the plot is ink too, but where a band spans the x labels, it is the top
    candidates = [band for band in candidates if covers_labels(band, side="both")] or candidates
    if candidates:
        band = min(candidates, key=lambda item: (item[0] + item[1]) / 2)
        top = (band[0] + band[1]) / 2
        sources["top"] = "band"
    else:
        top = anchor_top
        sources["top"] = "tick"

    # ---- left edge: a vertical spine beside the leftmost label ----
    left: Band | None = None
    if anchor_left is not None:
        candidates = [
            band
            for band in vertical
            if abs((band[0] + band[1]) / 2 - anchor_left) <= max(_LEFT_WINDOW_MIN, _LEFT_WINDOW_SHARE * width)
        ]
        if candidates:
            left = min(candidates, key=lambda item: (item[0] + item[1]) / 2)
            left_x = (left[0] + left[1]) / 2
            sources["left"] = "spine"
    if left is None:
        edge_bands = list(tick_bands)
        for edge in (bottom, top):
            edge_bands += [
                band
                for band in horizontal
                if abs((band[0] + band[1]) / 2 - edge) <= row_eps and covers_labels(band, side="left")
            ]
        starts = [band[2] + _LEFT_TRIM for band in edge_bands]
        if starts:
            left_x = min(starts)
            sources["left"] = "band"
        elif anchor_left is not None:
            left_x = anchor_left
            sources["left"] = "tick"
        elif vertical:
            left = min(vertical, key=lambda item: (item[0] + item[1]) / 2)
            left_x = (left[0] + left[1]) / 2
            sources["left"] = "spine"
        else:
            return None

    # ---- right edge: the extent of the bands that pass the label-coverage test ----
    ends = [band[3] for band in tick_bands]
    for edge in (bottom, top):
        candidates = [
            band
            for band in horizontal
            if abs((band[0] + band[1]) / 2 - edge) <= row_eps and covers_labels(band, side="right")
        ]
        ends += [band[3] for band in candidates]
    if ends:
        right_x = max(ends) + _RIGHT_TRIM
        sources["right"] = "band"
    elif anchor_right is not None:
        right_x = anchor_right
        sources["right"] = "tick"
    else:
        return None

    # ---- a drawn left spine spans the whole plot height ----
    if left is not None:
        if left[2] < top - row_eps:
            top = float(left[2])
            sources["top"] = "spine-ext"
        if left[3] > bottom + row_eps and sources["bottom"] != "band":
            bottom = float(left[3])
            sources["bottom"] = "spine-ext"

    # ---- a top known only from ticks may sit below data the axis was raised for ----
    if sources["top"] == "tick":
        stronger = _top_from_ink(gray, ocr, left_x, right_x, top, height)
        if stronger is not None:
            top = stronger
            sources["top"] = "ink"

    return _region(left_x, top, right_x, bottom, sources)
