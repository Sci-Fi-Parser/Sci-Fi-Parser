"""Plot-area (plot box) detection for bar charts, from bar rects, rails, and tick rows.

Bars give the region a different geometry from line charts: the bars themselves must be
inside the region, their shared baseline is the bottom spine, and the chart often draws
no gridlines and no full frame at all. The method (measured on the dev split of the
real Benetech bar charts, 245 vertical + 34 horizontal, oracle OCR):

1. ``Rails`` — thin, long horizontal ink bands (a spine, gridlines, or both). A rail
   must span the bars' x range, and rails are found as a mutually-overlapping cluster
   when no bars pin that span. Rails measure the plot's left and right borders within
   a couple of pixels, and the baseline within two.
2. ``Value ticks`` — numeric tokens to the left or right of the bars' span form a
   column whose merged rows are the labelled axis ticks. The topmost row lands within
   a pixel or two of the truth's top on most charts (an axis margin above the top
   labelled tick is the exception, and nothing in the ink bounds it).
3. ``Label row`` — the row of category-label tokens below the baseline hangs under the
   category slots, so its extreme centres minus half the label pitch bound the plot
   sideways on charts whose spines and gridlines are too faint or dashed to scan.
4. Containment: the box must contain every baseline-clustered bar; the bottom edge
   stretches to the 90th-percentile bar bottom, never a single stray rect.

Per-edge evidence is recorded in ``edge_sources``: ``rail`` (a drawn axis line or
gridline), ``bars`` (the bar rectangles themselves), ``labels`` (the label-row slots),
or ``tick`` (a tick-row anchor). Rails come first, then tick rows, then labels, then
bars. A horizontal chart is analysed in the same quarter-turned frame the orientation
pass uses, and the edges are mapped back to the image afterwards. Tuned on dev only;
see the benchmark for held-out numbers.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..models import OcrBox, OcrOutput, PlotRegion
from ..normalization import parse_numeric_token
from .bars import BoundingBox
from .plot_region import _horizontal_bands, _ink_threshold

# One-line thresholds for rails, mirroring plot_region's band scan.
_BAND_MIN = 50.0
_BAND_SHARE = 0.30
# A rail is thin; a solid bar or merged text block is not.
_RAIL_MAX_THICKNESS = 8
# Bands spanning the whole image are a figure border, not a plot spine.
_BORDER_MARGIN = 6
# Cluster rule: two rails overlap when they share this much of the shorter one.
_CLUSTER_OVERLAP = 0.80
# Rails must cover the bars' span, with slack for detection edges.
_COVER_SLACK = 15.0
# Rails are merged band extents; antialiasing rounds them outward by a pixel or two
# at the left spine (measured medians on dev: -4 left, -1 right).
_LEFT_TRIM = 4.0
_RIGHT_TRIM = 1.0
# Neighbouring tick rows merge, and a rail counts as the baseline within this distance.
_ROW_MERGE = 8.0
_RAIL_NEAR_BASE = 8.0
# Bars whose bottom strays this far from the median bottom are legend squares, not bars.
_BASELINE_SLACK = 0.25
# A stray bar may not stretch the bottom alone; a tenth of them may.
_BOTTOM_QUANTILE = 0.90
# Category labels sit below the baseline, within this share of the image height.
_LABEL_WINDOW = 0.35
# Token columns within this many pixels are one tick column or one label slot.
_COLUMN_MERGE = 12.0

_EDGE_KEYS = ("left", "top", "right", "bottom")
_STRONG_SOURCES = ("rail", "bars")
# A quarter turn X' = height - y, Y' = width - x (the orientation pass's own frame)
# maps the upright edges onto the image's like this:
_UPRIGHT_TO_IMAGE_EDGES = {"left": "bottom", "top": "right", "right": "top", "bottom": "left"}

Bar = tuple[float, float, float, float]
TokenBox = tuple[str, float, float, float, float]
Box = tuple[float, float, float, float]
Span = tuple[float, float]
Band = tuple[int, int, int, int]


def _merged(values: Sequence[float], merge: float = _ROW_MERGE) -> list[float]:
    """Sort, then merge values closer than ``merge`` into running averages."""

    merged: list[float] = []
    for value in sorted(values):
        if merged and abs(value - merged[-1]) < merge:
            merged[-1] = (merged[-1] + value) / 2
        else:
            merged.append(value)
    return merged


def _band_width(band: Band) -> int:
    return band[3] - band[2]


def _overlap(first: Band, second: Band) -> int:
    return min(first[3], second[3]) - max(first[2], second[2])


def _rotated_image(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.swapaxes(image[::-1, ::-1], 0, 1))


def _rotate_box(box: OcrBox, height: int, width: int) -> OcrBox:
    """Map a box into the quarter-turned frame X' = height - y, Y' = width - x."""

    return OcrBox(
        left=height - box.bottom, top=width - box.right, right=height - box.top, bottom=width - box.left
    )


def _unrotate_box(box: OcrBox, height: int, width: int) -> OcrBox:
    return OcrBox(
        left=width - box.bottom, top=height - box.right, right=width - box.top, bottom=height - box.left
    )


def _bar_rects(bars: Sequence) -> list[Bar]:
    """(left, top, right, bottom) boxes for bar candidates or raw bounding boxes."""

    rects: list[Bar] = []
    for bar in bars:
        box = getattr(bar, "bbox", bar)
        rects.append((float(box.x), float(box.y), float(box.x + box.width), float(box.y + box.height)))
    return rects


def _rotate_rects(rects: list[Bar], height: int, width: int) -> list[Bar]:
    rotated = [
        _rotate_box(OcrBox(left=left, top=top, right=right, bottom=bottom), height, width)
        for left, top, right, bottom in rects
    ]
    return [(box.left, box.top, box.right, box.bottom) for box in rotated]


def _rotate_tokens(ocr: OcrOutput, height: int, width: int) -> list[TokenBox]:
    tokens: list[TokenBox] = []
    for token in ocr.tokens:
        box = _rotate_box(token.box, height, width)
        tokens.append((token.normalized_text, box.left, box.top, box.right, box.bottom))
    return tokens


def _baseline_bars(rects: list[Bar], height: int) -> list[Bar]:
    """Bars whose bottom agrees with the majority baseline; a lone outlier passes."""

    if not rects:
        return []
    baseline = float(np.median([rect[3] for rect in rects]))
    if baseline <= 0:
        return rects
    keep = [rect for rect in rects if abs(rect[3] - baseline) <= _BASELINE_SLACK * height]
    if len(keep) >= max(2, int(0.5 * len(rects))):
        return keep
    return rects


def _rails(bands: list[Band], bar_span: Span | None) -> list[Band]:
    """Thin bands that overlap each other, covering the bars' span when it is known."""

    thin = [band for band in bands if band[1] - band[0] <= _RAIL_MAX_THICKNESS]
    cluster: list[Band] = []
    for band in thin:
        overlap = [
            other
            for other in thin
            if other is not band
            and _overlap(band, other) >= _CLUSTER_OVERLAP * min(_band_width(band), _band_width(other))
        ]
        if len(overlap) + 1 > len(cluster):
            cluster = [band, *overlap]
    if bar_span is not None:
        cover = [
            band
            for band in cluster
            if band[2] <= bar_span[0] + _COVER_SLACK and band[3] >= bar_span[1] - _COVER_SLACK
        ]
        if cover:
            return cover
    return cluster


def _rails_span(rails: list[Band]) -> Span | None:
    if not rails:
        return None
    return float(min(rail[2] for rail in rails)), float(max(rail[3] for rail in rails))


def _value_rows(tokens: list[TokenBox], span_lo: float, span_hi: float) -> list[float]:
    """Merged rows of the numeric tick column on whichever side of the span holds more."""

    left, right = [], []
    for text, token_left, token_top, token_right, token_bottom in tokens:
        if parse_numeric_token(text) is None:
            continue
        if token_right < span_lo + 4.0:
            left.append((token_top + token_bottom) / 2)
        elif token_left > span_hi - 4.0:
            right.append((token_top + token_bottom) / 2)
    side = left if len(left) >= len(right) else right
    return _merged(side)


def _label_slot(tokens: list[TokenBox], baseline: float | None, height: int) -> Span | None:
    """The category slots' x span from the label row hanging below the baseline."""

    candidates: list[tuple[int, float, list[TokenBox]]] = []
    for row in _merged([(t + b) / 2 for _, _, t, _, b in tokens]):
        members = [token for token in tokens if abs((token[2] + token[4]) / 2 - row) <= _ROW_MERGE]
        if len(members) < 2:
            continue
        if baseline is not None and not baseline + 3.0 < row < baseline + _LABEL_WINDOW * height:
            continue
        candidates.append((len(members), -row, members))
    if not candidates:
        return None
    members = max(candidates)[2]
    columns = _merged([(left + right) / 2 for _, left, _, right, _ in members], _COLUMN_MERGE)
    if len(columns) < 2 or columns[-1] <= columns[0]:
        return None
    pitch = float(np.median(np.diff(columns)))
    if pitch <= 0:
        return None
    return columns[0] - pitch / 2, columns[-1] + pitch / 2


def _region(box: Box, sources: dict[str, str]) -> PlotRegion:
    left, top, right, bottom = box
    strength = sum(sources.get(key) in _STRONG_SOURCES for key in _EDGE_KEYS) / len(_EDGE_KEYS)
    return PlotRegion(
        box=OcrBox(left=left, top=top, right=right, bottom=bottom),
        edge_sources=sources,
        confidence=strength,
    )


def _detect_upright(
    image: np.ndarray, tokens: list[TokenBox], rects: list[Bar]
) -> tuple[Box | None, dict[str, str]]:
    """The upright frame: value ticks and label row below, bars growing up from a baseline."""

    height, width = image.shape[:2]
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = gray < _ink_threshold(gray)
    bands = [
        band
        for band in _horizontal_bands(mask, max(_BAND_MIN, _BAND_SHARE * width))
        if not (band[2] <= _BORDER_MARGIN and band[3] >= width - 1 - _BORDER_MARGIN)
    ]
    boxes = _baseline_bars(rects, height)
    baseline = float(np.median([box[3] for box in boxes])) if boxes else None
    bar_span = (min(box[0] for box in boxes), max(box[2] for box in boxes)) if boxes else None
    rails = _rails(bands, bar_span)
    slot = _label_slot(tokens, baseline, height)

    # Value-tick rows: the bars' span bounds the value columns better than the labels',
    # whose first slot can hang out past the tick column.
    rows: list[float] = []
    for span in (bar_span, _rails_span(rails)):
        if span is None:
            continue
        rows = _value_rows(tokens, span[0], span[1])
        if rows:
            break

    sources: dict[str, str] = {}

    # ---- bottom: a rail at the baseline, then the lowest tick row, then the bars ----
    tick_bottom = rows[-1] if rows else None
    near = (
        [rail for rail in rails if abs((rail[0] + rail[1]) / 2 - baseline) <= _RAIL_NEAR_BASE]
        if baseline is not None
        else []
    )
    if near:
        bottom = max((rail[0] + rail[1]) / 2 for rail in near)
        sources["bottom"] = "rail"
    elif tick_bottom is not None:
        bottom = max(tick_bottom, baseline or 0.0)
        sources["bottom"] = "tick" if baseline is None or tick_bottom >= baseline else "bars"
    elif baseline is not None:
        bottom = baseline
        sources["bottom"] = "bars"
    elif rails:
        bottom = max((rail[0] + rail[1]) / 2 for rail in rails)
        sources["bottom"] = "rail"
    else:
        return None, sources

    # ---- top: the topmost tick row, but never below the topmost rail ----
    rail_top = min(((rail[0] + rail[1]) / 2 for rail in rails), default=None)
    if rows and rows[0] < bottom - 10:
        top = rows[0]
        sources["top"] = "tick"
        if rail_top is not None and rail_top < top:
            top = rail_top
            sources["top"] = "rail"
    elif rail_top is not None:
        top = rail_top
        sources["top"] = "rail"
    else:
        return None, sources

    # ---- left and right: the rails' extent, then the label slots, then the bars ----
    if rails:
        left = min(rail[2] for rail in rails) + _LEFT_TRIM
        right = max(rail[3] for rail in rails) + _RIGHT_TRIM
        sources["left"] = sources["right"] = "rail"
    elif slot is not None:
        left, right = slot
        sources["left"] = sources["right"] = "labels"
    elif len(boxes) >= 2:
        centres = sorted((box[0] + box[2]) / 2 for box in boxes)
        pitch = float(np.median(np.diff(centres)))
        left, right = centres[0] - pitch / 2, centres[-1] + pitch / 2
        sources["left"] = sources["right"] = "bars"
    elif bar_span is not None:
        left, right = bar_span
        sources["left"] = sources["right"] = "bars"
    else:
        return None, sources

    # ---- containment: every baseline-clustered bar sits inside the box ----
    if boxes:
        left = min(left, min(box[0] for box in boxes) - 1)
        right = max(right, max(box[2] for box in boxes) + 1)
        top = min(top, min(box[1] for box in boxes) - 1)
        deep = float(np.quantile([box[3] for box in boxes], _BOTTOM_QUANTILE))
        if bottom < deep:
            bottom = deep
            sources["bottom"] = "bars"
    if not left < right or not top < bottom:
        return None, sources
    return (left, top, right, bottom), sources


def bars_from_rotated_frame(bars: Sequence, height: int, width: int) -> list[BoundingBox]:
    """Bar candidates detected in the quarter-turned frame, as boxes in the image frame.

    ``detect_bars`` drops bars wider than half the image, so a horizontal chart's bars
    are detected on the rotated image; this carries them back for callers working in
    the original frame.
    """

    out: list[BoundingBox] = []
    for bar in bars:
        box = getattr(bar, "bbox", bar)
        unrotated = _unrotate_box(
            OcrBox(
                left=float(box.x),
                top=float(box.y),
                right=float(box.x + box.width),
                bottom=float(box.y + box.height),
            ),
            height,
            width,
        )
        left, top = int(round(unrotated.left)), int(round(unrotated.top))
        right, bottom = int(round(unrotated.right)), int(round(unrotated.bottom))
        out.append(BoundingBox(x=left, y=top, width=right - left, height=bottom - top))
    return out


def detect_plot_region_for_bars(
    image: np.ndarray,
    ocr_output: OcrOutput,
    bars: Sequence,
    orientation: str,
) -> PlotRegion | None:
    """Find the plotting area of a bar chart, or report why it stayed unknown.

    ``bars`` are bar candidates or bounding boxes in the image frame, whatever
    ``detect_bars`` returned; ``orientation`` is ``"vertical"`` or ``"horizontal"``,
    saying which way the bars run. A horizontal chart is turned a quarter and analysed
    upright, so one code path covers both, and its edges are named in image terms.
    """

    height, width = image.shape[:2]
    rects = _bar_rects(bars)
    if orientation == "horizontal":
        box, sources = _detect_upright(
            _rotated_image(image),
            _rotate_tokens(ocr_output, height, width),
            _rotate_rects(rects, height, width),
        )
        if box is None:
            return None
        unrotated = _unrotate_box(OcrBox(left=box[0], top=box[1], right=box[2], bottom=box[3]), height, width)
        edges = {_UPRIGHT_TO_IMAGE_EDGES[key]: value for key, value in sources.items()}
        return _region((unrotated.left, unrotated.top, unrotated.right, unrotated.bottom), edges)
    tokens = [
        (token.normalized_text, token.box.left, token.box.top, token.box.right, token.box.bottom)
        for token in ocr_output.tokens
    ]
    box, sources = _detect_upright(image, tokens, rects)
    if box is None:
        return None
    return _region(box, sources)
