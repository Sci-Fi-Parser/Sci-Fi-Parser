"""Read the data points of a traced line series.

Every data point of a single-series line chart sits on an x tick, so a point is read
where the trace passes its label's tick. Measured on the dev split of the real
Benetech line charts (204 charts), reading one column at the label's centre was the
weakest part of the chain (every point within 2 % of the data range: 26 % of charts
with the trace read at the true x, 20 % at the label centre), so this reads in four
steps.

1. Labels. Tokens with the x-label role form one label when roles marked them as a
   wrapped line or when they are stacked with overlapping x extents; the text is the
   lines top to bottom.
2. Tick x. Where ticks are drawn, they are the position: short strokes just below the
   plot's bottom edge or rising from it, and vertical lines inside the plot (strokes
   rising from the bottom spine raised dev ``tick_x_ok`` from 84.3 to 85.0 and test from
   84.3 to 85.8; mirrored ones on the top spine added nothing). Each label takes the nearest
   stroke within 0.35 of the label pitch; the strokes are used only when most labels
   have one and their offsets from the labels agree, otherwise the label's own anchor
   stays. Labels between two ticks have a stroke half a pitch away and so keep it.
   Rotated labels end at their tick, not at their centre: the anchor is the text's
   upper end, 0.65 text heights in from the right edge of its box (measured on dev: the
   tick lies there within a pixel in the median; the centre misses by up to 9 px).
3. Value at a tick. A straight line is fitted to the observed (never interpolated)
   trace columns on each side, out to 0.45 of the gap to the neighbouring label; a
   curved side loses its far end. Two sides that agree at the tick give their mean
   there; a side alone reads a series that starts or ends here, but only if the trace
   reaches the tick; a tick with a trace but no straight side reads the column. The
   vertex (intersection of the sides) and the ink tip of a sharp peak were measured and
   dropped: the intersection's x is off the annotated tick by 1.7 px in the median, and
   the tip, though closer per point, did not move any chart-level metric on both splits.
   Steep first and last strokes (dev: 19 charts) were no better read from the stroke end
   or from a shorter fit; their error is mostly x: one pixel of x is up to ten of y.
4. The traced centreline, simplified to its vertices, is the dense polyline. Its x maps
   through a line fitted on the reader's tick positions and the numeric labels the label
   scale kept as inliers (the scale itself is fitted on box centres, which for rotated
   text lie up to a label's width from the tick).

Pixel coordinates are row and column indices, as everywhere in the CV stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..models import (
    LineSeries,
    LineTrace,
    OcrBox,
    OcrOutput,
    OcrToken,
    PlotRegion,
    RoleInferenceResult,
    SeriesPoint,
    YCalibrationResult,
)
from ..normalization import parse_numeric_token

# A rotated label's tick sits this many text heights in from the right edge of its box.
_ROTATED_WIDTH_OVER_HEIGHT = 1.5
_ROTATED_ANCHOR_HEIGHTS = 0.65
# Stacked tokens of one label: x extents overlap by this share of the narrower one.
_STACK_OVERLAP = 0.5
# OCR boxes of a two-line label may overlap by this share of the upper line's height, as long
# as the lower line's centre sits at least _STACK_DROP of that height lower
_STACK_INTRUDE = 0.4
_STACK_DROP = 0.6
# two neighbouring date labels that OCR read as one token, e.g. "04/9912/99"
_DATE = r"\d{1,2}[/.-]\d{2}(?:[/.-]\d{2}(?:\d{2})?)?"
_RUN_TOGETHER = re.compile(rf"({_DATE})\s?({_DATE})")
# Tick evidence.
_TICK_BAND_BELOW = 2
_TICK_BAND_MAX = 8
_TICK_CONTRAST = 30.0
_TICK_INSIDE_ROWS = 3
_TICK_MIN_ROWS = 2
_GRID_CONTRAST = 8.0
_GRID_SHARE = 0.45
_STROKE_MAX_WIDTH = 4
_EVIDENCE_REACH = 0.35
_EVIDENCE_MIN_SHARE = 0.6
_EVIDENCE_MAX_SPREAD = 2.0
# Fits.
_SIDE_SPAN = 0.45
_GUARD = 1.0
_FIT_MIN_COLUMNS = 3
_FIT_MIN_SPAN = 2.0
_FIT_MAX_RMS = 0.75
_FIT_SHRINK = 0.8
_SIDES_AGREE = 1.5
_SIDE_REACH = 6.0
_END_REACH = 5.0
_END_SNAP = 0.5
# Polyline.
_POLY_TOLERANCE = 1.0
_POLY_MAX_VERTICES = 60


@dataclass
class _Label:
    text: str
    anchor: float
    tokens: list[OcrToken] = field(default_factory=list)


def _anchor(tokens: list[OcrToken]) -> float:
    """Where a label's tick is expected: its centre, or for rotated text its upper end."""

    left = min(token.box.left for token in tokens)
    right = max(token.box.right for token in tokens)
    height = next((token.text_height for token in tokens if token.text_height), None)
    if height is not None and right - left > _ROTATED_WIDTH_OVER_HEIGHT * height:
        return right - _ROTATED_ANCHOR_HEIGHTS * height
    return (left + right) / 2.0


def _stacked(first: OcrToken, second: OcrToken) -> bool:
    top, bottom = sorted((first, second), key=lambda token: token.box.center_y)
    overlap = min(top.box.right, bottom.box.right) - max(top.box.left, bottom.box.left)
    narrow = min(top.box.width, bottom.box.width)
    return (
        first.text_height is None
        and second.text_height is None
        and overlap >= _STACK_OVERLAP * narrow
        and -_STACK_INTRUDE * top.box.height <= bottom.box.top - top.box.bottom < top.box.height
        and bottom.box.center_y - top.box.center_y >= _STACK_DROP * top.box.height
    )


def _labels(ocr: OcrOutput, roles: RoleInferenceResult) -> list[_Label]:
    assignments = {assignment.token_id: assignment for assignment in roles.assignments}
    reasons = {token_id: assignment.reason for token_id, assignment in assignments.items()}
    tokens = [token for token in ocr.tokens if assignments[token.token_id].role == "x_label"]
    parent = {token.token_id: token.token_id for token in tokens}

    def find(token_id: str) -> str:
        while parent[token_id] != token_id:
            parent[token_id] = parent[parent[token_id]]
            token_id = parent[token_id]
        return token_id

    for token in tokens:
        match = re.fullmatch(r"wrapped line of x label (.+)", reasons[token.token_id])
        if match and match.group(1) in parent:
            parent[find(token.token_id)] = find(match.group(1))
    for index, first in enumerate(tokens):
        for second in tokens[index + 1 :]:
            if _stacked(first, second):
                parent[find(first.token_id)] = find(second.token_id)
    groups: dict[str, list[OcrToken]] = {}
    for token in tokens:
        groups.setdefault(find(token.token_id), []).append(token)
    widths = [
        token.box.width / len(token.normalized_text)
        for token in tokens
        if token.normalized_text and not _RUN_TOGETHER.fullmatch(token.normalized_text)
    ]
    char_width = float(np.median(widths)) if widths else None
    labels = []
    for members in groups.values():
        ordered = sorted(members, key=lambda token: (token.box.center_y, token.box.left))
        text = " ".join(token.normalized_text for token in ordered)
        labels += _split_run_together(text, members, char_width) or [
            _Label(text=text, anchor=_anchor(members), tokens=members)
        ]
    return sorted(labels, key=lambda label: label.anchor)


def _split_run_together(text: str, members: list[OcrToken], char_width: float | None) -> list[_Label]:
    """Two date labels read as one token, each centred in from its own end of the box.

    ``char_width`` is the chart's typical label character width; a gap between the labels
    is then left out. Without it, each takes its share of the characters.
    """

    match = _RUN_TOGETHER.fullmatch(text)
    if len(members) != 1 or match is None or members[0].text_height is not None:
        return []
    box = members[0].box
    first, second = match.group(1), match.group(2)
    width = min(char_width or box.width / len(text), box.width / len(first + second))
    return [
        _Label(text=first, anchor=box.left + width * len(first) / 2, tokens=members),
        _Label(text=second, anchor=box.right - width * len(second) / 2, tokens=members),
    ]


def _strokes(profile: np.ndarray, threshold: float, left: int, right: int) -> list[float]:
    """Centres of the narrow runs of ``profile`` above ``threshold`` within ``[left, right)``."""

    positions = []
    mask = profile > threshold
    x = left
    while x < right:
        if not mask[x]:
            x += 1
            continue
        start = x
        while x < right and mask[x]:
            x += 1
        if x - start <= _STROKE_MAX_WIDTH:
            weights = profile[start:x]
            positions.append(float((np.arange(start, x) * weights).sum() / weights.sum()))
    return positions


def _tick_evidence(gray: np.ndarray, box: OcrBox, labels: list[_Label]) -> list[float]:
    """Columns of drawn ticks and vertical gridlines, sorted."""

    height, width = gray.shape
    left, right = max(int(box.left) - 3, 0), min(int(box.right) + 4, width)
    bottom, top = int(round(box.bottom)), int(round(box.top))
    label_top = min(token.box.top for label in labels for token in label.tokens)
    found: list[float] = []
    outside = int(min(label_top - 1, bottom + _TICK_BAND_MAX))
    bands = [(bottom + _TICK_BAND_BELOW, outside)]
    bands += [
        (bottom - _TICK_INSIDE_ROWS - 1, bottom - 2),
    ]
    for first, last in bands:
        if first >= 0 and last - first >= _TICK_MIN_ROWS - 1 and last < height:
            band = gray[first : last + 1].astype(float)
            found += _strokes(np.abs(band - np.median(band)).min(axis=0), _TICK_CONTRAST, left, right)
    inner = gray[top + 2 : bottom - 1].astype(float)
    if inner.size:
        share = (np.abs(inner - np.median(inner)) > _GRID_CONTRAST).mean(axis=0)
        found += _strokes(share, _GRID_SHARE, left, right)
    merged: list[float] = []
    for position in sorted(found):
        if not merged or position - merged[-1] > 1.5:
            merged.append(position)
    return merged


def _tick_positions(labels: list[_Label], evidence: list[float]) -> tuple[list[float], dict[str, float]]:
    """Tick x per label: drawn evidence where most labels have it and agree, else the anchor."""

    anchors = np.array([label.anchor for label in labels])
    diagnostics = {"evidence_share": 0.0, "tick_offset": 0.0, "offset_spread": 0.0}
    if len(labels) < 2 or not evidence:
        return list(anchors), diagnostics
    pitch = float(np.median(np.diff(anchors)))
    near: list[float | None] = []
    for anchor in anchors:
        closest = min(evidence, key=lambda position: abs(position - anchor))
        near.append(closest if abs(closest - anchor) <= _EVIDENCE_REACH * pitch else None)
    offsets = [
        None if position is None else position - anchor
        for position, anchor in zip(near, anchors, strict=False)
    ]
    found = np.array([offset for offset in offsets if offset is not None])
    diagnostics["evidence_share"] = len(found) / len(labels)
    if len(found) < max(2, _EVIDENCE_MIN_SHARE * len(labels)):
        return list(anchors), diagnostics
    # labels whose offset strays from the common one (an axis title among them) do not count
    common = float(np.median(found))
    agreeing = [offset is not None and abs(offset - common) <= _EVIDENCE_MAX_SPREAD for offset in offsets]
    if sum(agreeing) < max(2, _EVIDENCE_MIN_SHARE * len(labels)):
        return list(anchors), diagnostics
    agreed = [offset for offset, ok in zip(offsets, agreeing, strict=False) if ok]
    diagnostics["offset_spread"] = float(np.std(agreed))
    offset = float(np.median(agreed))
    diagnostics["tick_offset"] = offset
    diagnostics["evidence_used"] = 1.0
    return [
        position if ok else anchor + offset
        for position, anchor, ok in zip(near, anchors, agreeing, strict=False)
    ], diagnostics


def _fit_side(
    xs: np.ndarray, ys: np.ndarray, tick: float, side: int, reach: float
) -> tuple[float, float, float, float] | None:
    """Slope, intercept, rms and nearest column distance of a line fitted on one side of a tick."""

    for _ in range(8):
        distance = (xs - tick) * side
        keep = (distance >= _GUARD) & (distance <= reach)
        if keep.sum() < _FIT_MIN_COLUMNS or np.ptp(xs[keep]) < _FIT_MIN_SPAN:
            return None
        slope, intercept = np.polyfit(xs[keep], ys[keep], 1)
        # distance to the line, so a steep side is not judged by its one-column quantisation
        rms = float(np.sqrt(np.mean((ys[keep] - slope * xs[keep] - intercept) ** 2) / (1 + slope**2)))
        if rms <= _FIT_MAX_RMS:
            return float(slope), float(intercept), rms, float(distance[keep].min())
        reach = _GUARD + (reach - _GUARD) * _FIT_SHRINK
    return None


def _read_tick(
    xs: np.ndarray, ys: np.ndarray, tick: float, gaps: tuple[float, float]
) -> tuple[float, float, str, float] | None:
    """Pixel x, y, method and residual of the series at a tick, or ``None`` if it does not reach it."""

    left = _fit_side(xs, ys, tick, -1, _SIDE_SPAN * gaps[0])
    right = _fit_side(xs, ys, tick, +1, _SIDE_SPAN * gaps[1])
    left = left if left and left[3] <= _SIDE_REACH else None
    right = right if right and right[3] <= _SIDE_REACH else None
    if left and right:
        residual = (left[2] + right[2]) / 2.0
        at_left, at_right = left[0] * tick + left[1], right[0] * tick + right[1]
        if abs(at_left - at_right) <= _SIDES_AGREE:
            return tick, (at_left + at_right) / 2.0, "two_sided", residual
        near = np.abs(xs - tick) <= 2.0
        if near.any():
            return tick, float(ys[near].mean()), "column", residual
        return None
    for side in (left, right):
        if side and side[3] <= _END_REACH:
            return tick, side[0] * tick + side[1], "one_sided", side[2]
    near = np.abs(xs - tick) <= 2.0
    if near.any():
        return tick, float(ys[near].mean()), "column", 0.0
    return None


def _polyline(xs: np.ndarray, ys: np.ndarray) -> list[tuple[float, float]]:
    """The trace simplified to at most ``_POLY_MAX_VERTICES`` vertices."""

    curve = np.column_stack([xs, ys]).astype(np.float32)
    tolerance = _POLY_TOLERANCE
    while True:
        vertices = cv2.approxPolyDP(curve, tolerance, False)[:, 0, :]
        if len(vertices) <= _POLY_MAX_VERTICES:
            return [(float(x), float(y)) for x, y in vertices]
        tolerance *= 1.5


def _label_scale(labels: list[_Label], ticks: list[float], calibration: YCalibrationResult):
    """Label value at a pixel x, fitted on the reader's tick positions and the labels the scale kept.

    The scale of ``calibration`` is fitted on label box centres, which for rotated text lie
    up to a label's width from the tick, so it is only used for which labels are numeric
    inliers; ``None`` when fewer than two of them are left.
    """

    values = {inlier.token_id: inlier.value for inlier in calibration.inliers}
    pairs = [
        (tick, values[token.token_id])
        for label, tick in zip(labels, ticks, strict=False)
        for token in label.tokens[:1]
        if token.token_id in values
    ]
    log = calibration.scale == "log"
    if len(pairs) < 2 or len({x for x, _ in pairs}) < 2 or (log and any(v <= 0 for _, v in pairs)):
        return None
    xs, vs = (np.array(column) for column in zip(*pairs, strict=True))
    slope, intercept = np.polyfit(xs, np.log10(vs) if log else vs, 1)
    return lambda x: float(10.0 ** (slope * x + intercept) if log else slope * x + intercept)


def read_line_series(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    calibration: YCalibrationResult,
    label_calibration: YCalibrationResult,
    region: PlotRegion,
    trace: LineTrace,
    reach_ends: bool = False,
) -> LineSeries:
    """The series' points at its x labels, and its centreline as a simplified polyline.

    With ``reach_ends`` the first and last labels are read where the trace itself starts
    and stops, when that is within half a label gap of them: on a chart whose value is its
    last point, a label set a few pixels off the line's end must not lose it.
    """

    labels = _labels(ocr, roles)
    observed = sorted(int(column) for column, kind in trace.kind_by_column.items() if kind != "fill")
    xs = np.array(observed, dtype=float)
    ys = np.array([trace.y_by_column[str(column)] for column in observed])
    series = LineSeries()
    ticks: list[float] = []
    if labels:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        ticks, series.diagnostics = _tick_positions(labels, _tick_evidence(gray, region.box, labels))
        gaps = np.diff(ticks) if len(ticks) > 1 else np.array([region.box.width])
        for index, (label, tick) in enumerate(zip(labels, ticks, strict=False)):
            before = gaps[index - 1] if index > 0 else gaps[0]
            after = gaps[index] if index < len(gaps) else gaps[-1]
            read = _read_tick(xs, ys, tick, (float(before), float(after)))
            if read is None and reach_ends and index in (0, len(labels) - 1) and len(xs):
                end = xs[0] if index == 0 else xs[-1]
                if abs(end - tick) <= _END_SNAP * float(before if index else after):
                    read = _read_tick(xs, ys, float(end), (float(before), float(after)))
            value = calibration.value_at(read[1]) if read else None
            if read is None or value is None:
                continue
            parsed = parse_numeric_token(label.text)
            series.points.append(
                SeriesPoint(
                    x=label.text,
                    x_value=parsed.value if parsed else None,
                    value=value,
                    pixel_x=read[0],
                    pixel_y=read[1],
                    method=read[2],  # type: ignore[arg-type]
                    residual=read[3],
                )
            )
    all_columns = sorted(int(column) for column in trace.y_by_column)
    series.polyline_pixels = _polyline(
        np.array(all_columns, dtype=float), np.array([trace.y_by_column[str(c)] for c in all_columns])
    )
    if calibration.succeeded and label_calibration.succeeded:
        offset = series.diagnostics.get("tick_offset", 0.0)
        label_value = _label_scale(labels, ticks, label_calibration) or (
            lambda x: label_calibration.value_at(x - offset)
        )
        mapped = [(label_value(x), calibration.value_at(y)) for x, y in series.polyline_pixels]
        series.polyline_values = [(x, y) for x, y in mapped if x is not None and y is not None]
    return series
