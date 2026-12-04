"""Assemble the series of a line chart that draws several: points, end values, names.

``multi_series`` finds the drawn lines. This module turns each into a ``LineSeries`` and
attaches what the chart prints about it. Built on the line charts of SEC fund reports
(growth of $10,000 against benchmarks), where two things are printed that a tracer
cannot measure as well as it can read:

1. End values. The value of each line at its last point is printed beside the line's end
   ("$14,768") or inside its legend entry ("Fund - $10,617"). Beside the plot they pair
   with the lines by height order. A printed value replaces the measured one at the
   line's end, and the pairs show how far the value labels sit from their ticks: the
   scale is fitted on label centres, and in these reports the labels are set three to
   four pixels above their ticks with nothing drawn to say so. Their common offset shifts
   the scale for every other point.
2. Names. A legend entry is text with a sample of the line beside it. Samples are looked
   for left of a legend line, and right of it inside a drawn legend frame; each series
   takes the entry whose sample matches its colour, stroke thickness and inked share.

Measured on the dev sample of fund-report line charts; see the benchmark README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from ..models import (
    LineSeries,
    OcrOutput,
    OcrToken,
    PlotRegion,
    RoleInferenceResult,
    YCalibrationResult,
)
from ..normalization import parse_numeric_token
from .multi_series import trace_series
from .series_points import read_line_series

# End values beside the plot.
_END_LABEL_REACH = 0.6  # of the plot width, right of the last traced column
_END_POINT_REACH = 3.0  # pixels between a series' last point and its trace's end
_OFFSET_MAX_SPREAD = 1.5  # pixels
_OFFSET_MAX_HEIGHTS = 0.6  # of the value labels' text height
_UNITS = (1e3, 1e6)  # an axis in thousands or millions beside end values in full
_UNIT_TOLERANCE = 0.15
_CODE = re.compile(r"\(([a-z])\)\s*$", re.IGNORECASE)
_THOUSANDS_DOT = re.compile(r"^\D*\d{1,3}\.\d{3}\D*$")
_MONEY = re.compile(r"[-–—:]?\s*[$S]\s?(\d[\d,]*(?:\.\d+)?)\s*[-–—:]?")
# Legend samples.
_SAMPLE_REACH_LEFT = 6.0  # text heights searched left of a legend line
_SAMPLE_REACH_RIGHT = 14.0  # and right of it, when nothing is on the left
_SAMPLE_GAP = 2.0  # text heights between a sample and its text
_SAMPLE_MIN_WIDTH = 0.5
_SAMPLE_MAX_WIDTH = 7.0
_SAMPLE_MAX_HEIGHT = 1.1
_SAMPLE_THIN = 0.4  # of the text height: ink no taller than this is a line, not a letter
_SAMPLE_JOIN = 0.7  # text heights bridged between the dashes of one sample
_INK_MIN = 25.0
_SEED_STROKE = 5.0  # pixels: legend samples no thicker are line strokes, whose colour seeds tracing
_ALONE_GAP = 6  # pixels past a legend sample's far end that must be background
# a series starting this far from the start most lines share (share of that start, or of the
# axis span, whichever is more) and flat within the span share, or holding under the short
# share of the most points any series has, is no data line (see _drop_strays)
_STRAY_START_SHARE = 0.08
_STRAY_SPAN_SHARE = 0.03
_STRAY_SHORT_SHARE = 0.5
_ENTRY_LINE_GAP = 0.5  # text heights between the lines of one entry
_MIN_LETTERS = 3
# Matching a series to an entry: colour first, then stroke and dash pattern.
_COLOUR_WEIGHT = 3.0
_GREY_WEIGHT = 1.0
_GREY_SPREAD = 40.0  # a colour whose channels differ by no more than this is a grey
_STROKE_WEIGHT = 0.25
_DASH_WEIGHT = 2.0
_MATCH_MAX_COST = 1.2
_MATCH_MARGIN = 0.1  # the best assignment beats the next by this much per series
_MAX_PERMUTED = 7
_STACK_MATCH = 0.02  # of the axis span: a stacked layer's printed value is this close to its own


@dataclass
class _Entry:
    text: str  # without the end value, when it prints one
    value: float | None
    colour: np.ndarray
    thickness: float
    duty: float
    row: float
    sample_box: tuple[int, int, int, int]  # the line sample's pixels (left, top, right, bottom)
    sample_alone: bool  # the sample is a stroke of its own, not a plotted line's end


def _number(text: str) -> float | None:
    parsed = parse_numeric_token(_CODE.sub("", text).strip(" -–—"))
    return parsed.value if parsed else None


def _end_row(series: LineSeries) -> float:
    return series.polyline_pixels[-1][1]


@dataclass
class _EndLabel:
    value: float
    row: float
    code: str | None  # "a" for a label printed as "$12,534 (a)"
    name: str | None  # text printed right beside the value, which then names the line
    thousands_dot: bool  # read as "16.803", which may be a misread "16,803"


def _end_labels(
    ocr: OcrOutput, roles: RoleInferenceResult, region: PlotRegion, last_column: float
) -> list[_EndLabel]:
    """The numbers printed right of the series' ends, beside the plot."""

    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    reach = last_column + _END_LABEL_REACH * region.box.width
    found = []
    for token in ocr.tokens:
        value = _number(token.original_text)
        if (
            value is not None
            and role.get(token.token_id) == "other"
            and last_column - token.box.height <= token.box.left <= reach
            and region.box.top - token.box.height <= token.box.center_y <= region.box.bottom
        ):
            code = _CODE.search(token.original_text)
            beside = [
                other
                for other in ocr.tokens
                if abs(other.box.center_y - token.box.center_y) <= 0.5 * token.box.height
                and 0 <= other.box.left - token.box.right <= _SAMPLE_GAP * token.box.height
                and sum(character.isalpha() for character in other.original_text) >= _MIN_LETTERS
            ]
            found.append(
                _EndLabel(
                    value=value,
                    row=token.box.center_y,
                    code=code.group(1).lower() if code else None,
                    name=min(beside, key=lambda other: other.box.left).original_text.strip()
                    if beside
                    else None,
                    thousands_dot=bool(_THOUSANDS_DOT.search(token.original_text)),
                )
            )
    return found


def _pair_end_labels(
    series: list[LineSeries], labels: list[_EndLabel], calibration: YCalibrationResult
) -> dict[int, _EndLabel]:
    """Series index to the label printed at its end, both taken in height order.

    With as many labels as series they pair off. When a line was missed, or a label, the
    surplus ones are left out so that the rest fit the value scale best: the pairs' offsets
    from the scale then agree, which they do not when a label sits on the wrong line. A
    label read with a dot where the measured value says a thousands comma stood ("16.803"
    beside a line ending near 16,800) is put right.
    """

    by_row = sorted(range(len(series)), key=lambda index: _end_row(series[index]))
    ordered = sorted(labels, key=lambda label: label.row)
    for index, label in zip(by_row, ordered, strict=False) if len(by_row) == len(ordered) else ():
        measured = calibration.value_at(_end_row(series[index]))
        if label.thousands_dot and measured and abs(measured / (label.value * 1000.0) - 1.0) < 0.1:
            label.value *= 1000.0
    if len(by_row) == len(ordered):
        return dict(zip(by_row, ordered, strict=True))
    slope, intercept = calibration.slope, calibration.intercept
    fewer = min(len(by_row), len(ordered))
    if fewer < 2 or not slope or intercept is None or calibration.scale != "linear":
        return {}
    best, best_spread = None, _OFFSET_MAX_SPREAD
    for kept in combinations(range(max(len(by_row), len(ordered))), fewer):
        pairs = (
            list(zip(by_row, (ordered[index] for index in kept), strict=True))
            if len(ordered) > fewer
            else list(zip((by_row[index] for index in kept), ordered, strict=True))
        )
        offsets = [_end_row(series[index]) - (label.value - intercept) / slope for index, label in pairs]
        if np.std(offsets) < best_spread:
            best, best_spread = dict(pairs), float(np.std(offsets))
    return best or {}


def _apply_end_values(
    series: list[LineSeries], calibration: YCalibrationResult, text_height: float
) -> YCalibrationResult:
    """Correct the scale by what the printed end values say, and put them on the end points.

    The pairs of a line's end height and its printed value show two things about the
    fitted scale: its unit (an axis labelled 10.0, 20.0 "in thousands" beside end values
    of $10,169) and how far the labels sit from their ticks. Each series keeps what was
    measured at its end in ``diagnostics["end_measured"]``, so the two can be compared.
    """

    pairs = [
        (_end_row(one), one.end_label) for one in series if one.end_label is not None and one.polyline_pixels
    ]
    slope, intercept = calibration.slope, calibration.intercept
    if len(pairs) >= 2 and slope and intercept is not None and calibration.scale == "linear":
        ratios = [value / (slope * row + intercept) for row, value in pairs if slope * row + intercept > 0]
        unit = next(
            (
                unit
                for unit in _UNITS
                if ratios and all(abs(ratio / unit - 1.0) <= _UNIT_TOLERANCE for ratio in ratios)
            ),
            1.0,
        )
        slope, intercept = slope * unit, intercept * unit
        offsets = np.array([row - (value - intercept) / slope for row, value in pairs])
        # one line whose end was read badly (a dash that stops short, a neighbour's ink) must
        # not veto the others: the offset is what most of the pairs agree on
        agreeing = offsets[np.abs(offsets - np.median(offsets)) <= _OFFSET_MAX_SPREAD]
        offset = float(np.median(agreeing)) if len(agreeing) >= max(2, (len(offsets) + 1) // 2) else 0.0
        if abs(offset) > _OFFSET_MAX_HEIGHTS * text_height:
            offset = 0.0
        if unit != 1.0 or offset:
            limits, labelled = calibration.extrapolation_limits, calibration.visible_labeled_range
            calibration = calibration.model_copy(
                update={
                    "slope": slope,
                    "intercept": intercept - slope * offset,
                    "tick_offset_pixels": calibration.tick_offset_pixels + offset,
                    # the range and limits are in the axis's unit too
                    "visible_labeled_range": (labelled[0] * unit, labelled[1] * unit) if labelled else None,
                    "extrapolation_limits": limits.model_copy(
                        update={
                            "value_at_pixel_y_min": limits.value_at_pixel_y_min * unit,
                            "value_at_pixel_y_max": limits.value_at_pixel_y_max * unit,
                        }
                    )
                    if limits
                    else None,
                }
            )
            for one in series:
                for point in one.points:
                    point.value = calibration.value_at(point.pixel_y)  # type: ignore[assignment]
                if one.polyline_values is not None and len(one.polyline_values) == len(one.polyline_pixels):
                    one.polyline_values = [
                        (x, calibration.value_at(row))  # type: ignore[misc]
                        for (x, _), (_, row) in zip(one.polyline_values, one.polyline_pixels, strict=True)
                    ]
    for one in series:
        if one.end_label is None or not one.polyline_pixels:
            continue
        measured = calibration.value_at(_end_row(one))
        if measured is not None:
            one.diagnostics["end_measured"] = measured
        if one.points and abs(one.points[-1].pixel_x - one.polyline_pixels[-1][0]) <= _END_POINT_REACH:
            one.points[-1].value = one.end_label
    return calibration


def _thin_prefix(image: np.ndarray, token: OcrToken) -> int:
    """Width of the thin stroke a text box starts with, in pixels: a line sample read as dashes.

    Letters are about as tall as the box; a sample is a thin line. Columns from the box's
    left edge count while their ink stays thin, up to the first letter.
    """

    box = token.box
    top, bottom = max(int(box.top), 0), int(np.ceil(box.bottom))
    left, right = max(int(box.left), 0), int(np.ceil(box.right))
    crop = image[top:bottom, left:right, :3].astype(float)
    if crop.size == 0:
        return 0
    ink = np.abs(crop - np.median(crop.reshape(-1, 3), axis=0)).max(axis=2) > _INK_MIN
    rows = np.arange(ink.shape[0])[:, None]
    extent = np.where(
        ink.any(axis=0), (ink * rows).max(axis=0) - np.where(ink, rows, ink.shape[0]).min(axis=0) + 1, 0
    )
    tall = np.flatnonzero(extent > _SAMPLE_THIN * box.height)
    width = int(tall[0]) if tall.size else 0
    return width if (extent[:width] > 0).sum() >= _SAMPLE_MIN_WIDTH * box.height else 0


def _sample(image: np.ndarray, token: OcrToken, side: int, reach: float, max_gap: float, text: np.ndarray):
    """The line sample beside a legend line, or ``None``.

    Returns (colour, thickness, inked share, centre, box), box being the sample's pixels as
    (left, top, right, bottom), right and bottom exclusive.

    ``side`` is -1 for left of the text and +1 for right of it; ``reach`` and ``max_gap``
    are in text heights. Ink inside any text box does not count.
    """

    height = token.box.height
    top = max(int(round(token.box.center_y - 0.5 * height)), 0)
    bottom = min(int(round(token.box.center_y + 0.5 * height)) + 1, image.shape[0])
    swallowed = 0
    if side < 0:
        # OCR often reads a sample as dashes and puts it inside the text box
        swallowed = _thin_prefix(image, token)
        first = max(int(token.box.left - reach * height), 0)
        last = max(int(token.box.left) - 1 + swallowed, 0)
    else:
        first = min(int(token.box.right) + 2, image.shape[1])
        last = min(int(token.box.right + reach * height), image.shape[1])
    if last - first < 3 or bottom - top < 3:
        return None
    window = image[top:bottom, first:last, :3].astype(float)
    background = np.median(window.reshape(-1, 3), axis=0)
    contrast = np.abs(window - background).max(axis=2)
    hidden = text[top:bottom, first:last].copy()
    if swallowed:
        hidden[:, -swallowed:] = False
    ink = (contrast > _INK_MIN) & ~hidden
    columns = np.flatnonzero(ink.any(axis=0))
    if columns.size == 0:
        return None
    # groups of inked columns, dashes joined; the nearest one shaped like a sample is it
    breaks = np.flatnonzero(np.diff(columns) > _SAMPLE_JOIN * height) + 1
    groups = [(int(group[0]), int(group[-1])) for group in np.split(columns, breaks)]
    for start, end in groups[::-1] if side < 0 else groups:
        part = ink[:, start : end + 1]
        rows = np.flatnonzero(part.any(axis=1))
        gap = (last - first - 1 - end) if side < 0 else start
        if gap > max_gap * height:
            return None
        if (
            _SAMPLE_MIN_WIDTH * height <= end - start + 1 <= _SAMPLE_MAX_WIDTH * height
            and rows[-1] - rows[0] + 1 <= _SAMPLE_MAX_HEIGHT * height
        ):
            break
    else:
        return None
    inked = part.any(axis=0)
    thickness = float(np.median(part.sum(axis=0)[inked]))
    centre = (first + (start + end) / 2.0, top + (rows[0] + rows[-1]) / 2.0)
    # the stroke's own colour is that of its stronger half, as for the traced series
    strength = contrast[:, start : end + 1][part]
    core = strength >= np.median(strength)
    colour = np.median(window[:, start : end + 1][part][core], axis=0)
    box = (first + start, top + int(rows[0]), first + end + 1, top + int(rows[-1]) + 1)
    return colour, thickness, float(inked.mean()), centre, box


def _stands_alone(image: np.ndarray, box: tuple[int, int, int, int], side: int) -> bool:
    """Whether a legend line sample is a stroke of its own, not the end of a plotted line.

    Labels printed beside the lines' ends look like a legend: there the "sample" is the line
    itself, which goes on beyond the box on the side away from the text, inking most columns
    there. Past a sample lies background, or at most a frame or spine a column or two wide.
    ``side`` is where the sample lies from its text (-1 left, +1 right).
    """

    left, top, right, bottom = box
    rows = slice(max(top - 1, 0), min(bottom + 1, image.shape[0]))
    if side < 0:
        beyond = image[rows, max(left - _ALONE_GAP, 0) : max(left - 1, 0), :3]
    else:
        beyond = image[rows, min(right + 1, image.shape[1]) : min(right + _ALONE_GAP, image.shape[1]), :3]
    if beyond.size == 0:
        return True
    around = image[
        max(top - _ALONE_GAP, 0) : min(bottom + _ALONE_GAP, image.shape[0]),
        max(left - _ALONE_GAP, 0) : min(right + _ALONE_GAP, image.shape[1]),
        :3,
    ].astype(float)
    background = np.median(around.reshape(-1, 3), axis=0)
    inked = (np.abs(beyond.astype(float) - background).max(axis=2) > _INK_MIN).any(axis=0)
    # a frame or the plot's spine just past the sample is a column or two; a line goes on
    return inked.mean() < 0.5


def _legend_entries(image: np.ndarray, ocr: OcrOutput, roles: RoleInferenceResult) -> list[_Entry]:
    """Legend entries: text with a line sample beside it, each with its continuation lines.

    Samples sit left of the text in most legends. Where none are found there, they are
    looked for on the right, further off, and must then stand in one column: that is the
    framed legend of older reports, whose entries end on the sampled line.
    """

    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    text = np.zeros(image.shape[:2], dtype=bool)
    for token in ocr.tokens:
        text[
            max(int(token.box.top), 0) : int(np.ceil(token.box.bottom)),
            max(int(token.box.left), 0) : int(np.ceil(token.box.right)),
        ] = True
    lines = [
        token
        for token in ocr.tokens
        if role.get(token.token_id) == "other"
        and token.text_height is None
        and token.box.width > token.box.height
        and sum(character.isalpha() for character in token.original_text) >= _MIN_LETTERS
    ]
    side = -1
    sampled = [
        (token, sample)
        for token in lines
        if (sample := _sample(image, token, -1, _SAMPLE_REACH_LEFT, _SAMPLE_GAP, text)) is not None
    ]
    if len(sampled) < 2:
        side = 1
        sampled = [
            (token, sample)
            for token in lines
            if (sample := _sample(image, token, 1, _SAMPLE_REACH_RIGHT, _SAMPLE_REACH_RIGHT, text))
            is not None
        ]
        if sampled:
            column = float(np.median([sample[3][0] for _, sample in sampled]))
            height = float(np.median([token.box.height for token, _ in sampled]))
            sampled = [item for item in sampled if abs(item[1][3][0] - column) <= height]
    if len(sampled) < 2:
        return []
    entries = []
    heads = {token.token_id for token, _ in sampled}
    for token, (colour, thickness, duty, _, box) in sampled:
        parts = [token]
        # lines that carry no sample continue the entry: under a line sampled on its left,
        # above a line sampled on its right, or beside either
        grown = True
        while grown:
            grown = False
            for other in lines:
                if other.token_id in heads or other in parts:
                    continue
                last = parts[-1] if side < 0 else parts[0]
                gap = other.box.top - last.box.bottom if side < 0 else last.box.top - other.box.bottom
                stacked = (
                    -0.2 * last.box.height <= gap <= _ENTRY_LINE_GAP * last.box.height
                    and other.box.left < last.box.right
                    and other.box.right > last.box.left
                )
                beside = (
                    abs(other.box.center_y - last.box.center_y) <= 0.5 * last.box.height
                    and 0 <= other.box.left - last.box.right <= _SAMPLE_GAP * last.box.height
                )
                if stacked and side > 0:
                    parts.insert(0, other)
                elif stacked or beside:
                    parts.append(other)
                grown = grown or stacked or beside
        printed = " ".join(part.original_text.strip() for part in parts).lstrip("-–—_•· ")
        money = _MONEY.search(printed)
        if money is not None:
            printed = (printed[: money.start()] + " " + printed[money.end() :]).strip(" -–—:")
        entries.append(
            _Entry(
                text=" ".join(printed.split()),
                value=float(money.group(1).replace(",", "")) if money else None,
                colour=colour,
                thickness=thickness,
                duty=duty,
                row=token.box.center_y,
                sample_box=box,
                sample_alone=_stands_alone(image, box, side),
            )
        )
    return entries


def _match_cost(series: LineSeries, entry: _Entry, scale: float) -> float:
    """How unlike a series and a legend sample are drawn.

    Between colours, colour decides. Between greys it says little: a thin stroke blurs
    lighter than a thick one of the same black, in the plot and in the legend alike, so
    there the dash pattern leads and stroke thickness is a weak second.
    """

    drawn = np.array(series.colour, dtype=float)
    greys = max(np.ptp(drawn), np.ptp(entry.colour)) <= _GREY_SPREAD
    colour = np.linalg.norm(drawn - entry.colour) / 255.0
    stroke = abs(np.log((series.thickness or 1.0) / scale / max(entry.thickness, 1.0)))
    dashes = abs((series.duty or 1.0) - entry.duty)
    return float(
        (_GREY_WEIGHT if greys else _COLOUR_WEIGHT) * colour + _STROKE_WEIGHT * stroke + _DASH_WEIGHT * dashes
    )


def _name_by_style(series: list[LineSeries], entries: list[_Entry]) -> dict[int, int]:
    """Series index to entry index: the cheapest one-to-one match of drawing styles.

    Empty when even the best match is poor, or no clearer than the next best: a wrong name
    is worse than none.
    """

    if not series or not entries or max(len(series), len(entries)) > _MAX_PERMUTED:
        return {}
    # samples are drawn at the legend's size, which need not be the plot's
    scale = float(
        np.median([one.thickness or 1.0 for one in series])
        / np.median([entry.thickness for entry in entries])
    )
    count = min(len(series), len(entries))
    costs = []
    for chosen in permutations(range(len(entries)), count):
        for members in permutations(range(len(series)), count) if len(series) > count else [range(count)]:
            cost = sum(
                _match_cost(series[member], entries[entry], scale)
                for member, entry in zip(members, chosen, strict=True)
            )
            costs.append((cost / count, dict(zip(members, chosen, strict=True))))
    costs.sort(key=lambda item: item[0])
    best_cost, best = costs[0]
    clear = len(costs) == 1 or costs[1][0] - best_cost >= _MATCH_MARGIN
    return best if best_cost <= _MATCH_MAX_COST and clear else {}


def _name_series(
    series: list[LineSeries],
    entries: list[_Entry],
    end_labels: dict[int, _EndLabel],
    calibration: YCalibrationResult,
) -> None:
    """Give each series its legend entry, by the strongest evidence the chart offers.

    1. A name printed beside the line's end value ("$16,367  Loan Index") is its name.
    2. A code: the end label "$12,534 (e)" belongs to the entry that starts "(e)".
    3. Values: when every entry prints its end value, entries and series pair by the order
       of those values and of the lines' end heights.
    4. Style: otherwise the entry whose sample is drawn like the series.
    """

    for index, label in end_labels.items():
        series[index].name = label.name
    if any(label.name for label in end_labels.values()):
        return
    named: dict[int, int] = {}
    for index, label in end_labels.items():
        entry = next(
            (
                position
                for position, item in enumerate(entries)
                if label.code and item.text.lower().startswith(f"({label.code})")
            ),
            None,
        )
        if entry is not None:
            named[index] = entry
    if not named and len(entries) == len(series) and all(entry.value is not None for entry in entries):
        by_row = sorted(range(len(series)), key=lambda index: _end_row(series[index]))
        falling = calibration.slope is None or calibration.slope < 0
        by_value = sorted(range(len(entries)), key=lambda index: entries[index].value or 0.0, reverse=falling)
        named = dict(zip(by_row, by_value, strict=True))
    if not named:
        named = _name_by_style(series, entries)
    for index, entry in named.items():
        series[index].name = entries[entry].text
        if series[index].end_label is None:
            series[index].end_label = entries[entry].value


def _read_stacked(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    region: PlotRegion,
    calibration: YCalibrationResult,
    series: list[LineSeries],
    bases: dict[int, int],
) -> None:
    """Layers of a stacked area, in place: each layer's own amount, and its printed value.

    A layer's top edge is the running total, so its own amount is that less the top of the
    layer under it (``bases``: layer index to the index of the one it stands on). Printed
    values beside the layers are the amounts, not the totals, so they are paired by value,
    not by height; a printed grand total (the top layer's running total) pairs with none.
    The scale is not corrected from them.
    """

    totals = [{point.x: point.value for point in one.points} for one in series]
    curves = [list(one.polyline_values or []) for one in series]
    for index, below in bases.items():
        one = series[index]
        one.points = [point for point in one.points if point.x in totals[below]]
        for point in one.points:
            point.value -= totals[below][point.x]
        if curves[index] and curves[below]:
            xs, ys = zip(*curves[below], strict=True)
            one.polyline_values = [(x, y - float(np.interp(x, xs, ys))) for x, y in curves[index]]
    span = calibration.visible_labeled_range
    width = (span[1] - span[0]) * _STACK_MATCH if span else 0.0
    last_column = max(one.polyline_pixels[-1][0] for one in series if one.polyline_pixels)
    printed = _end_labels(ocr, roles, region, last_column)
    grand = max(
        (totals[index][one.points[-1].x] for index, one in enumerate(series) if one.points), default=None
    )
    pairs: dict[int, _EndLabel] = {}
    choices = sorted(
        (abs(one.points[-1].value - label.value), index, position)
        for index, one in enumerate(series)
        if one.points
        for position, label in enumerate(printed)
    )
    used: set[int] = set()
    for gap, index, position in choices:
        if gap <= width and index not in pairs and position not in used:
            pairs[index] = printed[position]
            used.add(position)
    grand_printed = sum(
        1
        for position, label in enumerate(printed)
        if position not in used and grand is not None and abs(label.value - grand) <= width
    )
    for index, one in enumerate(series):
        one.diagnostics["end_labels_unpaired"] = float(len(printed) - len(pairs) - grand_printed)
        if index in pairs:
            one.end_label = pairs[index].value
            one.diagnostics["end_measured"] = one.points[-1].value
            one.points[-1].value = pairs[index].value
    _name_series(series, _legend_entries(image, ocr, roles), pairs, calibration)


def _drop_strays(series: list[LineSeries], calibration: YCalibrationResult) -> list[LineSeries]:
    """Series that are a gridline, a legend sample or an annotation arrow, not data, removed.

    The lines of a chart that compares investments all start at the amount invested (one
    fund's class at its later inception too). A traced series that starts far from the
    start most lines share, and is also flat or short, is not one of them; a real line whose
    start was misread is neither, and stays. Charts with fewer than three series, or no
    start shared by two, are left alone.
    """

    if len(series) < 3 or not calibration.visible_labeled_range:
        return series
    low, high = calibration.visible_labeled_range
    span = high - low
    if span <= 0:
        return series
    starts = [one.points[0].value for one in series if one.points]

    def near(first: float, second: float) -> bool:
        return abs(first - second) <= max(_STRAY_START_SHARE * abs(second), _STRAY_SPAN_SHARE * span)

    groups = [[other for other in starts if near(other, start)] for start in starts]
    shared = max(groups, key=len, default=[])
    if len(shared) < 2:
        return series
    common = float(np.median(shared))
    most = max(len(one.points) for one in series)
    kept = []
    for one in series:
        values = [point.value for point in one.points]
        stray = bool(values) and not near(values[0], common)
        flat = bool(values) and max(values) - min(values) < _STRAY_SPAN_SHARE * span
        short = len(values) < _STRAY_SHORT_SHARE * most
        if not (stray and (flat or short)):
            kept.append(one)
    return kept


def read_chart_series(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    calibration: YCalibrationResult,
    label_calibration: YCalibrationResult,
    region: PlotRegion,
) -> tuple[list[LineSeries], YCalibrationResult]:
    """Every series of a chart that draws several, and the value scale they were read on.

    Returns no series for a chart with a single line, which the single-series reader keeps.
    """

    legend = _legend_entries(image, ocr, roles)
    # a legend drawn inside the plot: its line samples are no series' ink (one centred past
    # the plot's edge is a line's end, or a callout's pointer, beside an end label)
    plot = region.box
    hidden = [
        entry.sample_box
        for entry in legend
        if entry.sample_alone
        and plot.left <= (entry.sample_box[0] + entry.sample_box[2]) / 2 <= plot.right
        and plot.top <= (entry.sample_box[1] + entry.sample_box[3]) / 2 <= plot.bottom
    ]
    # stroke samples give the lines' colours; a marker's or swatch's read colour may be its outline
    colours = [
        tuple(int(value) for value in entry.colour) for entry in legend if entry.thickness <= _SEED_STROKE
    ]
    traced = trace_series(image, region, ocr, hidden=hidden, colours=colours)
    if len(traced) < 2:
        return [], calibration
    series = []
    for item in traced:
        one = read_line_series(
            image, ocr, roles, calibration, label_calibration, region, item.trace, reach_ends=True
        )
        one.colour, one.thickness, one.duty = item.colour, item.thickness, item.duty
        series.append(one)
    bases = {
        index: below
        for index, item in enumerate(traced)
        for below, other in enumerate(traced)
        if item.base is not None and other is item.base
    }
    if bases:
        _read_stacked(image, ocr, roles, region, calibration, series, bases)
        return series, calibration
    last_column = max(one.polyline_pixels[-1][0] for one in series)
    printed = _end_labels(ocr, roles, region, last_column)
    # an arrow or a callout's edge rides a line; a line hidden under another does too, but
    # prints its own end value, so riders go only while the rest still pair every printed value
    riders = [index for index, item in enumerate(traced) if item.rider]
    if len(series) - len(riders) >= len(printed):
        series = [one for index, one in enumerate(series) if index not in riders]
    series = _drop_strays(series, calibration)
    if len(series) < 2:
        return [], calibration
    end_labels = _pair_end_labels(series, printed, calibration)
    for index, label in end_labels.items():
        series[index].end_label = label.value
    for one in series:
        # a printed end value with no line to go with is a line that was not found
        one.diagnostics["end_labels_unpaired"] = float(len(printed) - len(end_labels))
    _name_series(series, legend, end_labels, calibration)
    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    heights = [token.box.height for token in ocr.tokens if role.get(token.token_id) == "y_tick"]
    calibration = _apply_end_values(series, calibration, float(np.median(heights)) if heights else 0.0)
    return series, calibration
