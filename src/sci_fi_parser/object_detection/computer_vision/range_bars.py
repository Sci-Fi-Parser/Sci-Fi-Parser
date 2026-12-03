"""Read floating bars (each spans a low to a high value, off the baseline) off the y axis.

Range charts draw each period's low-to-high span as a bar that does not stand on zero or the
axis floor, often with a line through the bars marking an average or close. Waterfall charts
float their middle bars the same way. A bar is a group of columns with a long solid run of
ink; its top and bottom edges are read through the y calibration. A marker drawn inside the
bars (a line's point, in a colour clearly off the bar's) gives a third series.

The reader runs only where the upright bar reader found nothing, and returns None unless most
bars clearly float: bars standing on the baseline are that reader's.
"""

from __future__ import annotations

import numpy as np

from ..models import OcrOutput, RangeBar, RangeBars, RoleInferenceResult, YCalibrationResult
from .value_bars import _joined_labels, _on_grid, _round_step, _year_positions

# A pixel is ink when one channel differs from the plot background by more than this.
_INK = 30
# A bar column holds a solid run of ink at least this share of the plot's height (and pixels).
_RUN_SHARE = 0.04
_MIN_RUN = 5
# A bar is at least this many columns wide, and this share of the median bar's width.
_MIN_WIDTH = 3
_WIDTH_SHARE = 0.5
# A run's end moving more than this many pixels between columns starts another bar.
_STEP = 2
# A bar floats when its bottom is this far (pixels, and share of the plot height) over the floor;
# most bars must.
_FLOAT = 3
_FLOAT_SHARE = 0.03
_FLOATING = 0.6
_MIN_BARS = 3
# A marker pixel differs from the bar's fill by this much (any channel); it is found in this
# share of the bars' middle columns on its rows, and in this share of the bars.
_MARK = 25
_MARK_COVER = 0.5
_MARKED = 0.6
# A legend line names the range when this share of the three text heights left of it is the bars' colour.
_SWATCH_SHARE = 0.15


def _longest_runs(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column, the (top, bottom) rows of its longest vertical run of ink; -1 where none."""

    height, width = ink.shape
    tops, bottoms = np.full(width, -1), np.full(width, -1)
    for x in range(width):
        column = np.r_[0, ink[:, x].astype(int), 0]
        edges = np.flatnonzero(np.diff(column))
        if edges.size:
            starts, ends = edges[::2], edges[1::2]
            best = int(np.argmax(ends - starts))
            tops[x], bottoms[x] = starts[best], ends[best] - 1
    return tops, bottoms


def _pieces(tops: np.ndarray, bottoms: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """Column spans of bars: neighbouring columns whose long runs start and end together."""

    tall = (bottoms - tops + 1 >= min_run) & (tops >= 0)
    pieces, start = [], None
    for x in range(len(tall) + 1):
        joined = (
            x < len(tall)
            and tall[x]
            and start is not None
            and abs(tops[x] - tops[x - 1]) <= _STEP
            and abs(bottoms[x] - bottoms[x - 1]) <= _STEP
        )
        if joined:
            continue
        if start is not None:
            pieces.append((start, x))
        start = x if x < len(tall) and tall[x] else None
    return [(a, b) for a, b in pieces if b - a >= _MIN_WIDTH]


def _edges(tops: np.ndarray, bottoms: np.ndarray, a: int, b: int) -> tuple[float, float]:
    """A bar's top and bottom edge rows: the median over its middle columns (its sides blur)."""

    inner = slice(a + (b - a) // 5, b - (b - a) // 5) if b - a >= 5 else slice(a, b)
    return float(np.median(tops[inner])), float(np.median(bottoms[inner])) + 1.0


def _mark_row(img: np.ndarray, a: int, b: int, top: float, bottom: float) -> float | None:
    """The row of a marker drawn inside a bar (its rows' centre), or None.

    Marker pixels are clearly off the bar's fill colour; the marker's rows are those where at
    least ``_MARK_COVER`` of the bar's middle columns are marker pixels.
    """

    middle = slice(a + 3 * (b - a) // 10, b - 3 * (b - a) // 10 or b)
    body = img[int(top) + 1 : int(bottom) - 1, middle]
    if body.shape[0] < 3 or body.shape[1] == 0:
        return None
    fill = np.median(body.reshape(-1, body.shape[-1]), axis=0)
    cover = (np.abs(body - fill).max(-1) > _MARK).mean(1)
    rows = np.flatnonzero(cover >= _MARK_COVER)
    if rows.size == 0:
        return None
    best = int(np.argmax(cover))  # the marker's core; its rows run on either side of it
    run = rows[np.abs(rows - best) <= max(3, (b - a) // 2)]
    return int(top) + 1 + float(run.mean()) + 0.5


def read_range_bars(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    calibration: YCalibrationResult,
) -> RangeBars | None:
    """The floating bars of a chart read off its y axis, or None unless most bars float."""

    if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
        return None
    if calibration.scale != "linear" or len(calibration.inliers) < 2:
        return None
    img = image.astype(np.int16) if image.ndim == 3 else np.repeat(image[..., None], 3, -1).astype(np.int16)
    height, width = img.shape[:2]
    role_of = {assignment.token_id: assignment.role for assignment in roles.assignments}
    axis_ids = {point.token_id for point in calibration.inliers}
    ticks = [t for t in ocr.tokens if t.token_id in axis_ids]
    x_labels = [t for t in ocr.tokens if role_of.get(t.token_id) == "x_label"]
    tick_rows = sorted(point.pixel_y for point in calibration.inliers)
    left = int(max((t.box.right for t in ticks if t.box.right < width / 2), default=0)) + 2
    right = int(min((t.box.left for t in ticks if t.box.left > width / 2), default=width)) - 2
    under = [t.box.top for t in x_labels if t.box.top > tick_rows[-1] - 2]
    top, bottom = max(0, int(tick_rows[0]) - 2), int(min(under, default=height))
    if right - left < 10 or bottom - top < 10:
        return None

    plot = img[top:bottom, left:right]
    background = np.median(plot.reshape(-1, 3), axis=0)
    ink = np.abs(plot - background).max(-1) > _INK
    for token in ocr.tokens:  # text is not bar
        box = token.box
        ink[
            max(0, int(box.top) - top - 1) : max(0, int(np.ceil(box.bottom)) - top + 1),
            max(0, int(box.left) - left - 1) : max(0, int(np.ceil(box.right)) - left + 1),
        ] = False
    tops, bottoms = _longest_runs(ink)
    pieces = _pieces(tops, bottoms, max(_MIN_RUN, int(_RUN_SHARE * (bottom - top))))

    # a legend swatch is a box just left of a legend line: not a bar
    legend = [
        t for t in ocr.tokens if role_of.get(t.token_id) not in ("y_tick", "x_label") and t.box.left > left
    ]
    legend = [t for t in legend if any(c.isalpha() for c in t.normalized_text)]

    def swatch(a: int, b: int) -> bool:
        row = top + (tops[(a + b) // 2] + bottoms[(a + b) // 2]) / 2
        return any(
            t.box.top - 2 <= row <= t.box.bottom + 2 and 0 <= t.box.left - (left + b) <= 3 * t.box.height
            for t in legend
        )

    pieces = [(a, b) for a, b in pieces if not swatch(a, b)]
    if len(pieces) < _MIN_BARS:
        return None
    median_width = float(np.median([b - a for a, b in pieces]))
    pieces = [(a, b) for a, b in pieces if b - a >= _WIDTH_SHARE * median_width]
    if len(pieces) < _MIN_BARS:
        return None

    def value(row: float) -> float:
        return float(calibration.slope * row + calibration.intercept)

    # bars stand on zero (or hang from it), or on the axis floor when zero is off the axis
    zero = -calibration.intercept / calibration.slope
    floor = zero if top <= zero <= bottom else tick_rows[-1]
    lift = max(_FLOAT, _FLOAT_SHARE * (bottom - top))
    edges = [_edges(tops, bottoms, a, b) for a, b in pieces]

    def floats(piece: tuple[int, int], edge: tuple[float, float]) -> bool:
        (a, b), (high, low) = piece, edge
        if abs(top + low - floor) <= lift or abs(top + high - floor) <= lift or top + low > floor:
            return False
        # a crisp foot in the bar's own colour: not a bar fading out towards its base
        body = plot[int(high) + 1 : int(low) - 1, a:b].reshape(-1, 3)
        foot = plot[max(int(high) + 1, int(low) - 3) : int(low), a:b].reshape(-1, 3)
        return (
            body.size > 0 and foot.size > 0 and np.abs(np.median(foot, 0) - np.median(body, 0)).max() <= _INK
        )

    if sum(floats(piece, edge) for piece, edge in zip(pieces, edges, strict=True)) < _FLOATING * len(pieces):
        return None
    # one series of ranges is drawn in one colour (bars of several colours are other charts)
    fills = [
        np.median(plot[int(h) + 1 : int(lo) - 1, a:b].reshape(-1, 3), 0)
        for (a, b), (h, lo) in zip(pieces, edges, strict=True)
    ]
    if any(np.abs(fill - fills[0]).max() > _INK for fill in fills):
        return None

    marks = [_mark_row(plot, a, b, high, low) for (a, b), (high, low) in zip(pieces, edges, strict=True)]
    marked = sum(mark is not None for mark in marks) >= _MARKED * len(pieces)

    line = float(np.median([t.box.height for t in ticks])) if ticks else 0.0
    labels = _joined_labels(x_labels, line) if x_labels else []
    centres = [left + (a + b) / 2 for a, b in pieces]
    pitch = float(np.median(np.diff(centres))) if len(centres) > 1 else float(width)
    fit = _year_positions(labels) if labels else None
    step = _round_step(fit[0] * pitch) if fit else None
    bars = []
    for centre, (high, low), mark in zip(centres, edges, marks, strict=True):
        near = [(abs(x - centre), text) for x, text in labels if abs(x - centre) <= 0.5 * pitch]
        bars.append(
            RangeBar(
                label=min(near)[1] if near else "",
                position=_on_grid(fit[0] * centre + fit[1], step) if fit else None,
                low=value(top + low),
                high=value(top + high),
                mark=value(top + mark) if marked and mark is not None else None,
                pixel_x=centre,
            )
        )

    # the range's name is the legend line with a block of the bars' colour just left of it (its
    # swatch); the marker's is the one other legend line
    fill = np.median(
        np.concatenate(
            [
                plot[int(h) + 1 : int(lo) - 1, a:b].reshape(-1, 3)
                for (a, b), (h, lo) in zip(pieces, edges, strict=True)
            ]
        ),
        axis=0,
    )
    entries = [t for t in legend if top <= t.box.center_y <= bottom and len(t.normalized_text) > 3]

    def beside_fill(token) -> bool:  # a block of the bars' colour just left of the line
        box = token.box
        size = max(box.height, 6.0)
        patch = img[
            int(box.top) : int(np.ceil(box.bottom)),
            max(0, int(box.left - 3 * size)) : max(0, int(box.left) - 1),
        ]
        return patch.size > 0 and (np.abs(patch - fill).max(-1) <= _INK).mean() >= _SWATCH_SHARE

    swatched = [t for t in entries if beside_fill(t)]
    range_name = _name(swatched[0].original_text) if len(swatched) == 1 else ""
    others = [t for t in entries if t not in swatched]
    mark_name = _name(others[0].original_text) if marked and range_name and len(others) == 1 else ""
    return RangeBars(bars=bars, range_name=range_name, mark_name=mark_name)


def _name(text: str) -> str:
    """Legend text without the marks before it (a dashed line's sample read as "-")."""

    return text.strip().lstrip("-–—_.:·• ").strip()
