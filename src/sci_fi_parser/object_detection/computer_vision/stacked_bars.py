"""Read bar charts whose columns stack several series as colour bands.

The allocation charts of SEC fund reports answer "what is the fund made of, period
by period": each category is one column made of contiguous colour bands, one per
series, a legend keys the colours, and no per-segment values are printed. The
plain bar readers cannot read that: ``labelled_bars`` wants a printed value per
bar, so nothing checks a stacked column's drawing. So the stacked chart is its
own problem, read inside the plot area the bar readers already find:

1. One code path, upright: a horizontal chart is turned a quarter, with its OCR
   boxes and its value-axis calibration, exactly as the orientation pass does
   (X' = H - y, Y' = W - x), so a column always grows "up" from a baseline.
2. Columns: inside the plot box, ink is what differs from the box's own median
   brightness; rows covering the box are gridlines and are cut. A column is a
   run of image columns whose rows are mostly inked, so text and tick marks
   never form one.
3. Bands: within a column, contiguous solid rows of one colour form a band; a
   thin background gap splits two bands (a white separator, or meaning), and
   same-colour runs a gridline cut apart are joined back. All columns share a
   baseline row — the edge most columns begin at — so negative-side columns hang
   "down" from it and are traced that way.
4. Kind, from geometry alone: ``stacked`` when enough columns carry two or more
   bands, the same colours recur across columns and their order from the
   baseline agrees everywhere; ``grouped`` when single-band columns come in
   small side-by-side colour sets; ``plain`` when the columns carry one
   dominant colour. With a confidence.
5. Values: band edges read off the calibrated axis (whose upright fit slopes
   down, so pixel rows further from the baseline carry higher values, whichever
   way the column runs) give every band a cumulative from the baseline and a
   value of its own; a chart with no fitted axis but printed column totals gets
   its scale from those, as ``labelled_bars`` does.
6. Legend: the line-chart legend machinery (``chart_series``) pairs band colours
   with legend entries; a colour-swatch fallback reads rectangle-key legends it
   misses.
7. Self-check: ``verified`` when every stacked column is tiled gap-free from the
   baseline, its bands in the series order the columns agree on, and the
   printed column totals — where present — match the measured ones within the
   plain readers' tolerance.

Only a ``stacked`` verdict is read to the end here; plain and grouped kinds
belong to the readers that own them. Touching neighbours (columns drawn with no
gap) are read as one, and bands thinner than two pixels are dropped as noise.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ..models import (
    OcrBox,
    OcrOutput,
    OcrToken,
    PlotRegion,
    RoleInferenceResult,
    StackedBand,
    StackedBars,
    StackedColumn,
    StackedSeries,
    YCalibrationResult,
)
from ..normalization import parse_numeric_token
from .chart_series import _legend_entries

# Ink is anything clearly different from the plot box's own background brightness.
_INK_MIN = 20.0
_INK_SHARE = 0.10
# A row of ink covering this share of the box is a gridline, and is cut; an
# edge column almost fully inked is a spine. Bands are what remains.
_GRID_SHARE = 0.85
# Column runs: minimum width, and the share of a run's rows that must be inked.
_MIN_COLUMN_WIDTH = 3
_SOLID_SHARE = 0.75
# A band at least this long is content; a shorter run is antialiasing or noise.
_MIN_BAND = 1.5
_MIN_SPAN = 4.0
# Same-colour band runs cut by a gridline crossing a column are joined back
# across this gap; two stacked series never share a colour, so no boundary hides here.
_SEP_MAX = 2.5
_SAME_COLOUR_BRIDGE = 10.0
# All columns share a baseline row within this tolerance.
_BASELINE_MERGE = 4.0
# Two ink colours this close (BGR distance) are one series colour.
_COLOUR_TOL = 40.0
# Legend labels: slots merge within this many pixels; a swatch's size bounds
# and its distance from its text, in text heights.
_LABEL_MERGE = 14.0
_TOTAL_NEAR = 0.75  # a total's near edge sits within this of the column tip (text heights)
_TOTAL_REACH = 3.5  # and no further than this above (below) it
_LEGEND_MAX = 80.0  # a band-to-sample colour difference beyond this is not a match
_LEGEND_GREY_SPREAD = 40.0  # a colour whose channels differ by no more than this is a grey
_SWATCH_MIN_SIDE = 0.2  # of the text height
_SWATCH_MAX_SIDE = 3.0
_SWATCH_GAP = 4.0
_SWATCH_MIN_AREA = 25
# The printed-total check, in the labelled_bars tradition: pixels or share of itself.
_LENGTH_PIXELS = 3.0
_LENGTH_SHARE = 0.06
_MIN_TOTAL_AGREEMENT = 0.9

BarKind = Literal["stacked", "plain", "grouped", "unknown"]


# --- one code path: the working frame is upright, values growing up ---


def _rotated_image(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.swapaxes(image[::-1, ::-1], 0, 1))


def _rotate_box(box: OcrBox, height: int, width: int) -> OcrBox:
    """Map a box into the quarter-turned frame X' = H - y, Y' = W - x."""

    return OcrBox(
        left=height - box.bottom, top=width - box.right, right=height - box.top, bottom=width - box.left
    )


def _merged(values: list[float], merge: float) -> list[float]:
    """Sort, then merge values closer than ``merge`` into running averages."""

    merged: list[float] = []
    for value in sorted(values):
        if merged and abs(value - merged[-1]) < merge:
            merged[-1] = (merged[-1] + value) / 2
        else:
            merged.append(value)
    return merged


class _Frame:
    """The upright working frame of one chart: image, OCR and the value axis.

    A horizontal chart is turned a quarter turn; its image-frame calibration
    (``value = slope * x + intercept``) becomes the working frame's own
    (``value = -slope * y' + slope * W + intercept``, since y' = W - x).
    """

    def __init__(
        self,
        image: np.ndarray,
        ocr: OcrOutput,
        orientation: str,
        region_box: OcrBox,
        calibration: YCalibrationResult,
    ):
        self.orientation = orientation
        height, width = image.shape[:2]
        self.origin_width = width
        if orientation == "horizontal":
            self.image = _rotated_image(image)
            tokens = [
                token.model_copy(update={"box": _rotate_box(token.box, height, width)})
                for token in ocr.tokens
            ]
            self.ocr = ocr.model_copy(update={"tokens": tokens})
            self.box = _rotate_box(region_box, height, width)
            self.calibration = self._rotated_calibration(calibration, width)
        else:
            self.image = image
            self.ocr = ocr
            self.box = region_box
            self.calibration = calibration

    @staticmethod
    def _rotated_calibration(calibration: YCalibrationResult, width: int) -> YCalibrationResult:
        if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
            return calibration.model_copy(update={"value_axis": "y"})
        slope, intercept = calibration.slope, calibration.intercept
        return calibration.model_copy(
            update={"value_axis": "y", "slope": -slope, "intercept": slope * width + intercept}
        )

    def value_at(self, row: float) -> float | None:
        return self.calibration.value_at(row)


class _Band:
    """One solid colour run inside a column, in working-frame pixels.

    ``lo``/``hi`` are the band's row edges (lo above hi); ``near``/``far`` lie
    with the column's direction of growth.
    """

    __slots__ = ("lo", "hi", "colour")

    def __init__(self, lo: float, hi: float, colour: tuple[int, int, int]):
        self.lo = lo
        self.hi = hi
        self.colour = colour

    @property
    def length(self) -> float:
        return self.hi - self.lo + 1.0

    def near(self, direction: float) -> float:
        return self.hi if direction > 0 else self.lo

    def far(self, direction: float) -> float:
        return self.lo if direction > 0 else self.hi

    def cumulative_row(self, direction: float) -> float:
        """The row of the band's far edge: everything through the band ends here."""

        return self.far(direction)


class _Column:
    """A column run with its bands, ordered from the baseline to the tip."""

    __slots__ = ("left", "right", "bands", "direction")

    def __init__(self, left: float, right: float, bands: list[_Band]):
        self.left = left
        self.right = right
        self.bands = bands
        self.direction = 1.0  # +1: grows up from the baseline; -1: hangs down

    @property
    def near(self) -> float:
        return self.bands[0].near(self.direction)

    @property
    def far(self) -> float:
        return self.bands[-1].far(self.direction)

    @property
    def span(self) -> float:
        return abs(self.far - self.near) + 1.0

    @property
    def centre_x(self) -> float:
        return (self.left + self.right) / 2


def _row_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) inclusive index pairs of True stretches, no bridging."""

    idx = np.flatnonzero(mask)
    runs: list[tuple[int, int]] = []
    if idx.size == 0:
        return runs
    start = prev = int(idx[0])
    for position in idx[1:]:
        if position - prev > 1:
            runs.append((start, prev))
            start = int(position)
        prev = int(position)
    runs.append((start, prev))
    return runs


def _trace_columns(frame: _Frame, box: OcrBox) -> list[_Column]:
    """Every column inside the plot box: a wide ink run whose rows are mostly inked."""

    height, width = frame.image.shape[:2]
    x_lo = max(int(np.floor(box.left)), 0)
    x_hi = min(int(np.ceil(box.right)), width)
    y_lo = max(int(np.floor(box.top)), 0)
    y_hi = min(int(np.ceil(box.bottom)), height)
    if x_hi - x_lo < 10 or y_hi - y_lo < 10:
        return []
    crop = frame.image[y_lo:y_hi, x_lo:x_hi]
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2GRAY)
    background = float(np.median(gray))
    keep = np.abs(gray.astype(float) - background) > max(_INK_MIN, _INK_SHARE * background)
    keep[keep.mean(axis=1) > _GRID_SHARE, :] = False  # gridlines
    # A spine crossing the box is a narrow column of ink; a stacked column that
    # fills the box's height is wide. Only narrow full-height runs are spines.
    spine = keep.mean(axis=0) > 0.97
    for start, end in _row_runs(spine):
        if end - start + 1 <= 4:
            keep[:, start : end + 1] = False

    columns: list[_Column] = []
    for start, end in _row_runs(keep.sum(axis=0) > 0):
        run_width = end - start + 1
        if run_width < _MIN_COLUMN_WIDTH:
            continue
        trim = 1 if run_width >= 6 else 0
        part = keep[:, start + trim : end + 1 - trim]
        colours = crop[:, start + trim : end + 1 - trim, :3].astype(float)
        covered = part.mean(axis=1)
        bands: list[_Band] = []
        for r0, r1 in _row_runs(covered >= _SOLID_SHARE):
            if r1 - r0 + 1 < 2:
                continue
            bands.extend(_bands_of_rows(part, colours, r0, r1, y_lo))
        # drop antialiasing slivers before merging: a one-pixel intermediate
        # colour at a band boundary must not keep two runs of one colour apart
        bands = [band for band in bands if band.length >= _MIN_BAND]
        bands = _merge_bands(bands)
        bands = [band for band in bands if band.length >= _MIN_BAND]
        if not bands:
            continue
        span = max(band.hi for band in bands) - min(band.lo for band in bands) + 1
        if span < _MIN_SPAN:
            continue
        columns.append(_Column(float(start + x_lo), float(end + x_lo), bands))
    return sorted(columns, key=lambda column: column.left)


def _bands_of_rows(part: np.ndarray, colours: np.ndarray, r0: int, r1: int, y_lo: int) -> list[_Band]:
    """Split a solid run of rows into bands where the ink colour changes.

    A row's colour is the median of its own inked pixels; rows join a band while
    they stay close to the band's running colour, so a vertical stack of solid
    colours becomes one band per series and an antialiased edge row is its own
    sliver, later dropped or bridged over.
    """

    bands: list[_Band] = []
    centre: tuple[int, int, int] | None = None
    lo = r0
    for row in range(r0, r1 + 1):
        pixels = colours[row][part[row]]
        if pixels.size == 0:
            continue
        median = np.median(pixels, axis=0)[:3]
        row_colour = (int(median[0]), int(median[1]), int(median[2]))
        if centre is not None and _colour_distance(centre, row_colour) > _COLOUR_TOL:
            bands.append(_Band(float(lo + y_lo), float(row - 1 + y_lo), centre))
            centre, lo = None, row
        if centre is None:
            centre = row_colour
            continue
        centre = _blend(centre, row_colour)
    if centre is not None:
        bands.append(_Band(float(lo + y_lo), float(r1 + y_lo), centre))
    return bands


def _merge_bands(bands: list[_Band]) -> list[_Band]:
    """Join same-colour runs a gridline cut apart; keep different-colour runs apart.

    A white or gridline row crossing a column splits its band: colours that
    differ mark a series boundary however they arrived, but two runs of the
    *same* colour with a short gap between them are one band the drawing cut
    apart, and merge across a much wider gap than a boundary ever leaves.
    """

    if not bands:
        return []
    bands.sort(key=lambda band: band.lo)
    merged: list[_Band] = [bands[0]]
    for band in bands[1:]:
        last = merged[-1]
        gap = band.lo - last.hi - 1
        same_colour = _colour_distance(last.colour, band.colour) <= _COLOUR_TOL
        bridges = _SAME_COLOUR_BRIDGE if same_colour else _SEP_MAX
        if gap <= bridges and same_colour:
            last.hi = max(last.hi, band.hi)
            last.colour = _blend(last.colour, band.colour)
        else:
            merged.append(band)
    return merged


def _colour_distance(first: tuple[int, int, int], second: tuple[int, int, int]) -> float:
    return float(np.linalg.norm(np.asarray(first, dtype=float) - np.asarray(second, dtype=float)))


def _blend(first: tuple[int, int, int], second: tuple[int, int, int]) -> tuple[int, int, int]:
    """Midpoint of two close colours, as a plain three-int BGR tuple."""

    return (
        int(round((first[0] + second[0]) / 2)),
        int(round((first[1] + second[1]) / 2)),
        int(round((first[2] + second[2]) / 2)),
    )


# --- the shared baseline: the row most columns' spans begin at ---


def _baseline_and_direction(
    columns: list[_Column], calibration: YCalibrationResult
) -> tuple[float | None, float]:
    """The shared baseline row (or None) and the chart's direction of growth.

    Columns begin at the baseline, whichever way they grow; each column's edge
    votes with the column's own span, so a stray patch inside the box (a legend
    swatch the region swallowed) cannot outvote the columns. Among the edge
    clusters most columns begin at, the one the axis reads as zero wins, because
    a stacked column stands on the axis's zero. Without a scale, the cluster
    with the most column edges decides.
    """

    edges: list[tuple[float, float]] = []  # (edge position, voting weight: the column's span)
    for column in columns:
        span = max(band.hi for band in column.bands) - min(band.lo for band in column.bands) + 1.0
        edges.append((min(band.lo for band in column.bands), span))
        edges.append((max(band.hi for band in column.bands), span))
    if not edges:
        return None, 1.0
    groups: list[list[tuple[float, float]]] = []
    for value, weight in sorted(edges):
        if groups and value - groups[-1][-1][0] < _BASELINE_MERGE:
            groups[-1].append((value, weight))
        else:
            groups.append([(value, weight)])
    cluster_weights = [sum(weight for _, weight in group) for group in groups]
    if max(cluster_weights) < 2:
        return None, 1.0
    # an allocation chart's columns all reach the same total, so both end clusters
    # tie for weight: without a scale to say which end is zero, the lower edge wins,
    # because that is where a value axis conventionally begins
    best = max(
        zip(cluster_weights, groups, strict=True),
        key=lambda item: (item[0], np.mean([value for value, _ in item[1]])),
    )[1]
    best_weight = sum(weight for _, weight in best)
    best_mean = float(np.mean([value for value, _ in best]))
    # a column of the full plot height touches both ends; the axis says which end is zero
    tied = [
        group
        for weight, group in zip(cluster_weights, groups, strict=True)
        if group is not best
        and weight >= 0.8 * best_weight
        and abs(np.mean([value for value, _ in group]) - best_mean) > 10
    ]
    if calibration.succeeded and tied:
        candidates = [best, *tied]
        means = [float(np.mean([value for value, _ in group])) for group in candidates]
        values = [calibration.value_at(mean) for mean in means]
        if all(value is not None for value in values):
            best = candidates[int(np.argmin([abs(value) for value in values if value is not None]))]

    baseline = float(np.mean([value for value, _ in best]))
    bottoms = (max(band.hi for band in column.bands) for column in columns)
    tops = (min(band.lo for band in column.bands) for column in columns)
    up = sum(1 for edge in bottoms if abs(edge - baseline) <= _BASELINE_MERGE)
    down = sum(1 for edge in tops if abs(edge - baseline) <= _BASELINE_MERGE)
    return baseline, 1.0 if up >= down else -1.0


def _anchor_columns(columns: list[_Column], baseline: float) -> list[_Column]:
    """Only columns that begin at the baseline, with bands ordered away from it."""

    anchored: list[_Column] = []
    for column in columns:
        top = min(band.lo for band in column.bands)
        bottom = max(band.hi for band in column.bands)
        touches_up = abs(bottom - baseline) <= _BASELINE_MERGE
        touches_down = abs(top - baseline) <= _BASELINE_MERGE
        if not touches_up and not touches_down:
            continue  # a stray patch (a swatch, a logo) is not a column
        column.direction = 1.0 if touches_up else -1.0
        column.bands.sort(key=lambda band: abs(band.near(column.direction) - baseline))
        anchored.append(column)
    return anchored


def _column_tiled(column: _Column, baseline: float) -> bool:
    """The bands tile the column: gap-free from the baseline out to the tip."""

    previous = baseline
    for band in column.bands:
        if abs(band.near(column.direction) - previous) > _SEP_MAX + 0.6:
            return False
        previous = band.far(column.direction)
    return True


# --- series colours, their order, and the kind verdict ---


def _colour_clusters(columns: list[_Column]) -> list[tuple[int, int, int]]:
    """Distinct band colours, first-seen order, centres as running means."""

    centres: list[tuple[int, int, int]] = []
    counts: list[int] = []
    for column in columns:
        for band in column.bands:
            for index, centre in enumerate(centres):
                if _colour_distance(centre, band.colour) <= _COLOUR_TOL:
                    counts[index] += 1
                    centres[index] = _blend(centre, band.colour)
                    break
            else:
                centres.append(band.colour)
                counts.append(1)
    return centres


def _nearest_cluster(colour: tuple[int, int, int], centres: list[tuple[int, int, int]]) -> int:
    return int(np.argmin([_colour_distance(colour, centre) for centre in centres]))


def _order_votes(columns: list[_Column], centres: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    """(correct votes, conflicting votes, sequences breaking the order).

    Two bands in one column vote on which colour sits nearer the baseline; the
    series order is what the majority agrees on, and a stack must be consistent.
    """

    votes: dict[tuple[int, int], int] = {}
    broken = 0
    for column in columns:
        members = [_nearest_cluster(band.colour, centres) for band in column.bands]
        # equal neighbours are one band a drawing split in two, not two series
        broken += 1 if any(b < a for a, b in zip(members, members[1:], strict=False)) else 0
        for position, low in enumerate(members):
            for high in members[position + 1 :]:
                if high == low:
                    continue  # a band split in two, not two series in one colour
                votes[(high, low)] = votes.get((high, low), 0) + 1
    conflicts = sum(min(votes[(high, low)], votes.get((low, high), 0)) for (high, low) in votes)
    return sum(votes.values()), conflicts, broken


def _series_order(columns: list[_Column], centres: list[tuple[int, int, int]]) -> list[int]:
    """Cluster ids ordered from the baseline: index n is n bands up.

    A band nearer the baseline is never above a farther one in its own column,
    so ordering by how often each colour sits above others puts the innermost
    colour first; ``below`` breaks ties.
    """

    above = {index: 0 for index in range(len(centres))}
    below = {index: 0 for index in range(len(centres))}
    for column in columns:
        members = [_nearest_cluster(band.colour, centres) for band in column.bands]
        for position, low in enumerate(members):
            below[low] += len(members) - position - 1
            for high in members[position + 1 :]:
                if high != low:
                    above[high] += 1
    return sorted(above, key=lambda index: (above[index], -below[index]))


def _classify(columns: list[_Column], centres: list[tuple[int, int, int]]) -> tuple[BarKind, float]:
    """The kind of bar chart this is, from geometry alone, and a confidence."""

    votes, conflicts, broken = _order_votes(columns, centres)
    order = _series_order(columns, centres)
    del order
    multi = [column for column in columns if len(column.bands) >= 2]
    single = [column for column in columns if len(column.bands) == 1]
    total_bands = sum(len(column.bands) for column in columns)
    recurring = sum(
        1
        for centre in centres
        if sum(
            1
            for column in columns
            if any(_colour_distance(band.colour, centre) <= _COLOUR_TOL for band in column.bands)
        )
        > 1
    )

    if (
        len(centres) >= 2
        and len(multi) >= 2
        and len(multi) >= 0.4 * len(columns)
        and conflicts == 0
        and broken == 0
    ):
        share = len(multi) / len(columns)
        recurrence = recurring / len(centres)
        agreement = 1.0 if votes == 0 else max(0.0, 1.0 - conflicts / votes)
        return "stacked", min(1.0, 0.35 + 0.40 * share + 0.15 * agreement + 0.10 * recurrence)

    if len(centres) >= 2 and len(columns) >= 4 and len(single) >= 0.8 * len(columns):
        grouped, confidence = _grouped_evidence(columns, centres)
        if grouped:
            return "grouped", confidence

    if columns and total_bands:
        dominant = max(
            sum(
                1
                for column in columns
                for band in column.bands
                if _colour_distance(band.colour, centre) <= _COLOUR_TOL
            )
            for centre in centres
        )
        return "plain", min(1.0, 0.3 + 0.7 * dominant / total_bands)
    return "unknown", 0.0


def _grouped_evidence(columns: list[_Column], centres: list[tuple[int, int, int]]) -> tuple[bool, float]:
    """Side-by-side colour sets: narrow gaps inside a group, wide gaps between them."""

    gaps = [later.left - earlier.right for earlier, later in zip(columns, columns[1:], strict=False)]
    gaps = [gap for gap in gaps if gap > 0]
    if not gaps:
        return False, 0.0
    narrow, wide = float(np.min(gaps)), float(np.max(gaps))
    if wide <= 2.5 * max(narrow, 1.0):
        return False, 0.0
    groups: list[list[_Column]] = [[columns[0]]]
    for column in columns[1:]:
        gap = column.left - groups[-1][-1].right
        if gap < (wide + narrow) / 2:
            groups[-1].append(column)
        else:
            groups.append([column])
    sizes = [len(group) for group in groups]
    if len(set(sizes)) != 1 or min(sizes) < 2:
        return False, 0.0
    patterns = {
        tuple(_nearest_cluster(column.bands[0].colour, centres) for column in group) for group in groups
    }
    if len(patterns) != 1 or any(len(pattern) != len(set(pattern)) for pattern in patterns):
        return False, 0.0
    return True, 0.75


# --- legend: series colours to names ---


def _greyish(colour: tuple[int, int, int]) -> bool:
    return float(np.ptp(np.asarray(colour, dtype=float))) <= _LEGEND_GREY_SPREAD


def _colour_difference(drawn: tuple[int, int, int], sample: tuple[int, int, int]) -> float:
    """How unlike a band colour a legend sample is: full colour, mean lightness for greys."""

    if _greyish(drawn) or _greyish(sample):
        return abs(float(np.mean(drawn)) - float(np.mean(sample))) / 2.0
    return _colour_distance(drawn, sample)


def _legend_names(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    region_box: OcrBox,
    centres: list[tuple[int, int, int]],
) -> list[str | None]:
    """Each series colour's legend name, or ``None`` where no entry matched.

    The line-chart legend machinery reads samples beside legend lines first; a
    colour-swatch legend it misses falls back to finding solid colour patches
    near their text, away from the plot.
    """

    names: list[str | None] = [None] * len(centres)
    if len(centres) < 2:
        return names
    entries: list[tuple[tuple[int, int, int], str]] = []
    for entry in _legend_entries(image, ocr, roles):
        colour = np.asarray(entry.colour).ravel()[:3]
        if colour.size >= 3:
            entries.append(((int(colour[0]), int(colour[1]), int(colour[2])), entry.text))
    if len(entries) < 2:
        entries = _swatch_entries(image, ocr, region_box, centres)
    pairs: list[tuple[float, int, int]] = [
        (_colour_difference(centre, colour), centre_index, entry_index)
        for centre_index, centre in enumerate(centres)
        for entry_index, (colour, _) in enumerate(entries)
    ]
    taken: set[int] = set()
    used: set[int] = set()
    for difference, centre_index, entry_index in sorted(pairs):
        if difference > _LEGEND_MAX or centre_index in taken or entry_index in used:
            continue
        taken.add(centre_index)
        used.add(entry_index)
        names[centre_index] = entries[entry_index][1]
    return names


def _swatch_entries(
    image: np.ndarray,
    ocr: OcrOutput,
    region_box: OcrBox,
    centres: list[tuple[int, int, int]],
) -> list[tuple[tuple[int, int, int], str]]:
    """Legend swatches as (colour, name): small solid patches beside their text.

    Swatches are searched everywhere for two reasons found the hard way: the
    plot-region detector stretches its bottom edge onto legend squares drawn
    below the plot, and a legend block that overlaps the region happens too.
    A swatch is bounded by the text height -- a real column band dwarfs that,
    so bands never pair with stray text -- and each patch must have its text
    close beside it, on the right.
    """
    del region_box
    if image.ndim < 3 or not ocr.tokens:
        return []
    text = np.zeros(image.shape[:2], dtype=bool)
    for token in ocr.tokens:
        text[
            max(int(token.box.top), 0) : int(np.ceil(token.box.bottom)),
            max(int(token.box.left), 0) : int(np.ceil(token.box.right)),
        ] = True
    text_height = float(np.median([token.box.height for token in ocr.tokens]))
    if text_height <= 0:
        return []
    patches: list[tuple[tuple[int, int, int], int, int, float, float]] = []
    for centre in centres:
        close = np.abs(image[:, :, :3].astype(float) - np.asarray(centre, dtype=float))
        mask = (close.max(axis=2) <= _COLOUR_TOL) & ~text
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for index in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[index].tolist()[:5])
            if area < _SWATCH_MIN_AREA:
                continue
            if not (
                _SWATCH_MIN_SIDE * text_height <= w <= _SWATCH_MAX_SIDE * text_height
                and _SWATCH_MIN_SIDE * text_height <= h <= _SWATCH_MAX_SIDE * text_height
            ):
                continue
            patches.append((centre, x, y, float(w), float(h)))
    swatches: list[tuple[tuple[int, int, int], str]] = []
    for colour, px, py, pw, ph in patches:
        near = [
            token
            for token in ocr.tokens
            if sum(character.isalpha() for character in token.original_text) >= 3
            and 0 <= token.box.left - (px + pw) <= _SWATCH_GAP * text_height
            and abs(token.box.center_y - (py + ph / 2)) <= 1.2 * text_height
        ]
        if near:
            swatches.append((colour, min(near, key=lambda token: token.box.left).original_text.strip()))
    names: dict[tuple[int, int, int], str] = {}
    for colour, name in swatches:
        names.setdefault(colour, name)
    return list(names.items())


# --- labels and printed totals, from the working-frame OCR ---


def _column_labels(work_ocr: OcrOutput, roles: RoleInferenceResult, columns: list[_Column]) -> list[str]:
    """Each column's category label: the x-label tokens whose slot it lands in."""

    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    labels = [token for token in work_ocr.tokens if role.get(token.token_id) == "x_label"]
    if not labels or not columns:
        return [""] * len(columns)
    heights = float(np.median([token.box.height for token in labels]))
    pitch = (
        float(np.median(np.diff(sorted(token.box.center_x for token in labels))))
        if len(labels) > 1
        else _LABEL_MERGE
    )
    centres = _merged([token.box.center_x for token in labels], _LABEL_MERGE)
    names: list[str] = []
    for column in columns:
        nearest = min(centres, key=lambda centre: abs(centre - column.centre_x))
        if abs(nearest - column.centre_x) > max(pitch, _LABEL_MERGE) + 4.0:
            names.append("")
            continue
        rows = sorted(
            (token for token in labels if abs(token.box.center_x - nearest) <= _LABEL_MERGE + 2.0),
            key=lambda token: (token.box.top, token.box.left),
        )
        lines: list[str] = []
        for token in rows:
            if lines and token.box.top - rows[0].box.top > 2.5 * heights:
                break  # a wrapped label's continuation lines stay; a stray row below stops it
            lines.append(" ".join(token.original_text.split()))
        names.append(" ".join(lines))
    return names


def _printed_totals(
    work_ocr: OcrOutput, roles: RoleInferenceResult, columns: list[_Column]
) -> list[float | None]:
    """The bare number printed at each column's tip, on the tip's side of it."""

    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    candidates: list[tuple[OcrToken, float]] = []
    for token in work_ocr.tokens:
        parsed = parse_numeric_token(token.normalized_text)
        if (
            role.get(token.token_id) == "other"
            and parsed is not None
            and abs(parsed.value) > 0
            and sum(character.isalpha() for character in token.original_text) <= 2
        ):
            candidates.append((token, parsed.value))
    totals: list[float | None] = [None] * len(columns)
    if not candidates:
        return totals
    heights = float(np.median([token.box.height for token, _ in candidates]))
    for index, column in enumerate(columns):
        for token, value in candidates:
            if not column.left - 3.0 <= token.box.center_x <= column.right + 3.0:
                continue
            if column.direction > 0:
                distance = (token.box.bottom - column.far) / heights  # just above the tip
            else:
                distance = (column.far - token.box.top) / heights  # just below the tip
            if -_TOTAL_NEAR <= distance <= _TOTAL_REACH:
                totals[index] = value
                break
    return totals


# --- the reading itself ---


def read_stacked_bars(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    region: PlotRegion,
    orientation: str,
    calibration: YCalibrationResult,
) -> StackedBars:
    """Read a bar chart's columns as stacked colour bands, with the kind verdict.

    Always works inside ``region``'s plot box, upright: a horizontal chart is
    turned a quarter with its OCR and its calibration, one code path for both
    orientations. The returned model carries the geometric kind (``stacked``,
    ``plain``, ``grouped``, ``unknown``) and its confidence; values, series
    names and the verified check are filled in for the stacked kind alone, so
    the caller can attach it only when the kind detector fires stacked.
    """

    frame = _Frame(image, ocr, orientation, region.box, calibration)
    columns = _trace_columns(frame, frame.box)
    baseline, direction = _baseline_and_direction(columns, frame.calibration)
    if baseline is None or len(columns) < 2:
        return StackedBars(kind="unknown", vertical=orientation == "vertical", confidence=0.0)
    anchored = _anchor_columns(columns, baseline)
    if len(anchored) < 2:
        return StackedBars(kind="unknown", vertical=orientation == "vertical", confidence=0.0)
    centres = _colour_clusters(anchored)
    kind, confidence = _classify(anchored, centres)
    if kind != "stacked":
        return StackedBars(kind=kind, vertical=orientation == "vertical", confidence=confidence)

    order = _series_order(anchored, centres)
    position_of = {cluster: position for position, cluster in enumerate(order)}
    names = _legend_names(image, ocr, roles, region.box, centres)

    # values: the calibrated axis first; printed column totals second
    axis_source: Literal["calibrated", "printed", "none"] = (
        "calibrated" if frame.calibration.succeeded else "none"
    )
    printed = _printed_totals(frame.ocr, roles, anchored)
    scale_per_value: float | None = None
    if axis_source == "none":
        pairs = [
            (column.span, total)
            for column, total in zip(anchored, printed, strict=True)
            if total is not None and abs(total) > 0
        ]
        if len(pairs) >= 2 and all(span > 0 for span, _ in pairs):
            axis_source = "printed"
            scale_per_value = float(np.median([span / abs(total) for span, total in pairs]))

    def cumulative(row: float) -> float | None:
        """The value reached ``row`` pixels from the baseline along the column."""

        value = frame.value_at(row)
        base = frame.value_at(baseline)
        if value is None or base is None:
            return None
        return value - base

    labels = _column_labels(frame.ocr, roles, anchored)
    model_columns: list[StackedColumn] = []
    for column, label, printed_total in zip(anchored, labels, printed, strict=True):
        bands: list[StackedBand] = []
        previous = 0.0
        for band in column.bands:
            top, bottom = _image_edges(band.lo, band.hi, frame)
            cumulative_at_far = (
                cumulative(band.cumulative_row(column.direction)) if axis_source == "calibrated" else None
            )
            band_value = (
                cumulative_at_far - previous
                if cumulative_at_far is not None
                else (band.length * column.direction / scale_per_value if scale_per_value else None)
            )
            if cumulative_at_far is not None:
                previous = cumulative_at_far
            elif band_value is not None:
                previous += band_value
            cluster = _nearest_cluster(band.colour, centres)
            bands.append(
                StackedBand(
                    series_index=position_of.get(cluster, 0),
                    colour=band.colour,
                    top=top,
                    bottom=bottom,
                    length=band.length,
                    value=band_value,
                    cumulative=cumulative_at_far,
                    share=None,
                )
            )
        total_value = bands[-1].cumulative if bands else None
        for drawn in bands:
            if drawn.value is not None and total_value and abs(total_value) > 1e-9:
                drawn.share = drawn.value / total_value
        edge_lo = min(band.lo for band in column.bands)
        edge_hi = max(band.hi for band in column.bands)
        column_top, column_bottom = _image_edges(edge_lo, edge_hi, frame)
        model_columns.append(
            StackedColumn(
                label=label,
                bands=bands,
                top=column_top,
                bottom=column_bottom,
                total=total_value,
                printed_total=printed_total,
                tiled=_column_tiled(column, baseline),
            )
        )

    # the printed-total check, in pixels as the plain bar readers do it: the
    # axis's zero row is the reference when the scale knows one, the baseline else
    fits: list[bool] = []
    for model_column, column in zip(model_columns, anchored, strict=True):
        printed_total = model_column.printed_total
        if printed_total is None or abs(printed_total) <= 0:
            continue
        scale = None
        if axis_source == "calibrated" and frame.calibration.slope:
            scale = abs(1.0 / frame.calibration.slope)
        elif scale_per_value:
            scale = scale_per_value
        if not scale:
            continue
        reference = baseline
        knows_zero = axis_source == "calibrated" and frame.calibration.intercept is not None
        if knows_zero and frame.calibration.slope:
            assert frame.calibration.intercept is not None
            zero_row = -frame.calibration.intercept / frame.calibration.slope
            if min(band.lo for band in column.bands) <= zero_row <= max(band.hi for band in column.bands):
                reference = zero_row
        measured = abs(column.bands[-1].far(column.direction) - reference) + 1.0
        expected = abs(printed_total) * scale
        fits.append(abs(measured - expected) <= max(_LENGTH_PIXELS, _LENGTH_SHARE * expected))
    agreement = sum(fits) / len(fits) if fits else 0.0

    tiled_all = all(_column_tiled(column, baseline) for column in anchored if len(column.bands) >= 2)
    verified = tiled_all and axis_source != "none" and (not fits or agreement >= _MIN_TOTAL_AGREEMENT)

    series = [
        StackedSeries(
            index=position,
            colour=centres[cluster],
            name=names[cluster] if cluster < len(names) else None,
        )
        for position, cluster in enumerate(order)
    ]
    return StackedBars(
        kind=kind,
        vertical=orientation == "vertical",
        confidence=confidence,
        series=series,
        columns=model_columns,
        axis_source=axis_source,
        agreement=agreement,
        verified=verified,
    )


def _image_edges(lo: float, hi: float, frame: _Frame) -> tuple[float, float]:
    """A working-frame y span as the model's (top, bottom) edges, image terms.

    Vertical charts: pixel y. Horizontal ones: pixel x along the value
    direction, because the quarter turn runs the image's axes against each
    other (image x = W - y for this span).
    """

    lo, hi = min(lo, hi), max(lo, hi)
    if frame.orientation == "horizontal":
        return frame.origin_width - hi, frame.origin_width - lo
    return lo, hi
