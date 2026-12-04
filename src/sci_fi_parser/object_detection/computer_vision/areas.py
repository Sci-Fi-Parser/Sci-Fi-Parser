"""Find series drawn as filled areas in a line chart's plot box.

Fund reports draw the fund as a shaded area under its value, with its benchmarks as lines
over it, and some draw every series as a layer of a stacked area. The line tracer sees a
fill as ink: its rim and the strokes over it come back as extra series. Here a fill is read
column by column instead:

1. Each column of the plot box is cut into segments where the colour jumps (Lab, two rows
   apart, so a soft JPEG edge still counts once). Rows inside OCR text boxes are skipped.
   A gradient changes slowly and does not cut.
2. Segments no taller than a stroke are lines, gridlines or rims. A long segment not of the
   background colour is a piece of fill; two long pieces of one colour with only a stroke
   between them are one piece. Fill colours are found commonest first, so a colour between
   two layers never seeds a fill of its own.
3. In each column a fill stands on its lowest long piece (on the base, or on the fill below).
   Its top is found by walking up from there through lines, however thick, and through
   segments of the fill's colour, however short (a thick line can leave a sliver of fill
   above it), and stopping at a long segment of the background or of another fill (the
   layer above). The tops are then smoothed across columns.
4. A fill present in enough of the box's columns is an area if it stands on something in
   most of them: the bottom of the box, or the top of an area below it (a stacked layer,
   whose ``stands_on`` names that area). A thick line in a large image is a long segment
   too, but it floats. A fill that reaches the box's top in most columns is a shaded band,
   not a series.

An area's value is its top edge, which is what the axis measures. The background is taken
from the top rows of the box, which fills rarely reach, since a fill can cover most of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..models import OcrOutput

# Lab difference between rows two apart that ends a segment.
_EDGE = 10.0
# Segments up to this many rows tall are strokes: lines, gridlines, a fill's rim.
_STROKE = 7
# Segment colours this close (largest Lab channel difference) are one fill.
_SAME = 10.0
# Inside a fill's span, a pixel this close to its colour is the fill's (JPEG noise included);
# farther off it is a line over the fill.
_OWN = 25.0
# A fill's top is smoothed with a running median over this many columns: a line crossing it
# can cut the walk short in a column or two.
_SMOOTH = 7
# A segment this close to the background colour is background.
_BACKGROUND = 14.0
# The background is the median colour of this top share of the box.
_TOP_SHARE = 0.125
# An area holds a piece in at least this share of the box's columns ...
_MIN_COVER = 0.4
# ... and is a shaded band when its top is within this many rows of the box's top in more
# than this share of them.
_BAND_ROWS = 2
_BAND_SHARE = 0.5
# An area stands on the box's bottom, or on another area's top, in this share of its columns:
# its bottom within this many rows (plus this share of the box's height) of it.
_GROUND_SHARE = 0.6
_GROUND_ROWS = _STROKE + 2
_GROUND_HEIGHT = 0.02
# One on the bottom is, in the median column, at least this many strokes and this share of
# the box tall: a thick line drawn along the bottom is not.
_FLOOR_STROKES = 2
_FLOOR_HEIGHT = 0.06


@dataclass
class FilledArea:
    """One filled series: its top and bottom row per image column, and its own pixels."""

    colour: tuple[int, int, int]  # BGR
    tops: dict[int, int]
    bottoms: dict[int, int]
    pixels: np.ndarray  # bool, the plot box's shape: pixels of the fill's colour in its span
    stands_on: int | None = None  # index of the area this one is stacked on

    @property
    def cover(self) -> int:
        return len(self.tops)


@dataclass
class _Segment:
    top: int  # rows of the box, end exclusive
    end: int
    colour: np.ndarray  # Lab, median

    @property
    def long(self) -> bool:
        return self.end - self.top > _STROKE


def _segments(lab: np.ndarray, keep: np.ndarray) -> list[_Segment]:
    """One column's segments, top to bottom; rows outside ``keep`` are skipped."""

    rows = np.flatnonzero(keep)
    if rows.size < 3:
        return []
    values = lab[rows]
    jump = np.zeros(rows.size, dtype=bool)
    jump[1:-1] = np.abs(values[2:] - values[:-2]).max(axis=1) > _EDGE
    segments, start = [], 0
    for index in range(1, rows.size + 1):
        # a run of jumping rows is one edge; a step between rows k - 1 and k makes rows k - 1
        # and k jump, so the new segment starts one row after the run's first
        if index == rows.size or (jump[index] and not jump[index - 1]):
            cut = min(index + 1, rows.size)
            segments.append(
                _Segment(int(rows[start]), int(rows[cut - 1]) + 1, np.median(values[start:cut], axis=0))
            )
            start = cut
    return segments


def _pieces(segments: list[_Segment]) -> list[_Segment]:
    """The long segments, two of one colour with only a stroke between them joined."""

    out: list[_Segment] = []
    for segment in segments:
        if not segment.long:
            continue
        if out and _alike(out[-1].colour, segment.colour) and segment.top - out[-1].end <= _STROKE + 2:
            out[-1] = _Segment(out[-1].top, segment.end, out[-1].colour)
            continue
        out.append(segment)
    return out


def _alike(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(np.abs(first - second).max() < _SAME)


def _top(segments: list[_Segment], base: _Segment, colour: np.ndarray, stops: list[np.ndarray]) -> int:
    """The fill's top above ``base``: up through lines and the fill's own colour, to the first
    long segment of a ``stops`` colour (the background, another fill).

    Past a short gap of a stop colour, only a long stretch of the fill's colour is fill: a
    pale gridline's blurred edge can match a pale fill's colour.
    """

    top, crossed = base.top, False
    for segment in reversed([segment for segment in segments if segment.end <= base.top]):
        if _alike(segment.colour, colour):
            if segment.long or not crossed:
                top = segment.top
        elif any(_near(segment.colour, stop) for stop in stops):
            if segment.long:
                break
            crossed = True
    return top


def _near(colour: np.ndarray, stop: np.ndarray) -> bool:
    return bool(np.abs(colour - stop).max() < _BACKGROUND)


def _smoothed(spans: dict[int, tuple[int, int]]) -> dict[int, tuple[int, int]]:
    """``spans`` with each top replaced by the median of the tops of its neighbouring columns."""

    columns = sorted(spans)
    tops = np.array([spans[column][0] for column in columns])
    half = _SMOOTH // 2
    out = {}
    for index, column in enumerate(columns):
        near = [
            tops[other]
            for other in range(max(index - half, 0), min(index + half + 1, len(columns)))
            if abs(columns[other] - column) <= half
        ]
        out[column] = (int(np.median(near)), spans[column][1])
    return out


def _on(spans: dict[int, tuple[int, int]], below: dict[int, tuple[int, int]], reach: float) -> float:
    """Share of ``spans``' columns whose bottom meets the top of ``below``."""

    return float(
        np.mean(
            [column in below and abs(end - below[column][0]) <= reach for column, (_, end) in spans.items()]
        )
    )


def find_areas(
    image: np.ndarray, bounds: tuple[int, int, int, int], ocr: OcrOutput | None = None
) -> tuple[list[FilledArea], np.ndarray]:
    """Filled series inside ``bounds`` (left, top, right, bottom, image pixels), and the box's
    background colour (BGR). Areas come lowest first."""

    left, top, right, bottom = bounds
    crop = image[top:bottom, left:right, :3]
    height, width = crop.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2LAB).astype(np.float32)
    head = max(2, int(_TOP_SHARE * height))
    background_bgr = np.median(crop[:head].reshape(-1, 3), axis=0)
    background = np.median(lab[:head].reshape(-1, 3), axis=0)
    # a quick look first: without a fill, few columns hold a tall unbroken run of ink
    inked = np.abs(lab - background).max(axis=2) >= _BACKGROUND
    run = longest = np.zeros(width, dtype=int)
    for row in inked:
        run = (run + 1) * row
        longest = np.maximum(longest, run)
    if np.mean(longest >= max(_FLOOR_STROKES * _STROKE, _FLOOR_HEIGHT * height)) < _MIN_COVER:
        return [], background_bgr
    text = np.zeros((height, width), dtype=bool)
    for token in ocr.tokens if ocr is not None else []:
        x0, y0 = int(token.box.left) - left - 1, int(token.box.top) - top - 1
        x1, y1 = int(np.ceil(token.box.right)) - left + 1, int(np.ceil(token.box.bottom)) - top + 1
        text[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = True
    columns = [_segments(lab[:, column], ~text[:, column]) for column in range(width)]
    pieces = [
        (column, piece)
        for column, segments in enumerate(columns)
        for piece in _pieces(segments)
        if not _alike(piece.colour, background) and np.abs(piece.colour - background).max() >= _BACKGROUND
    ]
    colours = np.array([piece.colour for _, piece in pieces]).reshape(-1, 3)
    weights = np.array([piece.end - piece.top for _, piece in pieces], dtype=float)
    unassigned = np.ones(len(pieces), dtype=bool)
    fills: list[tuple[np.ndarray, dict[int, _Segment]]] = []
    # a fill's colour is the commonest colour left, so a seed never falls between two layers
    while unassigned.any():
        bins = np.round(colours[unassigned] / (_SAME / 2)).astype(int)
        _, inverse = np.unique(bins, axis=0, return_inverse=True)
        mode = np.bincount(inverse.ravel(), weights=weights[unassigned]).argmax()
        seed = np.median(colours[unassigned][inverse.ravel() == mode], axis=0)
        members = unassigned & (np.abs(colours - seed).max(axis=1) < _SAME)
        unassigned &= ~members
        bases: dict[int, _Segment] = {}
        for index in np.flatnonzero(members):
            column, piece = pieces[index]
            if column not in bases or piece.end > bases[column].end:
                bases[column] = piece
        if len(bases) >= _MIN_COVER * width:
            fills.append((seed, bases))
    candidates = []
    for seed, bases in fills:
        stops = [background, *(other for other, _ in fills if other is not seed)]
        spans = {
            column: (_top(columns[column], base, seed, stops), base.end) for column, base in bases.items()
        }
        spans = _smoothed(spans)
        if np.mean([first <= _BAND_ROWS for first, _ in spans.values()]) <= _BAND_SHARE:
            candidates.append((seed, spans))
    # lowest first, so a layer's ground is known before it is judged
    candidates.sort(key=lambda item: -float(np.median([first for first, _ in item[1].values()])))
    reach = _GROUND_ROWS + _GROUND_HEIGHT * height
    areas: list[FilledArea] = []
    accepted: list[dict[int, tuple[int, int]]] = []
    for seed, spans in candidates:
        # a thin layer near the bottom stands on the layer under it, not on the floor
        stands_on = next(
            (
                index
                for index in range(len(accepted) - 1, -1, -1)
                if _on(spans, accepted[index], reach) >= _GROUND_SHARE
            ),
            None,
        )
        floor = np.mean([end >= height - reach for _, end in spans.values()])
        tall = np.median([end - first for first, end in spans.values()])
        if stands_on is None and (
            floor < _GROUND_SHARE or tall < max(_FLOOR_STROKES * _STROKE, _FLOOR_HEIGHT * height)
        ):
            continue  # a thick line, floating or along the bottom, not a fill
        own = np.abs(lab - seed).max(axis=2) < _OWN
        pixels = np.zeros((height, width), dtype=bool)
        for column, (first, end) in spans.items():
            pixels[first:end, column] = own[first:end, column]
        bgr = cv2.cvtColor(np.clip(seed, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)[0, 0]
        accepted.append(spans)
        areas.append(
            FilledArea(
                colour=tuple(int(value) for value in bgr),
                tops={column + left: first + top for column, (first, _) in spans.items()},
                bottoms={column + left: end + top for column, (_, end) in spans.items()},
                pixels=pixels,
                stands_on=stands_on,
            )
        )
    return areas, background_bgr
