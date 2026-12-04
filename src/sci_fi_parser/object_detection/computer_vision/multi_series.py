"""Trace every series of a line chart that draws more than one.

Fund reports plot a fund against its benchmarks: two to six lines that start at the same
point, run close together and cross, told apart by colour or, in black-and-white print,
by line style (solid, dashed, dotted, thin grey). The single-series tracer joins ink
components, so touching lines become one component and its column median runs between
them. Here a series is instead the best path through the ink, one series at a time.

1. Ink is whatever differs from the plot box's median colour. Rows and columns that are
   almost all ink are gridlines and spines, and so is a thin straight line with nearly
   empty rows beside it, however pale or dashed; text boxes and a framed legend inside
   the plot are not data. None of these count for or against a path.
2. Ink colours are clustered. A weak cluster that mostly touches a coloured one is the
   blurred edge of that line, not a line of its own. All grey ink is one class: grey
   levels do not separate black-and-white series, since a thin black dotted line is as
   light as a grey solid one.
3. Per colour, the best path left to right is found by dynamic programming: a column on
   unclaimed ink of the colour scores, a column on background costs, moving along a
   vertical run of ink is free and jumping across background is not. The path may start
   and end anywhere. Its ink is then claimed, which leaves it passable but worthless, and
   the search repeats: the next path is the next series, which may share a stretch with
   the first where the two coincide. A dashed line is found after the solid ones, since
   its gaps cost.
   Two lines of one class that meet can each be continued as the other, since the
   search has nothing to prefer; afterwards, where two such paths meet, their tails are
   exchanged if that lets both keep the shade of grey they had before the meeting.
4. Not every path is a series. One whose ink mostly touches a series already found is
   that series' edge (the blur of a thick stroke, the ends of its dashes); one that gains
   ink only in short pieces joined by rides along another series is that series' markers;
   one that is dead level across the plot is a gridline. These are dropped, and a path
   that gains little ink ends the search for that colour. Two paths at the same height
   that take turns being on their own ink are one line whose colour varies (a thin line
   in a JPEG), and are joined.

Each series comes back as a ``LineTrace`` (columns on the series' own ink are ``piece``,
on ink shared with another series ``walk``, on background ``fill``) with its colour,
stroke thickness and the share of its span that is inked, which is what tells solid from
dashed from dotted when matching a legend.

Measured on line charts from SEC fund filings (``bench-funds``), and for false alarms on
the real Benetech line charts, which all draw one series: there the tracer must find one.
A series drawn as a filled area (``areas.py``) is found first: its pixels are left out of
the ink, so its rim and the strokes over it are not traced, and its top edge comes back as a
series of its own, unless a traced line runs along that edge (the fill's own outline).

Known limits: lines of one colour and style that coincide over most of their length come
out as one series; a dotted line among other black lines can pick up a neighbour's
stretch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..models import LineTrace, OcrOutput, PlotRegion
from .areas import FilledArea, find_areas

# Ink differs from the plot's background colour by this much in some channel.
_INK_MIN = 20.0
_INK_SHARE = 0.10
# A row or column of ink covering this share of the box is a gridline or spine.
_GRID_SHARE = 0.85
# A thin straight line inking this share of its row, with far less ink beside it, is a
# gridline too.
_THIN_LINE_SHARE = 0.4
_EDGE_ROWS = 3
_THIN_LINE_MAX = 3
_THIN_LINE_BESIDE = 0.5
# A text box this many typical text heights thick both ways is a misread of the chart.
_TEXT_MAX_THICKNESS = 3.0
# Colours closer than this (BGR distance) are one cluster.
_COLOUR_MERGE = 60.0
_COLOUR_BIN = 16
_SEED_SAME = 20.0  # legend colours this close are one sample read twice
# A cluster is a line's blurred edge when this share of it touches a stronger cluster.
_FRINGE_TOUCH = 0.6
_FRINGE_CONTRAST = 0.8
# A colour whose channels differ by more than this is not a grey.
_COLOURED = 40.0
# Path search.
_GAP_COST = 0.25
_CLAIMED_REWARD = 0.02
_JUMP_MAX = 5
_JUMP_COST = 0.4
_RUN_MOVE_COST = 0.01
_MAX_BACKGROUND_RUN = 24
_MAX_SERIES_PER_COLOUR = 8
# A series gains ink on at least this share of the plot width, and this many columns.
_MIN_GAIN_SHARE = 0.12
_MIN_GAIN_COLUMNS = 20
# A path is another series' edge when this share of the ink it gains touches that series.
_GHOST_SHARE = 0.7
_THICK_RUN = 2.5
# A series runs on its own (on its ink or over its gaps, not along another series) in
# stretches of at least this many columns, or this share of the plot width.
_MIN_OWN_RUN = 12
_MIN_OWN_RUN_SHARE = 0.03
_MAX_OWN_BLUR = 4
# A path within this many rows over this share of the plot width is a level line.
_LEVEL_RANGE = 1.5
# pixels around a hidden box (a legend's line sample) that are hidden with it: its blurred edge
_HIDDEN_PAD = 2
_LEVEL_SPAN = 0.6
# Two paths are one line when they overlap and agree in height over this share of the
# shorter one, and are almost never both on their own ink at different heights.
_SAME_LINE_OVERLAP = 0.8
_SAME_LINE_APART = 0.1
_TICK_EDGE_MARGIN = 12
# Untangling two lines of one class where they meet: shades over this many columns before
# and after, at least this many of them on the line's own ink; tails are exchanged when
# that brings the two shade changes down by more than this many grey levels in all.
_SHADE_WINDOW = 40
_SHADE_MIN_COLUMNS = 6
_SHADE_MARGIN = 40.0
_UNTANGLE_ROUNDS = 20
# A legend frame: two long horizontal strokes with the same extent, joined at both ends.
_FRAME_MIN_SIDE = 12
_FRAME_STROKE = 25
_FRAME_ALIGN = 4
_FRAME_COVER = 0.8
_FRAME_PAD = 12
# A traced line is a fill's outline when it runs within its thickness plus this many rows of
# the fill's top over this share of the fill's columns; a thin one (the fill's rim) over the
# smaller share. A line of its own may run along the fill for a while.
_OUTLINE_ROWS = 2.0
_OUTLINE_SHARE = 0.8
_RIM_SHARE = 0.7
# An outline this thick is the series' line; a thinner one is the fill's rim.
_OUTLINE_STROKE = 2.0
# A fill's rim: rows this close to it whose colour is within this distance (BGR) of a blend
# of the fill and a colour nearby.
_RIM_ROWS = 3
_RIM_OFF = 20.0
# The other colour is read this many rows away; the edge pixel is at most this share of the
# way to it, and the two differ by at least this much.
_RIM_REACH = 2
_RIM_MIX = 0.85
_RIM_CONTRAST = 40.0
# Stroke thickness given to a fill's series, for matching a legend's filled swatch.
_AREA_THICKNESS = 8.0
# A series whose own new ink is under this share of its columns, and which runs within this
# many rows of another series over this share of its columns, rides that series (not data).
_RIDER_OWN = 0.25
_RIDER_ROWS = 2.0
_RIDER_SHARED = 0.5


@dataclass
class TracedSeries:
    """One series' trace and the drawing style that identifies it."""

    trace: LineTrace
    colour: tuple[int, int, int]  # BGR
    thickness: float  # median stroke thickness, pixels
    duty: float  # share of the trace's span drawn in ink: about 1 solid, less dashed or dotted
    # for a layer of a stacked area, the layer it is stacked on: its value is the difference
    base: TracedSeries | None = None
    # mostly another series' ink, owning little of its own: an annotation arrow or a callout's
    # edge, or a real line hidden under another for most of its run (see _rides_another)
    rider: bool = False


def _frames(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of rectangles drawn inside the box, e.g. a legend frame."""

    height, width = ink.shape
    stroke = cv2.getStructuringElement(cv2.MORPH_RECT, (_FRAME_STROKE, 1))
    horizontal = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, stroke)
    count, _, stats, _ = cv2.connectedComponentsWithStats(horizontal, connectivity=8)
    strokes = [
        (int(top + h // 2), int(left), int(left + w - 1))
        for left, top, w, h, _ in stats[1:count]
        if h <= 4 and w < 0.95 * width
    ]
    frames = []
    for index, (row, left, right) in enumerate(strokes):
        for other_row, other_left, other_right in strokes[index + 1 :]:
            top, bottom = sorted((row, other_row))
            if (
                bottom - top < _FRAME_MIN_SIDE
                or abs(left - other_left) > _FRAME_ALIGN
                or abs(right - other_right) > _FRAME_ALIGN
            ):
                continue
            sides = [
                ink[top:bottom, max(column - 2, 0) : column + 3].any(axis=1).mean()
                for column in (left, right)
            ]
            if min(sides) >= _FRAME_COVER:
                frames.append((left, top, right, bottom))
    return frames


def _thin_lines(share: np.ndarray) -> np.ndarray:
    """Rows (or columns) of a thin straight line across the box, given each one's inked share.

    A pale or dashed gridline inks far less of its row than a spine does, but it is thin
    and the rows beside it are nearly empty; a series that runs level is thicker, or
    wanders off the row.
    """

    lines = np.zeros(share.size, dtype=bool)
    index = 0
    while index < share.size:
        if share[index] <= _THIN_LINE_SHARE:
            index += 1
            continue
        end = index
        while end + 1 < share.size and share[end + 1] > _THIN_LINE_SHARE:
            end += 1
        beside = [
            share[position]
            for position in (index - 2, index - 3, end + 2, end + 3)
            if 0 <= position < share.size
        ]
        peak = float(share[index : end + 1].max())
        if end - index < _THIN_LINE_MAX and max(beside, default=0.0) < _THIN_LINE_BESIDE * peak:
            lines[max(index - 1, 0) : end + 2] = True
        index = end + 1
    return lines


def _neutral_mask(
    ink: np.ndarray, faint: np.ndarray, pad: tuple[int, int], ocr: OcrOutput | None, left: int, top: int
) -> np.ndarray:
    """Pixels of the plot box that are not data: gridlines, spines, text, a framed legend.

    ``ink`` reaches ``pad`` (columns, rows) beyond the box on every side, so a legend frame
    that the box edge runs along is seen whole; the result is the box alone. ``faint`` is
    ink at half the contrast, which is what a pale gridline needs to show in full.
    """

    pad_x, pad_y = pad
    inner = ink[pad_y : ink.shape[0] - pad_y, pad_x : ink.shape[1] - pad_x]
    faint = faint[pad_y : ink.shape[0] - pad_y, pad_x : ink.shape[1] - pad_x]
    neutral = np.zeros(inner.shape, dtype=bool)
    for axis in (1, 0):
        share = inner.mean(axis=axis)
        lines = (share > _GRID_SHARE) | _thin_lines(faint.mean(axis=axis))
        # a line along the box's own edge is the frame, whatever lies beyond it
        edge = np.zeros(share.size, dtype=bool)
        edge[:_EDGE_ROWS] = edge[-_EDGE_ROWS:] = True
        lines |= edge & (share > _THIN_LINE_SHARE)
        if axis == 1:
            neutral[lines, :] = True
        else:
            neutral[:, lines] = True
    boxes = []
    if ocr is not None and ocr.tokens:
        typical = float(np.median([token.box.height for token in ocr.tokens]))
        for token in ocr.tokens:
            if min(token.box.width, token.box.height) > _TEXT_MAX_THICKNESS * typical:
                continue
            box = (
                int(token.box.left) - left - 1,
                int(token.box.top) - top - 1,
                int(np.ceil(token.box.right)) - left + 1,
                int(np.ceil(token.box.bottom)) - top + 1,
            )
            boxes.append(box)
            neutral[max(box[1], 0) : max(box[3], 0), max(box[0], 0) : max(box[2], 0)] = True
    for frame in _frames(ink):
        frame_left, frame_right = frame[0] - pad_x, frame[2] - pad_x
        frame_top, frame_bottom = frame[1] - pad_y, frame[3] - pad_y
        holds_text = any(
            frame_left <= (box[0] + box[2]) / 2 <= frame_right
            and frame_top <= (box[1] + box[3]) / 2 <= frame_bottom
            for box in boxes
        )
        if holds_text:
            neutral[
                max(frame_top - 2, 0) : max(frame_bottom + 3, 0),
                max(frame_left - 2, 0) : max(frame_right + 3, 0),
            ] = True
    return neutral


def _frequent_colours(
    means: np.ndarray, counts: np.ndarray, min_pixels: int, centres: list[np.ndarray]
) -> list[np.ndarray]:
    """``centres`` and then the commonest ink colours that are none of them, most common first."""

    centres = list(centres)
    for index in np.argsort(-counts):
        if counts[index] < min_pixels / 4:
            break
        if all(np.linalg.norm(means[index] - centre) > _COLOUR_MERGE for centre in centres):
            centres.append(means[index])
    return centres


def _colour_clusters(
    crop: np.ndarray,
    data: np.ndarray,
    background: np.ndarray,
    min_pixels: int,
    seeds: Sequence[tuple[int, int, int]] = (),
) -> list[np.ndarray]:
    """Masks of the data ink by colour: one per distinct colour, and one for all the grey ink.

    ``seeds`` are colours known to be series' (a legend's samples): each starts a cluster of
    its own, even when little of its line shows or another seed's colour is near.
    """

    pixels = crop[data].astype(float)
    if len(pixels) == 0:
        return []
    bins = (pixels // _COLOUR_BIN).astype(int)
    keys = bins[:, 0] * 10000 + bins[:, 1] * 100 + bins[:, 2]
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    means = np.zeros((len(unique), 3))
    np.add.at(means, inverse, pixels)
    means /= counts[:, None]
    centres: list[np.ndarray] = []
    for seed in seeds:
        seed_colour = np.array(seed, dtype=float)
        if float(seed_colour.max() - seed_colour.min()) > _COLOURED and all(
            np.linalg.norm(seed_colour - other) > _SEED_SAME for other in centres
        ):
            centres.append(seed_colour)
    seeded = len(centres)
    centres = _frequent_colours(means, counts, min_pixels, centres)

    if not centres:
        return []
    for _ in range(3):
        distance = np.linalg.norm(pixels[:, None, :] - np.array(centres)[None, :, :], axis=2)
        nearest = distance.argmin(axis=1)
        centres = [
            pixels[nearest == index].mean(axis=0) if (nearest == index).any() else centre
            for index, centre in enumerate(centres)
        ]
    # refinement can pull two centres onto one line's core and edge: join those again
    merged: list[int] = []
    for index, centre in enumerate(centres):
        same = next(
            (
                other
                for other in merged
                # two samples are two series, unless refinement pulled them onto one line
                if np.linalg.norm(centre - centres[other])
                <= (_SEED_SAME if index < seeded and other < seeded else _COLOUR_MERGE)
            ),
            index,
        )
        if same == index:
            merged.append(index)
        nearest[nearest == index] = same
    centres = [centres[index] for index in merged]
    rows, columns = np.nonzero(data)
    masks = []
    for index in merged:
        mask = np.zeros(data.shape, dtype=bool)
        chosen = nearest == index
        mask[rows[chosen], columns[chosen]] = True
        masks.append(mask)
    # a weak cluster hugging the coloured ones is their blurred edge
    contrast = [float(np.abs(centre - background).max()) for centre in centres]
    coloured = [float(centre.max() - centre.min()) > _COLOURED for centre in centres]
    order = sorted(range(len(centres)), key=lambda index: -contrast[index])
    kept: list[int] = []
    for index in order:
        if not masks[index].any():
            continue
        halos = [
            masks[index] & cv2.dilate(masks[strong].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            for strong in kept
            if coloured[strong] and contrast[index] <= _FRINGE_CONTRAST * contrast[strong]
        ]
        if halos and np.logical_or.reduce(halos).sum() >= _FRINGE_TOUCH * masks[index].sum():
            continue  # stays ink, so a path may cross it, but it is nobody's data
        kept.append(index)
    # grey levels do not separate black-and-white series (a thin black dotted line is as
    # light as a grey solid one), so all grey ink is one class and its series are peeled
    grey = np.zeros(data.shape, dtype=bool)
    classes = []
    for index in kept:
        if coloured[index]:
            classes.append(masks[index])
        else:
            grey |= masks[index]
    return [mask for mask in [*classes, grey] if mask.sum() >= min_pixels]


def _run_best(scores: np.ndarray, inked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best score reachable at each pixel by moving along its vertical ink run, and from where."""

    size = len(scores)
    index = np.arange(size)
    # every background pixel and every run start begins a new segment; lifting each segment
    # above the one before makes a running maximum restart there
    segment = np.cumsum(~inked | np.r_[True, ~inked[:-1]])
    lift = (float(scores.max() - scores.min()) + _RUN_MOVE_COST * size + 1.0) * segment
    ramp = _RUN_MOVE_COST * index
    best, source = scores.copy(), index.copy()
    # from a row above, then (everything reversed) from a row below
    for lifted, order in ((scores + ramp + lift, index), ((scores - ramp - lift)[::-1], index[::-1])):
        running = np.maximum.accumulate(lifted)
        where = order[np.maximum.accumulate(np.where(lifted == running, index, 0))]
        value = running - (ramp + lift)[order] * (1 if order[0] == 0 else -1)
        value, where = value[order], where[order]
        better = value > best
        best, source = np.where(better, value, best), np.where(better, where, source)
    return best, source


def _best_path(reward: np.ndarray, inked: np.ndarray) -> tuple[int, np.ndarray, np.ndarray] | None:
    """The highest-scoring left-to-right path: its first column and per-column entry and exit rows."""

    height, width = reward.shape
    offsets = range(-_JUMP_MAX, _JUMP_MAX + 1)
    costs = [_JUMP_COST * max(0, abs(offset) - 1) for offset in offsets]
    previous = np.full(height, -np.inf)
    came_from = np.full((width, height), -1, dtype=np.int32)
    entered_at = np.zeros((width, height), dtype=np.int32)
    best_score, best_end = 0.0, None
    rows = np.arange(height)
    padded = np.full(height + 2 * _JUMP_MAX, -np.inf)
    for x in range(width):
        padded[_JUMP_MAX : _JUMP_MAX + height] = previous
        stacked = np.stack(
            [
                padded[_JUMP_MAX - offset : _JUMP_MAX - offset + height] - cost
                for offset, cost in zip(offsets, costs, strict=True)
            ]
        )
        choice = stacked.argmax(axis=0)
        carried = stacked[choice, rows]
        fresh = carried <= 0.0  # starting here beats arriving
        entering = np.where(fresh, 0.0, carried) + reward[:, x]
        came_from[x] = np.where(fresh, -1, rows - (choice - _JUMP_MAX))
        previous, entered_at[x] = _run_best(entering, inked[:, x])
        top = int(previous.argmax())
        if previous[top] > best_score:
            best_score, best_end = float(previous[top]), (x, top)
    if best_end is None:
        return None
    x, row = best_end
    entries, exits = [], []
    while True:
        entry = int(entered_at[x, row])
        entries.append(entry)
        exits.append(row)
        row = int(came_from[x, entry])
        if row < 0:
            break
        x -= 1
    return x, np.array(entries[::-1]), np.array(exits[::-1])


def _run_bounds(inked: np.ndarray, row: int) -> tuple[int, int]:
    top = bottom = row
    while top > 0 and inked[top - 1]:
        top -= 1
    while bottom < len(inked) - 1 and inked[bottom + 1]:
        bottom += 1
    return top, bottom


@dataclass
class _Path:
    start: int
    rows: np.ndarray  # traced height per column
    gained: np.ndarray  # the column sits on ink no earlier series claimed
    blank: np.ndarray  # the column sits on background
    thickness: float


def _longest_stretch(gained: np.ndarray, blank: np.ndarray) -> tuple[int, int] | None:
    """First and last index of the stretch with the most gained ink between long background runs.

    A stretch may start on another series' ink but ends on its own: lines are drawn from
    a common start, so a series that begins under another one begins where that one
    does; past its own last ink it would only be following a neighbour.
    """

    stretches = []
    begin, last, run = None, None, 0
    for index, (on, off) in enumerate(zip(gained, blank, strict=True)):
        if not off and begin is None:
            begin = index
        if on:
            last = index
        run = run + 1 if off else 0
        if begin is not None and run > _MAX_BACKGROUND_RUN:
            if last is not None:
                stretches.append((begin, last))
            begin, last = None, None
    if begin is not None and last is not None:
        stretches.append((begin, last))
    if not stretches:
        return None
    return max(stretches, key=lambda stretch: gained[stretch[0] : stretch[1] + 1].sum())


def _trace_colour(
    colour_ink: np.ndarray, other_ink: np.ndarray, neutral: np.ndarray, taken: np.ndarray, min_gain: float
) -> list[_Path]:
    """The series drawn in one colour, strongest first; their ink is added to ``taken``.

    Ink already claimed, and ink of another colour, is worth next to nothing but costs
    nothing: a series hidden under another one runs on through it.
    """

    claimed = np.zeros(colour_ink.shape, dtype=bool)
    paths: list[_Path] = []
    for _ in range(_MAX_SERIES_PER_COLOUR):
        open_ink = colour_ink & ~claimed
        reward = np.where(
            open_ink,
            1.0,
            np.where(colour_ink | other_ink, _CLAIMED_REWARD, np.where(neutral, 0.0, -_GAP_COST)),
        )
        found = _best_path(reward, colour_ink)
        if found is None:
            break
        start, entries, exits = found
        columns = start + np.arange(len(entries))
        gained = np.array(
            [
                open_ink[min(entry, exit_) : max(entry, exit_) + 1, column].any()
                for entry, exit_, column in zip(entries, exits, columns, strict=True)
            ]
        )
        blank = np.array(
            [
                not (colour_ink[entry, column] or other_ink[entry, column] or neutral[entry, column])
                for entry, column in zip(entries, columns, strict=True)
            ]
        )
        stretch = _longest_stretch(gained, blank)
        if stretch is None:
            break
        first, final = stretch
        start += first
        entries, exits, gained, blank = (
            values[first : final + 1] for values in (entries, exits, gained, blank)
        )
        columns = start + np.arange(len(entries))
        if gained.sum() < min_gain:
            break
        bounds = [
            _run_bounds(colour_ink[:, column], int(entry)) if on else (int(entry), int(entry))
            for entry, column, on in zip(entries, columns, gained, strict=True)
        ]
        lengths = np.array([bottom - top + 1 for (top, bottom), on in zip(bounds, gained, strict=True) if on])
        thickness = float(np.median(lengths))
        rows = (entries + exits) / 2.0
        # the whole vertical run is claimed: what a path leaves of a spike or a thick stroke
        # would otherwise come back as a series of its own
        gained_ink = np.zeros(colour_ink.shape, dtype=bool)
        for index, ((top, bottom), on) in enumerate(zip(bounds, gained, strict=True)):
            if on:
                gained_ink[top : bottom + 1, columns[index]] = True
                if bottom - top + 1 <= _THICK_RUN * thickness:
                    rows[index] = (top + bottom) / 2.0
        gained_ink &= open_ink
        claimed |= gained_ink
        path = _Path(start=start, rows=rows, gained=gained, blank=blank, thickness=thickness)
        # an edge, a row of markers or a gridline is used up like a series, but is not one
        if _is_ghost(gained_ink, taken) or _rides(path, min_gain) or _is_level(path, colour_ink.shape[1]):
            continue
        taken |= gained_ink
        paths.append(path)
    return paths


def _rides(path: _Path, min_gain: float) -> bool:
    """Whether a path has too little run of its own: it gains ink only in short pieces.

    Markers on a line, and what is left of a thick stroke's corners, are short pieces of
    ink joined by a ride along the series they sit on. A dashed series runs on its own,
    over its gaps, wherever it is not hidden.
    """

    own = path.gained | path.blank
    shortest = max(_MIN_OWN_RUN, _MIN_OWN_RUN_SHARE * min_gain / _MIN_GAIN_SHARE)
    total = run = ride = 0
    for on in own:
        if on:
            run += 1 + (ride if run else 0)  # a ride of a few columns is a dash's own blur
            ride = 0
            continue
        ride += 1
        if ride > _MAX_OWN_BLUR:
            total += run if run >= shortest else 0
            run = 0
    total += run if run >= shortest else 0
    return total < min_gain


def _is_level(path: _Path, width: int) -> bool:
    """A dead-level line across most of the plot is a gridline or a reference line."""

    rows = path.rows[path.gained]
    return bool(len(path.rows) >= _LEVEL_SPAN * width and np.ptp(rows) <= _LEVEL_RANGE)


def _same_line(first: _Path, second: _Path) -> bool:
    """Whether two paths are one drawn line that the colour clustering split along its length.

    They then run at the same height, and where one is on its own ink the other rides.
    """

    start = max(first.start, second.start)
    end = min(first.start + len(first.rows), second.start + len(second.rows))
    if end - start < _SAME_LINE_OVERLAP * min(len(first.rows), len(second.rows)):
        return False
    one = slice(start - first.start, end - first.start)
    two = slice(start - second.start, end - second.start)
    apart = np.abs(first.rows[one] - second.rows[two]) > (first.thickness + second.thickness) / 2.0 + 1.0
    both = first.gained[one] & second.gained[two]
    return bool(
        apart.mean() <= 1.0 - _SAME_LINE_OVERLAP
        and (both & apart).sum() <= _SAME_LINE_APART * min(first.gained.sum(), second.gained.sum())
    )


def _join(first: _Path, second: _Path) -> _Path:
    """One path over both spans: each column from whichever path is on its own ink there."""

    start = min(first.start, second.start)
    end = max(first.start + len(first.rows), second.start + len(second.rows))
    rows = np.zeros(end - start)
    gained = np.zeros(end - start, dtype=bool)
    blank = np.ones(end - start, dtype=bool)
    for path in (second, first):  # the first, stronger path wins where both have ink
        span = slice(path.start - start, path.start - start + len(path.rows))
        keep = path.gained | ~gained[span]
        rows[span] = np.where(keep, path.rows, rows[span])
        blank[span] = np.where(keep, path.blank, blank[span])
        gained[span] |= path.gained
    blank &= ~gained
    return _Path(start=start, rows=rows, gained=gained, blank=blank, thickness=first.thickness)


def _is_ghost(gained_ink: np.ndarray, taken: np.ndarray) -> bool:
    """Ink a path would gain that mostly touches ink of series already traced is their edge."""

    near = cv2.dilate(taken.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return bool((gained_ink & near).sum() >= _GHOST_SHARE * gained_ink.sum())


def _shade(path: _Path, grey: np.ndarray) -> np.ndarray:
    """Per column, the grey level of the ink under the path; NaN where it is on background.

    Ink the path shares with another series counts: riding on a line, the path has that
    line's shade, which is what tells whose line it is on.
    """

    columns = path.start + np.arange(len(path.rows))
    rows = np.clip(np.rint(path.rows).astype(int), 0, grey.shape[0] - 1)
    return np.where(path.blank, np.nan, grey[rows, columns].astype(float))


def _untangle(first: _Path, second: _Path, grey: np.ndarray) -> tuple[_Path, _Path]:
    """Two paths of one colour class, with their tails exchanged wherever they swapped lines.

    Peeled from the same ink, two lines that meet can each continue as the other: the
    search has nothing to prefer. Their shades do. Where the paths meet, each one's shade
    before the meeting is compared with both shades after it, and the tails are exchanged
    when that makes both paths keep their shade.
    """

    for _ in range(_UNTANGLE_ROUNDS):
        start = max(first.start, second.start)
        end = min(first.start + len(first.rows), second.start + len(second.rows))
        if end - start < 2 * _SHADE_WINDOW:
            break
        one, two = (
            slice(start - first.start, end - first.start),
            slice(start - second.start, end - second.start),
        )
        apart = first.rows[one] - second.rows[two]
        touching = np.abs(apart) <= (first.thickness + second.thickness) / 2.0 + 1.0
        # steep lines can cross between two columns without ever being close in one
        touching[1:] |= np.sign(apart[1:]) != np.sign(apart[:-1])
        shades = _shade(first, grey)[one], _shade(second, grey)[two]
        swapped = False
        index = 0
        while index < len(touching) and not swapped:
            if not touching[index]:
                index += 1
                continue
            last = index
            while last + 1 < len(touching) and touching[last + 1]:
                last += 1
            before = slice(max(index - _SHADE_WINDOW, 0), index)
            after = slice(last + 1, last + 1 + _SHADE_WINDOW)
            parts = [
                shade[window][~np.isnan(shade[window])] for shade in shades for window in (before, after)
            ]
            if all(len(part) >= _SHADE_MIN_COLUMNS for part in parts):
                a_before, a_after, b_before, b_after = (float(np.median(part)) for part in parts)
                kept = abs(a_before - a_after) + abs(b_before - b_after)
                crossed = abs(a_before - b_after) + abs(b_before - a_after)
                if crossed + _SHADE_MARGIN < kept:
                    column = start + (index + last + 1) // 2
                    first, second = _swap_tails(first, second, column)
                    swapped = True
            index = last + 1
        if not swapped:
            break
    return first, second


def _swap_tails(first: _Path, second: _Path, column: int) -> tuple[_Path, _Path]:
    """The two paths with everything from ``column`` on exchanged."""

    cut_one, cut_two = column - first.start, column - second.start

    def joined(head: _Path, cut: int, tail: _Path, tail_cut: int) -> _Path:
        return _Path(
            start=head.start,
            rows=np.concatenate([head.rows[:cut], tail.rows[tail_cut:]]),
            gained=np.concatenate([head.gained[:cut], tail.gained[tail_cut:]]),
            blank=np.concatenate([head.blank[:cut], tail.blank[tail_cut:]]),
            thickness=head.thickness,
        )

    return joined(first, cut_one, second, cut_two), joined(second, cut_two, first, cut_one)


def trace_series(
    image: np.ndarray,
    region: PlotRegion,
    ocr: OcrOutput | None = None,
    hidden: Sequence[tuple[int, int, int, int]] = (),
    colours: Sequence[tuple[int, int, int]] = (),
) -> list[TracedSeries]:
    """Every series drawn inside ``region``'s plot box, most ink first; columns are image pixels.

    ``hidden`` are image boxes (left, top, right, bottom) that hold no series' ink, such as the
    line samples of a legend drawn inside the plot. ``colours`` are the series' colours where
    known, such as from a legend's samples.
    """

    height, width = image.shape[:2]
    box = region.box
    left_margin = _TICK_EDGE_MARGIN if region.edge_sources.get("left") == "tick" else 0
    right_margin = _TICK_EDGE_MARGIN if region.edge_sources.get("right") == "tick" else 0
    left = max(int(round(box.left)) - left_margin, 0)
    right = min(int(round(box.right)) + right_margin, width)
    top = max(int(round(box.top)), 0)
    bottom = min(int(round(box.bottom)), height)
    if right - left < 8 or bottom - top < 8:
        return []
    colour = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    crop = colour[top:bottom, left:right, :3]
    areas, area_background = find_areas(colour, (left, top, right, bottom), ocr)
    # a fill can cover most of the box, so its median colour is not the background
    background = area_background if areas else np.median(crop.reshape(-1, 3), axis=0)
    threshold = max(_INK_MIN, _INK_SHARE * float(background.mean()))
    pad_x, pad_y = min(_FRAME_PAD, left, width - right), min(_FRAME_PAD, top, height - bottom)
    around = colour[top - pad_y : bottom + pad_y, left - pad_x : right + pad_x, :3].astype(float)
    wide_difference = np.abs(around - background).max(axis=2)
    wide_ink = wide_difference > threshold
    ink = wide_ink[pad_y : wide_ink.shape[0] - pad_y, pad_x : wide_ink.shape[1] - pad_x]
    filled = np.zeros(ink.shape, dtype=bool)
    for area in areas:
        # a fill and its blurred rim are no line's ink, but lines may run over them
        filled |= area.pixels | (_rim(area.pixels) & _blend(crop, area.colour))
    if areas:
        # nor does a fill make its rows gridlines
        wide_ink = wide_ink.copy()
        wide_ink[pad_y : wide_ink.shape[0] - pad_y, pad_x : wide_ink.shape[1] - pad_x] &= ~filled
        wide_difference = np.where(np.pad(filled, ((pad_y, pad_y), (pad_x, pad_x))), 0.0, wide_difference)
    neutral = _neutral_mask(wide_ink, wide_difference > threshold / 2.0, (pad_x, pad_y), ocr, left, top)
    neutral |= filled
    data = ink & ~neutral
    samples = np.zeros(ink.shape, dtype=bool)
    for box_left, box_top, box_right, box_bottom in hidden:
        samples[
            max(box_top - top - _HIDDEN_PAD, 0) : max(box_bottom - top + _HIDDEN_PAD, 0),
            max(box_left - left - _HIDDEN_PAD, 0) : max(box_right - left + _HIDDEN_PAD, 0),
        ] = True
    min_gain = max(_MIN_GAIN_COLUMNS, _MIN_GAIN_SHARE * (right - left))
    traced: list[tuple[_Path, np.ndarray]] = []
    classes: list[int] = []  # the colour class each traced series came from
    taken = np.zeros(data.shape, dtype=bool)
    # legend samples still help find the line colours, but no path may run through them
    for colour_class, mask in enumerate(_colour_clusters(crop, data, background, int(min_gain), colours)):
        mask = mask & ~samples
        for path in _trace_colour(
            mask, ink & ~neutral & ~mask & ~samples, neutral | samples, taken, min_gain
        ):
            same = next((index for index, (other, _) in enumerate(traced) if _same_line(other, path)), None)
            if same is None:
                traced.append((path, mask))
                classes.append(colour_class)
            else:
                traced[same] = (_join(traced[same][0], path), traced[same][1] | mask)
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    for one in range(len(traced)):
        for two in range(one + 1, len(traced)):
            if classes[one] == classes[two]:
                first, second = _untangle(traced[one][0], traced[two][0], grey)
                traced[one], traced[two] = (first, traced[one][1]), (second, traced[two][1])
    series = []
    for path, mask in traced:
        columns = path.start + np.arange(len(path.rows))
        pixels = np.array(
            [
                crop[int(round(row)), column]
                for row, column, on in zip(path.rows, columns, path.gained, strict=True)
                if on and mask[int(round(row)), column]
            ],
            dtype=float,
        ).reshape(-1, 3)
        # the stroke's own colour is that of its stronger half, not of its blurred pixels;
        # the strongest few may be another line's, where the two cross
        strength = np.abs(pixels - background).max(axis=1)
        pixels = pixels[strength >= np.median(strength)] if len(pixels) else pixels
        kinds = np.where(path.gained, "piece", np.where(path.blank, "fill", "walk"))
        series.append(
            TracedSeries(
                trace=LineTrace(
                    y_by_column={
                        str(int(column) + left): float(row) + top
                        for column, row in zip(columns, path.rows, strict=True)
                    },
                    kind_by_column={
                        str(int(column) + left): str(kind)
                        for column, kind in zip(columns, kinds, strict=True)
                    },
                    x_start=int(columns[0]) + left,
                    x_end=int(columns[-1]) + left,
                    pieces=1,
                    confidence=float((~path.blank).mean()),
                ),
                colour=tuple(int(value) for value in np.median(pixels, axis=0)) if len(pixels) else (0, 0, 0),
                thickness=path.thickness,
                duty=float(path.gained.sum() / max(path.gained.sum() + path.blank.sum(), 1)),
            )
        )
    layers: list[TracedSeries | None] = []  # each area's series, by the area's index
    stacked = {index for index, area in enumerate(areas) if area.stands_on is not None}
    stacked |= {area.stands_on for area in areas if area.stands_on is not None}
    for number, area in enumerate(areas):
        layers.append(None)
        outline = [
            index
            for index, (path, _) in enumerate(traced)
            if _outlines(
                path, area, left, top, _OUTLINE_SHARE if path.thickness >= _OUTLINE_STROKE else _RIM_SHARE
            )
        ]
        if number not in stacked and any(traced[index][0].thickness >= _OUTLINE_STROKE for index in outline):
            continue  # the fill's own line names it
        # a thin path along the fill's top is its darker rim, and so is a stacked layer's edge
        series = [one for index, one in enumerate(series) if index not in outline]
        traced = [one for index, one in enumerate(traced) if index not in outline]
        layer = _area_series(area)
        if area.stands_on is not None:
            layer.base = layers[area.stands_on]
        layers[-1] = layer
        series.append(layer)
    areas_traced = {id(layer) for layer in layers if layer is not None}
    for one in series:
        one.rider = id(one) not in areas_traced and _rides_another(one, series)
    return sorted(
        series, key=lambda item: -sum(kind == "piece" for kind in item.trace.kind_by_column.values())
    )


def _rides_another(one: TracedSeries, series: list[TracedSeries]) -> bool:
    """Whether ``one`` is mostly another series' ink, owning little ink of its own and running
    along another series for the rest."""

    kinds = list(one.trace.kind_by_column.values())
    if np.mean([kind == "piece" for kind in kinds]) >= _RIDER_OWN:
        return False
    heights = one.trace.y_by_column
    for other in series:
        if other is one:
            continue
        shared = [column for column in heights if column in other.trace.y_by_column]
        if (
            len(shared) >= _RIDER_SHARED * len(heights)
            and np.median([abs(heights[column] - other.trace.y_by_column[column]) for column in shared])
            <= _RIDER_ROWS
        ):
            return True
    return False


def _rim(pixels: np.ndarray) -> np.ndarray:
    """The rows near each run of ``pixels``, above and below it."""

    grown = cv2.dilate(pixels.astype(np.uint8), np.ones((2 * _RIM_ROWS + 1, 1), np.uint8)).astype(bool)
    return grown & ~pixels


def _blend(crop: np.ndarray, fill: tuple[int, int, int]) -> np.ndarray:
    """Pixels whose colour mixes the fill's with that of a pixel a few rows above or below:
    the blurred edge between the fill and the background or a line over it."""

    pixels = crop.astype(float)
    start = np.asarray(fill, dtype=float)
    blended = np.zeros(crop.shape[:2], dtype=bool)
    for shift in (-_RIM_REACH, _RIM_REACH):
        other = np.roll(pixels, shift, axis=0)
        along = other - start
        length = (along**2).sum(axis=2)
        share = ((pixels - start) * along).sum(axis=2) / np.maximum(length, 1.0)
        off = np.linalg.norm(pixels - start - share[..., None] * along, axis=2)
        blended |= (length >= _RIM_CONTRAST**2) & (share > 0.0) & (share < _RIM_MIX) & (off <= _RIM_OFF)
    return blended


def _outlines(path: _Path, area: FilledArea, left: int, top: int, share: float) -> bool:
    """Whether ``path`` (box coordinates) runs along ``area``'s top edge (image coordinates)."""

    near = 0
    for column, edge in area.tops.items():
        index = column - left - path.start
        if 0 <= index < len(path.rows) and abs(path.rows[index] + top - edge) <= (
            path.thickness + _OUTLINE_ROWS
        ):
            near += 1
    return near >= share * area.cover


def _area_series(area: FilledArea) -> TracedSeries:
    """A fill's top edge as a series; columns it skips (text over the fill) are interpolated."""

    known = sorted(area.tops)
    columns = np.arange(known[0], known[-1] + 1)
    rows = np.interp(columns, known, [area.tops[column] for column in known])
    return TracedSeries(
        trace=LineTrace(
            y_by_column={str(int(column)): float(row) for column, row in zip(columns, rows, strict=True)},
            kind_by_column={
                str(int(column)): "piece" if int(column) in area.tops else "fill" for column in columns
            },
            x_start=int(columns[0]),
            x_end=int(columns[-1]),
            pieces=1,
            confidence=len(known) / len(columns),
        ),
        colour=area.colour,
        thickness=_AREA_THICKNESS,
        duty=1.0,
    )
