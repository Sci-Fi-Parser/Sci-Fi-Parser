"""Read a pie or doughnut chart: its labels with their printed shares, checked on the drawing.

The pies of SEC fund reports (sector, strategy and holding allocations) print the share
of every slice, beside the slice or in a legend. The printed numbers are exact where a
measured angle is not, so they are the data; the drawing is the check on them.

1. Entries from text. A share is a number with a percent sign. Its label is the text in
   the same token ("Loans 33.74%"), the lines stacked above it ("Hardware" over
   "19.8%", a label wrapped over two lines), or the token beside it on its row, as in a
   legend set in columns ("47.1%  Long/Short Equity", "Electric Utilities  35.20%").
2. Slices from the drawing. The largest round blob of non-background colour is the pie.
   Colours are sampled around it on rings inside its radius (which also crosses a
   doughnut's band); when the hole is wider than half the pie, the rings leave the hole
   and follow the band between it and the rim. A run of one colour is a slice, a thin run
   of background or outline between two runs separates slices of the same colour. Run
   lengths are the shares.
3. The check. The printed shares should add up to 100, and each should have a drawn slice
   of its size; a sliver under 1.5 % of the circle may go unmeasured. Shares that do not
   add up to 100 must also be as many as the drawn slices. A tilted (three-dimensional)
   pie is not round, so its angles are not measured and only the sum is checked.

A second layout prints the shares on the slices and the labels in a legend keyed by
colour swatches. It is read when the text alone pairs nothing: each share goes to the
slice it is printed on, each label to the slice of its swatch's colour, and a slice too
thin to carry its share gets the measured one, marked as not printed.

A pie with no text at all has only its measured shares (``drawn_shares``); its labels are
in the document around the image. Given that text as hints, the pairs of label and share
stated in it are taken when they fit the drawn slices.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..models import OcrOutput, OcrToken, PieChart, PieSlice
from .chart_series import _sample

_SHARE = re.compile(r"(\()?(-?\d+(?:[.,]\d+)?)\s*(\))?\s*%")
_MIN_LETTERS = 2
_MARKUP = re.compile(r"<!--.*?-->|<[^>]+>")  # what a document converter leaves in its text
# Text lines of one label: this many text heights apart at most, overlapping sideways.
_LINE_GAP = 0.9
_LINE_OVERLAP = 0.3
# A legend row: label and share on one row, within this many text heights of level.
_ROW_LEVEL = 0.5
_ROW_MODE_SHARE = 0.7  # of the bare shares have a label on their row, for a legend in columns
_WORD_GAP = 1.5  # text heights between the words of one label on a row
_TITLE_WIDTH = 0.45  # of the image width: the top line, when this wide, is the title
_SURE_VISIBLE = 1.5  # percent of the circle: a slice at least this wide is always measured
# The pie.
_INK_MIN = 25.0
_ROUND_MIN = 0.85  # blob area over the area of its enclosing circle
_PIE_MIN_SHARE = 0.01  # of the image area
_TEXT_MAX_SHARE = 0.25  # of the image area: no text box is this large
_SEPARATOR_MAX = 16  # angle samples (8 degrees): a narrower run of background parts two slices
_RINGS = (0.55, 0.7, 0.85)
_BAND_STEP = 2.0  # px between the samples of a band scan
_WIDE_HOLE = 0.55  # of the radius: a wider hole swallows the inner sampling rings
_HOLE_INKED = 0.5  # of a probe ring inked, for the ring of the hole's edge
_ANGLES = 720
_COLOUR_STEP = 30.0  # BGR distance that starts a new slice
_MIN_RUN = 4  # samples; shorter runs are separators and blur
# A printed share has a drawn slice within this many points, or this share of itself.
_MATCH_POINTS = 1.5
_MATCH_SHARE = 0.08
_TOTAL_TOLERANCE = 1.5
# A colour key: a swatch within this many text heights left of its label, matched to the
# slice whose colour is within this BGR distance.
_SWATCH_REACH = 3.0
_SWATCH_MATCH = 40.0
_SWATCH_CLEAR = 0.5  # the nearest colour is at most this share of the distance to the next
_MIN_AGREEMENT = 0.8


def _letters(text: str) -> int:
    return sum(character.isalpha() for character in text)


def _share_value(match: re.Match, text: str) -> float:
    """The share as a number; "(1.00)%" is negative, a dash after a label is not a minus."""

    value = float(match.group(2).replace(",", "."))
    if match.group(1) and match.group(3):
        return -abs(value)
    return abs(value) if _letters(text[: match.start()]) >= _MIN_LETTERS else value


def _clean(text: str) -> str:
    return " ".join(text.replace("–", "-").replace("—", "-").split()).strip(" -:,.•")


def _stacked(upper: OcrToken, lower: OcrToken) -> bool:
    overlap = min(upper.box.right, lower.box.right) - max(upper.box.left, lower.box.left)
    gap = lower.box.top - upper.box.bottom
    height = max(upper.box.height, lower.box.height)
    return (
        overlap >= _LINE_OVERLAP * min(upper.box.width, lower.box.width)
        and -0.3 * height <= gap <= _LINE_GAP * height
    )


def _row_label(token: OcrToken, labels: list[OcrToken]) -> tuple[int, list[OcrToken]]:
    """The label beside a share on its row: which side (-1 left, +1 right) and its words in order."""

    level = [
        other
        for other in labels
        if abs(other.box.center_y - token.box.center_y) <= _ROW_LEVEL * max(token.box.height, 1.0)
    ]
    sides = {
        1: sorted((o for o in level if o.box.left >= token.box.right), key=lambda o: o.box.left),
        -1: sorted((o for o in level if o.box.right <= token.box.left), key=lambda o: -o.box.right),
    }
    gaps = {
        side: (found[0].box.left - token.box.right) if side > 0 else (token.box.left - found[0].box.right)
        for side, found in sides.items()
        if found
    }
    if not gaps:
        return 0, []
    side = min(gaps, key=lambda key: gaps[key])
    words = [sides[side][0]]
    for other in sides[side][1:]:
        last = words[-1]
        gap = other.box.left - last.box.right if side > 0 else last.box.left - other.box.right
        if gap > _WORD_GAP * token.box.height:
            break
        words.append(other)
    return side, words if side > 0 else words[::-1]


def read_entries(ocr: OcrOutput, image_width: int) -> list[tuple[str, float]]:
    """(label, share in percent) for every share printed with a label, top to bottom."""

    tokens = sorted(ocr.tokens, key=lambda token: (token.box.center_y, token.box.left))
    shares = {token.token_id: _SHARE.search(token.original_text) for token in tokens}
    labels = [
        token
        for token in tokens
        if shares[token.token_id] is None and _letters(token.original_text) >= _MIN_LETTERS
    ]

    def own_text(token: OcrToken) -> str:
        match = shares[token.token_id]
        assert match is not None  # only called for tokens that carry a share
        return _clean(token.original_text[: match.start()] + " " + token.original_text[match.end() :])

    bare = [
        token
        for token in tokens
        if shares[token.token_id] is not None and _letters(own_text(token)) < _MIN_LETTERS
    ]
    # A legend set in columns puts every share beside its label, all on the same side.
    beside = [_row_label(token, labels) for token in bare]
    sides = [side for side, _ in beside if side]
    in_rows = bool(bare) and len(sides) >= _ROW_MODE_SHARE * len(bare) and len(set(sides)) == 1
    used: set[str] = set()
    entries: list[tuple[float, str, float]] = []
    for token in tokens:
        match = shares[token.token_id]
        if match is None:
            continue
        own = own_text(token)
        lines = [own] if _letters(own) >= _MIN_LETTERS else []
        if not lines and in_rows:
            words = _row_label(token, [label for label in labels if label.token_id not in used])[1]
            used.update(word.token_id for word in words)
            lines = [_clean(word.original_text) for word in words]
        else:
            # label lines stacked above the share, nearest first; the image's top line, if it
            # runs across much of the image, is the chart's title
            current = token
            while True:
                upper = [
                    other
                    for other in labels
                    if other.token_id not in used
                    and _stacked(other, current)
                    and not (other is tokens[0] and other.box.width > _TITLE_WIDTH * image_width)
                ]
                if not upper:
                    break
                current = max(upper, key=lambda other: other.box.bottom)
                used.add(current.token_id)
                lines.insert(0, _clean(current.original_text))
        if lines:
            entries.append((token.box.center_y, " ".join(lines), _share_value(match, token.original_text)))
    return [(label, value) for _, label, value in sorted(entries, key=lambda entry: entry[0])]


@dataclass
class _Drawing:
    """A round pie as drawn: where it is, and each slice's share, colour and angle samples."""

    centre: tuple[float, float]
    radius: float
    shares: list[float]  # percent, in drawing order
    colours: list[np.ndarray]
    owner: np.ndarray  # per angle sample, the index of the slice it lies in, or -1

    def slice_at(self, x: float, y: float) -> int | None:
        """The slice a point lies in, or ``None`` outside the pie."""

        if np.hypot(x - self.centre[0], y - self.centre[1]) > self.radius:
            return None
        angle = np.arctan2(y - self.centre[1], x - self.centre[0]) % (2.0 * np.pi)
        index = int(self.owner[int(angle / (2.0 * np.pi) * _ANGLES) % _ANGLES])
        return index if index >= 0 else None


def measure_slices(image: np.ndarray, ocr: OcrOutput) -> list[float] | None:
    """Shares of the drawn slices in percent, in drawing order, or ``None`` without a round pie."""

    drawing = _measure(image, ocr)
    return drawing.shares if drawing else None


def _hole_radius(ink: np.ndarray, centre_x: float, centre_y: float, radius: float) -> float:
    """The radius of the blank disk a doughnut leaves at the pie's centre (0 for a full pie).

    Probe rings of ink are stepped from the centre out; the first one that is mostly inked
    is the hole's edge (a ring that touches it counts as inked already). Text set in the
    hole covers little of a ring, slices drawn apart leave narrow background wedges, and a
    pie with a slice left white still shows ink on better than half of every ring.
    """

    angles = np.arange(0, 360, 2) * 2.0 * np.pi / 360.0
    height, width = ink.shape
    for ring in range(1, int(radius * 0.95)):
        xs = np.clip(np.rint(centre_x + ring * np.cos(angles)).astype(int), 0, width - 1)
        ys = np.clip(np.rint(centre_y + ring * np.sin(angles)).astype(int), 0, height - 1)
        if ink[ys, xs].mean() >= _HOLE_INKED:
            return float(ring)
    return 0.0


def _text_mask(image: np.ndarray, ocr: OcrOutput) -> np.ndarray:
    """The pixels covered by OCR boxes: text is not the pie and not its slice colours."""

    text = np.zeros(image.shape[:2], dtype=bool)
    for token in ocr.tokens:
        text[
            max(int(token.box.top), 0) : int(np.ceil(token.box.bottom)),
            max(int(token.box.left), 0) : int(np.ceil(token.box.right)),
        ] = True
    return text


def _band_around(
    colour: np.ndarray,
    ocr: OcrOutput,
    centre_x: float,
    centre_y: float,
    radius: float,
    hole: float,
) -> np.ndarray | None:
    """Per-angle slice colour of a doughnut whose hole is wider than half the pie.

    The band between the hole and the rim is scanned along every angle's ray, off the text
    printed on the ring, and the median of the samples is the slice colour there. An angle
    whose whole band is covered by text takes the colour of the nearest uncovered one.
    """

    text = _text_mask(colour, ocr)
    height, width = colour.shape[:2]
    angles = np.arange(_ANGLES) * 2.0 * np.pi / _ANGLES
    steps = np.arange(hole * radius + 2.0, radius - 2.0, _BAND_STEP)
    if not steps.size:  # the band is thinner than the step: sample its middle
        steps = np.array([(hole * radius + radius) / 2.0])
    radius_fractions = steps[None, :]
    xs = np.clip(np.rint(centre_x + radius_fractions * np.cos(angles)[:, None]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(centre_y + radius_fractions * np.sin(angles)[:, None]).astype(int), 0, height - 1)
    samples = colour[ys, xs]  # _ANGLES x steps x 3
    free = ~text[ys, xs]
    if not free.any():
        return None
    masked = np.where(free[:, :, None], samples, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        around = np.nanmedian(masked, axis=1)
    covered = ~free.any(axis=1)
    if covered.any() and not covered.all():
        covered_angles = np.flatnonzero(covered)
        free_angles = np.flatnonzero(~covered)
        steps_to = np.searchsorted(free_angles, covered_angles)
        left = free_angles[(steps_to - 1) % len(free_angles)]
        right = free_angles[steps_to % len(free_angles)]
        nearer = np.where(
            (covered_angles - left) % _ANGLES <= (right - covered_angles) % _ANGLES, left, right
        )
        around[covered] = around[nearer]
    return None if covered.all() else around


def _measure(image: np.ndarray, ocr: OcrOutput) -> _Drawing | None:

    colour = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    colour = colour[:, :, :3].astype(float)
    height, width = colour.shape[:2]
    rim = np.concatenate(
        [colour[:2].reshape(-1, 3), colour[-2:].reshape(-1, 3), colour[:, :2].reshape(-1, 3)]
    )
    background = np.median(rim, axis=0)
    ink = (np.abs(colour - background).max(axis=2) > _INK_MIN).astype(np.uint8)
    for token in ocr.tokens:
        # a box with no text in it, or over much of the image, is a misread of the pie itself
        if not token.original_text.strip() or token.box.width * token.box.height > _TEXT_MAX_SHARE * ink.size:
            continue
        ink[
            max(int(token.box.top), 0) : int(np.ceil(token.box.bottom)),
            max(int(token.box.left), 0) : int(np.ceil(token.box.right)),
        ] = 0
    # leader lines and outlines are thin; the pie is not
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    pie = max(contours, key=cv2.contourArea)
    (centre_x, centre_y), radius = cv2.minEnclosingCircle(pie)
    area = cv2.contourArea(cv2.convexHull(pie))
    if area < _ROUND_MIN * np.pi * radius**2:
        # slices drawn apart, with background between them, are blobs of their own: the
        # pie is then all the large ones together
        large = [one for one in contours if cv2.contourArea(one) >= _PIE_MIN_SHARE * height * width]
        pie = np.concatenate(large) if large else pie
        (centre_x, centre_y), radius = cv2.minEnclosingCircle(pie)
        area = cv2.contourArea(cv2.convexHull(pie))
    if area < _PIE_MIN_SHARE * height * width or area < _ROUND_MIN * np.pi * radius**2:
        return None
    angles = np.arange(_ANGLES) * 2.0 * np.pi / _ANGLES
    # a hole wider than half the pie swallows the inner sampling rings; its band is then
    # scanned instead, ray by ray, or the middle of it when it is too thin to scan
    hole = _hole_radius(ink, centre_x, centre_y, radius) / radius
    around = _band_around(colour, ocr, centre_x, centre_y, radius, hole) if hole > _WIDE_HOLE else None
    if around is None:
        rings = []
        for ring in _RINGS:
            xs = np.clip(np.rint(centre_x + ring * radius * np.cos(angles)).astype(int), 0, width - 1)
            ys = np.clip(np.rint(centre_y + ring * radius * np.sin(angles)).astype(int), 0, height - 1)
            rings.append(colour[ys, xs])
        around = np.median(np.stack(rings), axis=0)  # text on a slice hits one ring, not all
    runs: list[list[int]] = [[0]]
    for index in range(1, _ANGLES):
        reference = np.median(around[runs[-1]], axis=0)
        if np.linalg.norm(around[index] - reference) > _COLOUR_STEP:
            runs.append([index])
        else:
            runs[-1].append(index)
    if (
        len(runs) > 1
        and np.linalg.norm(np.median(around[runs[0]], axis=0) - np.median(around[runs[-1]], axis=0))
        <= _COLOUR_STEP
    ):
        runs[0] = runs.pop() + runs[0]
    # a narrow run in the background's colour is the gap between slices drawn apart; a wide
    # one is a slice left white
    slices = [
        run
        for run in runs
        if len(run) >= _MIN_RUN
        and (
            len(run) > _SEPARATOR_MAX
            or np.linalg.norm(np.median(around[run], axis=0) - background) > _INK_MIN
        )
    ]
    total = sum(len(run) for run in slices)
    if len(slices) < 1 or total < 0.9 * _ANGLES:
        return None
    owner = np.full(_ANGLES, -1)
    for index, run in enumerate(slices):
        owner[run] = index
    return _Drawing(
        centre=(float(centre_x), float(centre_y)),
        radius=float(radius),
        shares=[100.0 * len(run) / total for run in slices],
        colours=[np.median(around[run], axis=0) for run in slices],
        owner=owner,
    )


def _keyed_entries(
    image: np.ndarray, ocr: OcrOutput, drawing: _Drawing
) -> list[tuple[str, float | None, int]]:
    """(label, printed share or ``None``, slice index) of a pie labelled through a colour key.

    The shares are printed on the slices and the labels stand in a legend, each beside a
    swatch of its slice's colour. A share belongs to the slice it is printed on; a label to
    the slice whose colour is nearest its swatch. Nothing is returned unless the key is
    complete and clear: a legend of near-identical greys is not read.
    """

    text = _text_mask(image, ocr)
    printed: dict[int, float] = {}
    swatches = []
    for token in ocr.tokens:
        match = _SHARE.search(token.original_text)
        inside = drawing.slice_at(token.box.center_x, token.box.center_y)
        if match is not None and inside is not None:
            printed[inside] = _share_value(match, token.original_text)
        elif match is None and inside is None and _letters(token.original_text) >= _MIN_LETTERS:
            sample = _sample(image, token, -1, _SWATCH_REACH, _SWATCH_REACH, text)
            if sample is not None:
                swatches.append((_clean(token.original_text), sample[0]))
    if len(printed) < 2 or len(swatches) != len(drawing.colours):
        return []
    # each label takes the slice of the nearest colour; the key is only trusted when every
    # slice is taken once and no label's second choice is nearly as near
    entries = []
    for label, colour in swatches:
        distances = sorted(
            (float(np.linalg.norm(colour - other)), index) for index, other in enumerate(drawing.colours)
        )
        nearest, index = distances[0]
        if nearest > _SWATCH_MATCH or (len(distances) > 1 and nearest > _SWATCH_CLEAR * distances[1][0]):
            return []
        entries.append((label, printed.get(index), index))
    return entries if len({index for _, _, index in entries}) == len(entries) else []


def hint_entries(hints: Sequence[str]) -> list[tuple[str, float]]:
    """(label, share in percent) pairs stated in text from around the chart.

    A pair is a line, or a table row, with one percentage and a label; a row that is the
    sum of the others ("Total net assets 100.0%") is left out.
    """

    entries = []
    for text in hints:
        for line in text.splitlines():
            line = _MARKUP.sub(" ", line).replace("|", " ")
            shares = list(_SHARE.finditer(line))
            if len(shares) != 1:
                continue
            label = _clean(line[: shares[0].start()] + " " + line[shares[0].end() :])
            if _letters(label) >= _MIN_LETTERS:
                entries.append((label, _share_value(shares[0], line)))
    total = sum(value for _, value in entries)
    return [
        (label, value)
        for label, value in entries
        if len(entries) < 3 or abs(total - 2.0 * value) > _TOTAL_TOLERANCE
    ]


def _assess(
    slices: list[PieSlice], drawn: list[float] | None, by_count: bool = False
) -> tuple[float | None, bool]:
    """How well the shares agree with the drawn slices, and whether that verifies the pie.

    Each share is matched to a drawn slice of its size, which is noted on it. Shares that
    are not of the whole (the ten largest holdings as percentages of net assets) do not add
    up to 100; they are then compared with the drawing in proportion.

    Shares read off the chart that add up to 100 are all there, so they need only agree
    with the slices that were measured: text on a slice, or a slice left white, can make
    the drawing show one too many or too few. Shares that do not add up to 100, and shares
    taken from elsewhere (``by_count``), must also be as many as the slices.
    """

    total = sum(one.value for one in slices)
    positive = [one for one in slices if one.value > 0]
    whole = abs(total - 100.0) <= _TOTAL_TOLERANCE
    agreement, counted = None, False
    if drawn is not None and positive:
        scale = 1.0 if whole else 100.0 / sum(one.value for one in positive)
        free = list(drawn)
        for one in sorted(positive, key=lambda item: -item.value):
            share = one.value * scale
            near = min(free, key=lambda item: abs(item - share), default=None)
            if near is not None and abs(near - share) <= max(_MATCH_POINTS, _MATCH_SHARE * share):
                free.remove(near)
                one.measured = near
        # a sliver may or may not be measured; every slice wide enough to see must be
        sure = [one for one in positive if one.value * scale >= _SURE_VISIBLE]
        agreement = sum(one.measured is not None for one in sure) / len(sure) if sure else None
        counted = len(sure) <= len(drawn) <= len(positive)
    agrees = agreement is not None and agreement >= _MIN_AGREEMENT
    all_there = whole and not by_count
    fits = (drawn is None or agreement is None or agrees) if all_there else (agrees and counted)
    return agreement, bool(len(slices) >= 2 and all(one.printed for one in slices) and fits)


def read_pie(image: np.ndarray, ocr: OcrOutput, hints: Sequence[str] = ()) -> PieChart:
    """The chart's entries, and how well their shares agree with the drawn slices.

    ``hints`` is any text found around the chart in its document. A pie that carries no
    labels of its own takes them from there, when the shares stated there are the ones
    drawn: a table of the same breakdown next to the chart is the usual case. Text about
    something else does not fit the slices and is ignored.
    """

    drawing = _measure(image, ocr)
    drawn = drawing.shares if drawing else None
    slices = [PieSlice(label=label, value=value) for label, value in read_entries(ocr, image.shape[1])]
    if len(slices) < 2 and drawing is not None:
        # a share the chart does not print is given as measured, and marked so
        slices = [
            PieSlice(
                label=label,
                value=value if value is not None else round(drawing.shares[index], 1),
                printed=value is not None,
            )
            for label, value, index in _keyed_entries(image, ocr, drawing)
        ]
    agreement, verified = _assess(slices, drawn)
    from_hints = False
    if len(slices) < 2 and drawn is not None:
        stated = [PieSlice(label=label, value=value) for label, value in hint_entries(hints)]
        fit, fits = _assess(stated, drawn, by_count=True)
        if fits:
            slices, agreement, verified, from_hints = stated, fit, True, True
    return PieChart(
        slices=slices,
        total=sum(one.value for one in slices),
        drawn_slices=len(drawn) if drawn is not None else None,
        drawn_shares=[round(share, 1) for share in drawn] if drawn is not None else [],
        agreement=agreement,
        verified=verified,
        from_hints=from_hints,
    )
