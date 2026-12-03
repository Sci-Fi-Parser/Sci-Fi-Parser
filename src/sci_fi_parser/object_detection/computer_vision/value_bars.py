"""Read upright bars against a value axis: one value per bar, from the column ink profile.

Bar charts that print no values are read off the y axis: each bar's top through the
calibrated scale. Bars are found from columns, not contours, so they hold up when they
are one or two pixels wide (quarterly bars over 25 years in a 300-pixel image), touch one
another, carry a texture, an outline or a value label inside them.

1. Ink. Pixels that differ from the plot background (taken under the top tick, where
   bars rarely reach). OCR text is masked out; a column walking up through a text box
   carries on only when ink resumes above it (a label inside a bar).
2. Baseline. The best-covered row within two pixels of value 0 when the axis shows 0
   (the zero line, not a row inside bars hanging below it), otherwise the lowest row the
   bars fill; an axis rule of up to four rows at the baseline is stepped over.
3. Columns. Each column's ink is followed up from the baseline to its top, with the top
   row's partial ink as a subpixel fraction. With 0 on the axis, a column with no bar up
   is followed down instead: a negative bar's value is at its lower end.
4. Bars. Runs of columns with height are bars; runs are cut where the colour changes hue,
   and a run much wider than the rest where the height steps (touching bars). Thin lines up
   to the top tick are gridlines.
5. Labels. A flat label token spanning several label slots is split into its words. With
   as many bars as x labels they pair in order. Otherwise each label takes the nearest bar
   within 0.6 of the label spacing, and a label with no bar is a bar of value 0; slivers of
   textured bars are merged per label first. Dense charts (several bars per label, evenly
   spaced and standing apart, or touching with a top step at nearly every bar) keep every
   bar and give it a position interpolated between numeric labels, two-digit years included.

Grouped series (bar colours cycling A B A B, or more bars than labels in two colour classes)
are not separated here: the reader returns nothing for them, so a fallback can take the
chart. A series drawn over another in the same columns is not caught.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import cv2
import numpy as np

from ..models import OcrOutput, OcrToken, RoleInferenceResult, ValueBar, ValueBars, YCalibrationResult

# A pixel is ink when one channel differs from the background by more than this.
_INK = 30
# Vertical closing (pixels) that joins textured or dotted bar fill within a column.
_CLOSE = 3
# A column is part of a bar when its ink stands at least this high over the baseline.
_MIN_HEIGHT = 2.0
# Inside a run of touching bars, a step of more than this many pixels starts a new bar.
_STEP = 2.5
# An axis rule under the bars covers this share of the bars' extent, at most this thick.
_RULE_COVER = 0.95
_RULE_ROWS = 4
# Text boxes over this share of the image are OCR junk, not text.
_JUNK_AREA = 0.25
# Ink above a label inside a bar is the bar going on when within this (any channel) of its colour.
_BAR_COLOUR = 40
# Share of x labels that must read as dates for dense bars to get positions in time.
_DATE_SHARE = 0.7
# An x label token spanning this many label spacings is several labels run together.
_RUN_TOGETHER = 1.8
# Dense bars: centre spacing varies by less than this share, and most come from own runs.
_DENSE_STEP_CV = 0.5
# Dense means many bars: grouped performance bars (a dozen over a few labels) are not.
_DENSE_MIN = 20
# ...and at least this many bars per x label (a label every other year: just under 2).
_DENSE_PER_LABEL = 1.8
# A dense reading with this share of its bars hanging one depth under the baseline is declined.
_DENSE_FLAT = 0.25
_DENSE_RUNS = 0.4
# ...or they touch: cover this share of their span, with this many top steps per label.
_DENSE_COVER = 0.85
_DENSE_STEPS = 3
_DENSE_SPIKES = 0.2
# Grouped series: bars in two colour classes (CIELAB distance over _CLASS_DELTA), each
# with at least this share of them.
_CLASS_SHARE = 0.15
_CLASS_DELTA = 30.0
# A legend swatch is at least this share ink (anti-aliased boxes; letters stay under it).
_SWATCH_FILL = 0.75
_SWATCH_SIDES = 0.7
_CYCLE_MATCH = 0.8
# A grouped series whose bars all stand under this many pixels is not a series.
_FLAT = 5.0
# A piece reaching the top tick with less drawn ink than this share is gridlines, not a bar.
_HOLLOW = 0.35
# This many such gridline gaps mean a dense grid that may hide pale bars: the chart is declined.
_HOLLOW_GAPS = 2
# A pale piece this many bar widths wide reaching the top tick is a shading band.
_SHADING_WIDTH = 3.0
# A number column splits into stacked charts' axes at a gap this many times its spacing.
_PANEL_GAP = 4.0
# A bar under a label box is its own colour on at least this share of the rows crossed.
_UNDER_LABEL = 0.8
# Cutting a run needs clear colours: grey below _GREY saturation, a hue from _VIVID;
# anything darker than _DARK (HSV value) is grey, its hue being noise.
_GREY = 35
_VIVID = 80
_DARK = 60
_HUE_DEGREES = 25.0


def _label_row(
    image: np.ndarray,
    background: np.ndarray,
    ocr: OcrOutput,
    role_of: dict[str, str],
    x_labels: list[OcrToken],
    floor: float | None,
    foot: float | None,
) -> list[OcrToken]:
    """The x labels, corrected where role inference tagged them loosely.

    The tagged labels stand, except: a number wholly over the floor bars stand on is a bar's
    printed value; untagged words on the first label row under the plot's foot (its lowest
    tick) are labels too (a category left untagged); and tagged text further down that does
    not continue the labels line by line (a table or legend row, figures under the chart) is
    not a label. With no label row under the foot the tagged labels stand as they are.
    """

    if floor is None or foot is None:
        return x_labels
    labels = [t for t in x_labels if t.parsed_number is None or t.box.bottom > floor]
    tagged = {t.token_id for t in labels}
    height, width = image.shape[:2]
    line = float(np.median([t.box.height for t in ocr.tokens])) if ocr.tokens else 0.0

    def boxed(token: OcrToken) -> bool:  # text set in a filled box (a callout), not on the page
        box = token.box
        top, bottom = max(0, int(box.top) - 3), min(height, int(np.ceil(box.bottom)) + 3)
        left, right = max(0, int(box.left) - 3), min(width, int(np.ceil(box.right)) + 3)
        sides = (
            image[top, left:right],
            image[bottom - 1, left:right],
            image[top:bottom, left],
            image[top:bottom, right - 1],
        )
        # a box surrounds the text: three sides or more mostly off the background
        return (
            sum((np.abs(side - background).max(-1) <= _INK).mean() < 0.5 for side in sides if side.size) >= 3
        )

    def under(token: OcrToken) -> bool:  # stands under the foot, starting at most half a line over it
        return token.box.center_y > foot and token.box.top >= foot - 0.5 * line

    tagged_under = [t for t in labels if under(t)]
    words = [
        t
        for t in ocr.tokens
        if t.token_id not in tagged
        and role_of.get(t.token_id) in (None, "other")
        and t.parsed_number is None
        and any(c.isalpha() for c in t.normalized_text)
        and len(t.normalized_text.replace(" ", "")) >= 3  # a label, not a stray mark ("X", "of")
        and under(t)
        and not boxed(t)
    ]
    pool = tagged_under + words
    if not pool:
        return labels
    first = min(t.box.top for t in pool)
    tagged_row = [t for t in tagged_under if t.box.top < first + 0.5 * line]
    # untagged words join the row at its label spacing (a category the tagging missed), not
    # stacked on a label (an axis title under it)
    centres = sorted(t.box.center_x for t in tagged_row)
    pitch = float(np.median(np.diff(centres))) if len(centres) > 1 else None
    joined = [
        t
        for t in words
        if t.box.top < first + 0.5 * line
        and (
            pitch is None  # no spacing to hold it to (one label, or none)
            or abs(min(abs(t.box.center_x - c) for c in centres) - pitch) <= 0.3 * pitch
        )
    ]
    row = tagged_row + joined
    if not row:
        return labels

    def figure(token: OcrToken) -> bool:  # a number, or a garbled percentage ("3.5%4")
        text_ = token.normalized_text
        garbled = "%" in text_ and sum(c.isdigit() for c in text_) > sum(c.isalpha() for c in text_)
        return token.parsed_number is not None or garbled

    numeric = sum(figure(t) for t in row) > len(row) / 2
    others = [t for t in ocr.tokens if t not in row]

    def own_mark(token: OcrToken) -> bool:
        # a legend entry's swatch or line sample right before it (not another label's text)
        box = token.box
        top, bottom = int(box.top), int(np.ceil(box.bottom))
        left, right = max(0, int(box.left - 1.2 * box.height)), max(0, int(box.left) - 2)
        patch = np.abs(image[top:bottom, left:right] - background).max(-1) > _INK
        for other in others:
            if other is not token:
                o = other.box
                patch[
                    max(0, int(o.top) - top) : max(0, int(np.ceil(o.bottom)) - top),
                    max(0, int(o.left) - left) : max(0, int(np.ceil(o.right)) - left),
                ] = False
        return bool(patch.size and patch.mean() >= 0.1)

    # tagged lines under the row continue it while each starts within 0.8 lines of the band
    # above, under a label; a legend line, or a line of the other kind (figures under words),
    # does not
    kept = list(row)
    band = max(t.box.bottom for t in row)
    for token in sorted(tagged_under, key=lambda t: t.box.top):
        if token in kept:
            continue
        if token.box.top > band + 0.8 * token.box.height:
            break
        overlaps = any(min(token.box.right, k.box.right) > max(token.box.left, k.box.left) for k in kept)
        if overlaps and figure(token) == numeric and not own_mark(token):
            kept.append(token)
            band = max(band, token.box.bottom)
    # tagged labels over the foot (between bars hanging below zero) stand
    return [t for t in labels if t.box.center_y <= foot] + kept


def _split_run_together(tokens: Sequence[OcrToken], line: float, pitch: float) -> list[OcrToken]:
    """Labels OCR read as one flat token across several label slots, split back into words.

    A token is split when it is one text line high (``line``, from the upright y tick labels)
    and spans at least ``_RUN_TOGETHER`` label spacings (``pitch``), about one word per
    spacing; each word gets the share of the box its characters take. Slanted labels are tall
    boxes and stay whole.
    """

    out: list[OcrToken] = []
    for token in tokens:
        words = token.normalized_text.split()
        if len(words) < 2:
            # glued with no space ("B3Caa1Caa2Caa3"): split before each capital letter
            words = re.findall(r"[A-Z][^A-Z]*", token.normalized_text)
            if "".join(words) != token.normalized_text:
                words = [token.normalized_text]
        box = token.box
        slots = box.width / pitch if pitch > 0 else 0.0
        if len(words) < 2 or box.height > 1.5 * line or slots < _RUN_TOGETHER or abs(len(words) - slots) > 1:
            out.append(token)
            continue
        total = len(token.normalized_text)
        start = 0
        for index, word in enumerate(words):
            begin = token.normalized_text.index(word, start)
            start = begin + len(word)
            left = box.left + box.width * begin / total
            right = box.left + box.width * start / total
            out.append(
                token.model_copy(
                    update={
                        "token_id": f"{token.token_id}-w{index}",
                        "original_text": word,
                        "normalized_text": word,
                        "box": box.model_copy(update={"left": left, "right": right}),
                    }
                )
            )
    return out


def _slanted(box, line: float) -> bool:
    """A tilted label's box: taller than 1.5 text lines and wider than one."""

    return line > 0 and box.height > 1.5 * line and box.width > line


def _overlap_share(box, tokens: Sequence[OcrToken]) -> float:
    """The largest share of the smaller box that ``box`` overlaps with any of ``tokens``."""

    best = 0.0
    for token in tokens:
        other = token.box
        w = min(box.right, other.right) - max(box.left, other.left)
        h = min(box.bottom, other.bottom) - max(box.top, other.top)
        if w > 0 and h > 0:
            best = max(best, w * h / min(box.width * box.height, other.width * other.height))
    return best


def _group_stacked(tokens: Sequence[OcrToken], line: float = 0.0) -> list[list]:
    """[left, right, tokens] per label column: tokens stacked in one column are one label."""

    groups: list[list] = []
    for token in sorted(tokens, key=lambda token: token.box.center_x):
        box = token.box
        for group in groups:
            overlap = min(group[1], box.right) - max(group[0], box.left)
            slanted = _slanted(box, line) and all(_slanted(t.box, line) for t in group[2])
            ends_together = all(abs(box.right - t.box.right) < 1.2 * line for t in group[2])
            if slanted and ends_together and _overlap_share(box, group[2]) > 0.3:
                # the lines of one tilted label lie side by side, overlapping and ending about one
                # line apart; neighbouring labels overlap too but end a label spacing apart
                group[0], group[1] = min(group[0], box.left), max(group[1], box.right)
                group[2].append(token)
                break
            # stacked: on its own line, overlapping none of the group's lines in height
            stacked = all(
                min(t.box.bottom, box.bottom) - max(t.box.top, box.top) < 0.3 * min(t.box.height, box.height)
                for t in group[2]
            )
            if overlap > 0.3 * min(group[1] - group[0], box.width) and stacked:
                group[0], group[1] = min(group[0], box.left), max(group[1], box.right)
                group[2].append(token)
                break
        else:
            groups.append([box.left, box.right, [token]])
    return groups


def _joined_labels(tokens: Sequence[OcrToken], line: float) -> list[tuple[float, str]]:
    """One (centre x, text) per label column.

    Stacked lines join into one label. A flat one-line label spanning several label slots is
    split into its words first; wrapped labels are never split. The label spacing is the
    smallest gap between whole labels: a run-together label takes centres away, so the
    median would be too wide.
    """

    groups = _group_stacked(tokens, line)
    centres = sorted((group[0] + group[1]) / 2 for group in groups)
    gaps = np.diff(centres)
    gaps = (
        gaps[gaps >= 0.5 * float(np.median([group[1] - group[0] for group in groups]))] if gaps.size else gaps
    )
    if gaps.size:
        pitch = float(gaps.min())
        alone = [group[2][0] for group in groups if len(group[2]) == 1]
        stacked = [token for group in groups if len(group[2]) > 1 for token in group[2]]
        groups = _group_stacked(_split_run_together(alone, line, pitch) + stacked, line)
    return sorted((_anchor(group, line), _text(group)) for group in groups)


def _text(group: list) -> str:
    # stacked lines read top to bottom; tilted lines lie side by side, read left to right
    return " ".join(
        token.normalized_text for token in sorted(group[2], key=lambda t: (t.box.top, t.box.left))
    )


def _anchor(group: list, line: float) -> float:
    """Where a label stands on the axis: its centre, or for slanted text its upper right end.

    Text slanted up to the right ends at its tick; its box centre drifts left by an amount that
    grows with the label's length (see ``_slanted``).
    """

    if all(_slanted(token.box, line) for token in group[2]):
        # several lines of one tilted label: the lowest line ends nearest the tick
        box = max((token.box for token in group[2]), key=lambda b: b.bottom)
        return box.right - 0.5 * line
    return (group[0] + group[1]) / 2


_MONTHS = {
    m: k
    for k, m in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
    )
}
_YEAR = r"(\d{4}|\d{2})"
_DATE_FORMS = (
    (re.compile(rf"^{_YEAR}$"), lambda m: (m[1], 0.0)),
    (re.compile(rf"^([1-4])\s*Q\s*'?{_YEAR}$", re.I), lambda m: (m[2], (int(m[1]) - 1) / 4)),
    (re.compile(rf"^Q([1-4])[\s'\-]*{_YEAR}$", re.I), lambda m: (m[2], (int(m[1]) - 1) / 4)),
    (
        re.compile(rf"^([A-Za-z]{{3}})[A-Za-z]*\.?[\s'\-]*{_YEAR}$"),
        lambda m: (m[2], _MONTHS[m[1].lower()] / 12),
    ),
    (re.compile(rf"^(\d{{1,2}})/{_YEAR}$"), lambda m: (m[2], (int(m[1]) - 1) / 12)),
)


def _date_parts(text: str) -> tuple[str, float] | None:
    """The year digits and the fraction of a year a label stands for: "2008", "08", "1Q08",
    "Q3 2019", "Jan-07", "Mar 2012", "11/11"; None for anything else."""

    for pattern, parts in _DATE_FORMS:
        match = pattern.match(text.strip())
        if match is None:
            continue
        try:
            year, fraction = parts(match)
        except KeyError:  # three letters that are not a month
            return None
        if not 0 <= fraction < 1:  # a month number over 12
            return None
        return year, fraction
    return None


def _year_positions(labels: list[tuple[float, str]]) -> tuple[float, float] | None:
    """Slope and intercept from pixel x to the time the labels stand for, in years.

    Labels are years, quarters, months or month/year (see ``_date_parts``); two-digit years
    are unwrapped (a first year from 30 on is in the 1900s, below it in the 2000s, and a step
    back starts the next century). None unless at least ``_DATE_SHARE`` of the labels (and three)
    are dates and they rise evenly enough for a straight line to place each within a quarter
    of their spacing; one label off the line may be left out of the fit.
    """

    parsed = [(x, _date_parts(text)) for x, text in labels]
    dated = [(x, parts) for x, parts in parsed if parts is not None]
    if len(dated) < max(2, _DATE_SHARE * len(labels)) or (len(labels) > 2 and len(dated) < 3):
        return None
    if all(len(year) == 2 for _, (year, _) in dated):
        first = int(dated[0][1][0])
        century, previous, values = (1900 if first >= 30 else 2000), None, []
        for _, (year, fraction) in dated:
            if previous is not None and int(year) < previous:
                century += 100
            values.append(century + int(year) + fraction)
            previous = int(year)
    else:
        values = [int(year) + fraction for _, (year, fraction) in dated]
    xs = np.array([x for x, _ in dated])
    ys = np.array(values, dtype=float)
    spacing = float(np.median(np.abs(np.diff(ys)))) or 1.0
    slope, intercept = np.polyfit(xs, ys, 1)
    residual = np.abs(slope * xs + intercept - ys)
    if residual.max() > 0.25 * spacing and len(xs) >= 4:
        # one label set off its place (a last year squeezed in at the axis end) is left out
        keep = residual < residual.max()
        xs, ys = xs[keep], ys[keep]
        slope, intercept = np.polyfit(xs, ys, 1)
        residual = np.abs(slope * xs + intercept - ys)
    if slope <= 0 or residual.max() > 0.25 * spacing:
        return None
    return float(slope), float(intercept)


def _colour_classes(
    image: np.ndarray, pieces: list[tuple[int, int]], tops: np.ndarray, base: int
) -> tuple[list[int], list[np.ndarray]]:
    """Each bar's colour class, in order (-1 for a bar with no body), and each class's colour (CIELAB).

    A bar's colour is the median of its body. Bars join a class when their colour is within
    ``_CLASS_DELTA`` (CIELAB distance) of its first bar, so two shades of one blue are two
    classes and a bar's own shading is not.
    """

    seeds: list[np.ndarray] = []
    out: list[int] = []
    for start, end in pieces:
        finite = tops[start:end][np.isfinite(tops[start:end])]
        edge = int(np.median(finite)) if finite.size else base
        rows = slice(edge + 1, base) if edge < base else slice(base + 2, edge)
        body = image[rows, start:end].reshape(-1, 3)
        if body.size == 0:
            out.append(-1)
            continue
        pixel = np.median(body, axis=0).astype(np.uint8).reshape(1, 1, 3)
        colour = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        match = next(
            (k for k, seed in enumerate(seeds) if np.linalg.norm(colour - seed) < _CLASS_DELTA), None
        )
        if match is None:
            seeds.append(colour)
            match = len(seeds) - 1
        out.append(match)
    return out, seeds


def _swatch(image: np.ndarray, box, size: float, background: np.ndarray) -> np.ndarray | None:
    """The pixels inside a legend swatch at the start of a text line, or None when there is none.

    The swatch is looked for from three text heights left of the text box to 1.5 heights into
    it (OCR often takes the swatch into the box, but then it starts the box). It is the run of
    ink columns nearest the
    text's start that is 0.4 to 2 text heights tall, about square (0.5 to 2.5 times as wide as
    tall) and filled (``_SWATCH_FILL`` ink) or outlined (ink along all four sides and in the corners);
    letters are thinner or open on a side. It must stand alone:
    the ink it belongs to is no wider than itself and at most three swatches tall (legend
    swatches may touch in a column; the corner of a bar beside the text belongs to the bar).
    Its inside leaves out a one-pixel rim, so a white box with a dark outline is white.
    """

    height = image.shape[0]
    if box.top < 0 or box.bottom > height:
        return None  # text cut off at the image's edge (a title over a page's panel)
    top, bottom = int(max(0, box.top)), int(min(height, box.bottom + 1))
    left, right = int(max(0, box.left - 3 * size)), int(min(image.shape[1], box.left + 1.5 * size))
    if right - left < 3 or bottom - top < 3:
        return None
    strip = image[top:bottom, left:right].astype(np.int16)
    ink = np.abs(strip - background).max(-1) > _INK
    edges = np.flatnonzero(np.diff(np.r_[0, ink.any(0).astype(int), 0]))
    found, nearest = None, None
    for x0, x1 in zip(edges[::2], edges[1::2], strict=True):
        rows = np.flatnonzero(ink[:, x0:x1].any(1))
        if rows.size == 0:
            continue
        y0, y1 = rows.min(), rows.max() + 1
        w, h = x1 - x0, y1 - y0
        if not (0.4 * size <= h <= 2 * size and 0.5 * h <= w <= 2.5 * h and w >= 3 and h >= 3):
            continue
        if left + x0 > box.left + 0.3 * size:
            continue  # inside the words: a swatch lies before the text or starts its box
        cell = ink[y0:y1, x0:x1]
        filled = cell.mean() >= _SWATCH_FILL
        # each side from the better of its outer two rows or columns (anti-aliased edges)
        sides = min(
            max(cell[0].mean(), cell[1].mean()),
            max(cell[-1].mean(), cell[-2].mean()),
            max(cell[:, 0].mean(), cell[:, 1].mean()),
            max(cell[:, -1].mean(), cell[:, -2].mean()),
        )
        # a drawn box has inked corners; round letters (O, Q, C) do not
        corners = all(cell[r : r + 2, c : c + 2].any() for r in (0, h - 2) for c in (0, w - 2))
        outlined = sides >= _SWATCH_SIDES and corners  # its inside may be pale
        # the one nearest the text's start, one right before the text first (a bold first
        # letter can pass for a box; letters of a word further left are not a swatch)
        before = left + x1 <= box.left + 0.3 * size and box.left - (left + x1) <= size
        distance = (not before, abs(left + x0 - box.left))
        if (filled or outlined) and (nearest is None or distance < nearest):
            found, nearest = (x0, x1, y0, y1), distance
    if found is None:
        return None
    x0, x1, y0, y1 = found
    inside = strip[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] if min(x1 - x0, y1 - y0) > 4 else strip[y0:y1, x0:x1]
    # a swatch stands alone: the ink it is part of is no bigger than itself (the corner of a
    # bar beside the text belongs to the whole bar)
    pad = int(2 * size)
    wy0, wy1 = max(0, top + y0 - pad), min(height, top + y1 + pad)
    wx0, wx1 = max(0, left + x0 - pad), min(image.shape[1], left + x1 + pad)
    window = np.abs(image[wy0:wy1, wx0:wx1].astype(np.int16) - background).max(-1) > _INK
    _, labels_, stats, _ = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    cy, cx = top + (y0 + y1) // 2 - wy0, left + (x0 + x1) // 2 - wx0
    component = labels_[cy, cx]
    if component > 0:
        _, _, cw, ch, _ = stats[component]
        if cw > (x1 - x0) + 3 or ch > 3 * (y1 - y0) + 3:  # a column of touching swatches is fine
            return None
    return inside


def _legend_series(
    image: np.ndarray, ocr: OcrOutput, role_of: dict[str, str], background: np.ndarray, line: float
) -> int:
    """How many legend entries in clearly different colours (``_CLASS_DELTA`` apart) the chart has."""

    seen: list[np.ndarray] = []
    for token in ocr.tokens:
        if role_of.get(token.token_id) in ("y_tick", "x_label") or not any(
            c.isalpha() for c in token.normalized_text
        ):
            continue
        inside = _swatch(image, token.box, max(token.box.height, line, 6.0), background)
        if inside is None:
            continue
        pixel = np.median(inside.reshape(-1, 3), axis=0).astype(np.uint8).reshape(1, 1, 3)
        lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        if all(np.linalg.norm(lab - other) >= _CLASS_DELTA for other in seen):
            seen.append(lab)
    return len(seen)


def _marked(image: np.ndarray, box, size: float, background: np.ndarray) -> bool:
    """Whether ink stands within three text heights left of a text line (a legend entry's mark)."""

    top, bottom = int(box.top), int(np.ceil(box.bottom))
    left, right = max(0, int(box.left - 3 * size)), max(0, int(box.left) - 2)
    patch = image[top:bottom, left:right]
    return bool(patch.size and (np.abs(patch.astype(np.int16) - background).max(-1) > _INK).mean() > 0.05)


def _legend_names(
    image: np.ndarray,
    ocr: OcrOutput,
    role_of: dict[str, str],
    colours: list[np.ndarray],
    background: np.ndarray,
    line: float,
) -> list[str]:
    """Each series' legend text, by the colour of the swatch just left of a text line.

    A swatch is the box of non-background pixels within three text heights left of a token
    that is neither a tick nor an x label; its colour is the median of its inside (a white box
    with a dark outline is white). It names the series whose colour is nearest, within
    ``_CLASS_DELTA``; each series takes at most one name, "" where none is found.
    """

    height, width = image.shape[:2]
    found: dict[int, tuple[float, str]] = {}
    for token in ocr.tokens:
        if role_of.get(token.token_id) in ("y_tick", "x_label") or not any(
            c.isalpha() for c in token.normalized_text
        ):
            continue
        box = token.box
        size = max(box.height, line, 6.0)
        inside = _swatch(image, box, size, background)
        if inside is None:
            continue
        pixel = np.median(inside.reshape(-1, 3), axis=0).astype(np.uint8).reshape(1, 1, 3)
        lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        distances = [float(np.linalg.norm(lab - colour)) for colour in colours]
        best = int(np.argmin(distances))
        if distances[best] < _CLASS_DELTA and (best not in found or distances[best] < found[best][0]):
            # a legend entry may wrap: lines starting at the same left edge right under it
            text, last = token.original_text.strip(), box
            for _ in range(3):
                below = [
                    t
                    for t in ocr.tokens
                    if abs(t.box.left - box.left) <= 0.5 * size
                    and 0 <= t.box.top - last.bottom <= 0.6 * size
                    and _swatch(image, t.box, size, background) is None  # its own swatch: next entry
                    and not _marked(image, t.box, size, background)  # a line sample: next entry
                ]
                if not below:
                    break
                text, last = f"{text} {below[0].original_text.strip()}", below[0].box
            found[best] = (distances[best], text)
    return [found[k][1] if k in found else "" for k in range(len(colours))]


def _axis_columns(ocr: OcrOutput) -> list[tuple[float, float]]:
    """The vertical spans of number columns that look like value axes.

    Numbers stacked on their own rows whose boxes overlap horizontally chain into one column
    (labels of different widths stay together; a row of year labels does not). A column splits
    where a gap is over ``_PANEL_GAP`` times its usual spacing (charts stacked on one margin; a
    missing tick label or two leaves less). A run of three or more evenly spaced numbers is an
    axis.
    """

    numbers = sorted((t for t in ocr.tokens if t.parsed_number is not None), key=lambda t: t.box.left)
    columns: list[list] = []
    for token in numbers:
        for column in columns:
            stacked = all(
                min(t.box.bottom, token.box.bottom) <= max(t.box.top, token.box.top) for t in column
            )
            overlaps = any(
                min(t.box.right, token.box.right) > max(t.box.left, token.box.left) for t in column
            )
            if stacked and overlaps:
                column.append(token)
                break
        else:
            columns.append([token])
    spans: list[tuple[float, float]] = []
    for column in columns:
        ys = sorted(t.box.center_y for t in column)
        if len(ys) < 3:
            continue
        gaps = np.diff(ys)
        usual = float(np.median(gaps))
        runs, start = [], 0
        for k, gap in enumerate(gaps):
            if gap > _PANEL_GAP * usual:
                runs.append(ys[start : k + 1])
                start = k + 1
        runs.append(ys[start:])
        for run in runs:
            steps = np.diff(run)
            if len(run) >= 3 and steps.std() < 0.35 * steps.mean():  # evenly spaced, as ticks are
                spans.append((run[0], run[-1]))
    return spans


def _composite(ocr: OcrOutput) -> bool:
    """Whether the image holds several charts stacked one above the other: two value axes whose
    vertical spans do not overlap (a right-hand axis overlaps the left one)."""

    spans = _axis_columns(ocr)
    return any(b[0] > a[1] or a[0] > b[1] for k, a in enumerate(spans) for b in spans[k + 1 :])


def _grouped(classes: list[int], labels: int, slots: list[int] | None = None) -> bool:
    """Whether the bars are grouped series.

    Colours cycling A B A B (2 to 4 classes, at least two full cycles, ``_CYCLE_MATCH`` of
    the bars in step, since a bar too low to see breaks the cycle) are, whatever the labels.
    So are bars outnumbering labels 1.5 to 1 (at most 4.5 to 1) in two classes that each hold
    ``_CLASS_SHARE`` of them, when the bars under one label (``slots``, the nearest label of
    each bar) mostly differ in colour: slivers of one textured or outlined bar repeat theirs.
    A series drawn over another in the same columns is not caught.
    """

    for period in (2, 3, 4):
        cycle = classes[:period]
        repeats = len(classes) >= 2 * period and len(set(cycle)) == period and -1 not in cycle
        matching = sum(one == cycle[k % period] for k, one in enumerate(classes))
        if repeats and matching >= _CYCLE_MATCH * len(classes):
            return True
    if labels and 1.5 * labels <= len(classes) <= 4.5 * labels:
        counts = [classes.count(one) for one in set(classes) if one >= 0]
        if sum(count >= _CLASS_SHARE * len(classes) for count in counts) < 2:
            return False
        if slots is None:
            return True
        groups: dict[int, list[int]] = {}
        for cls, slot in zip(classes, slots, strict=True):
            groups.setdefault(slot, []).append(cls)
        shared = [group for group in groups.values() if len(group) > 1]
        distinct = sum(len(set(group)) == len(group) for group in shared)
        return bool(shared) and distinct >= _CYCLE_MATCH * len(shared)
    return False


def _hsv(pixel: np.ndarray) -> tuple[float, int, int]:
    hue, saturation, value = cv2.cvtColor(pixel.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    return float(hue) * 2.0, int(saturation), int(value)


def _piece_hue(image: np.ndarray, one: dict, tops: np.ndarray, base: int) -> float | str | None:
    """A bar's hue class from the median colour of its body (see ``_clear_hue``)."""

    top = int(min(one["top"], base))
    bottom = int(max(one["top"], base))
    body = image[top + 1 : bottom, one["start"] : one["end"]].reshape(-1, 3)
    if body.size == 0:
        return "unsure"
    return _clear_hue(np.median(body, axis=0))


def _piece_lab(image: np.ndarray, one: dict, base: int) -> np.ndarray:
    top, bottom = int(min(one["top"], base)), int(max(one["top"], base))
    body = image[top + 1 : bottom, one["start"] : one["end"]].reshape(-1, 3)
    pixel = np.median(body, axis=0).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def _clear_hue(pixel: np.ndarray) -> float | str | None:
    """A column's colour class for cutting runs: a hue, None for clearly grey, or "unsure"."""

    hue, saturation, value = _hsv(pixel)
    if saturation < _GREY or value < _DARK:
        return None
    return hue if saturation >= _VIVID else "unsure"


def _same_hue(first, second) -> bool:
    if first is None or second is None:
        return first is second
    return min(abs(first - second), 360 - abs(first - second)) <= _HUE_DEGREES


def _split_by_hue(
    image: np.ndarray, runs: list[tuple[int, int]], tops: np.ndarray, base: int
) -> list[tuple[int, int]]:
    """Runs cut where the bars' colour changes hue: side-by-side bars of grouped series."""

    out = []
    for start, end in runs:
        hues = [_clear_hue(image[int((tops[x] + base) / 2), x]) for x in range(start, end)]
        cuts = [start]
        for x in range(start + 2, end - 1):
            k = x - start
            # two clear columns each side, looking past one unsure (anti-aliased) column
            before = [h for h in hues[max(0, k - 3) : k] if h != "unsure"][-2:]
            after = [h for h in hues[k : k + 3] if h != "unsure"][:2]
            if len(before) < 2 or len(after) < 2:
                continue
            steady = _same_hue(*before) and _same_hue(*after)
            if steady and not _same_hue(before[0], after[0]) and x - cuts[-1] >= 2:
                cuts.append(x)
        cuts.append(end)
        # an outline is a sliver of another colour, not a bar: keep pieces a bar wide
        least = max(3.0, 0.25 * (end - start))
        kept = [start]
        for cut, after in zip(cuts[1:-1], cuts[2:], strict=True):
            if cut - kept[-1] >= least and after - cut >= least:
                kept.append(cut)
        kept.append(end)
        out += list(zip(kept[:-1], kept[1:], strict=True))
    return out


def _round_step(step: float) -> float | None:
    """The round time step (1, 1/2, 1/4, 1/12 year) within 15 % of ``step``, if any."""

    for nice in (1.0, 0.5, 0.25, 1 / 12):
        if abs(step - nice) <= 0.15 * nice:
            return nice
    return None


def _on_grid(position: float, step: float | None) -> float:
    return round(round(position / step) * step, 2) if step else round(position, 2)


def _pitch(signal: np.ndarray) -> float | None:
    """The strongest period between 1.5 and 30 pixels in a column signal."""

    signal = signal - signal.mean()
    if signal.size < 8 or not signal.any():
        return None
    size = 8 * signal.size
    spectrum = np.abs(np.fft.rfft(signal, size))
    frequencies = np.fft.rfftfreq(size)
    band = (frequencies > 1 / 30) & (frequencies < 1 / 1.5)
    if not band.any():
        return None
    return float(1 / frequencies[band][spectrum[band].argmax()])


def read_value_bars(
    image: np.ndarray,
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    calibration: YCalibrationResult,
    shading: tuple[np.ndarray, ...] = (),
) -> ValueBars | None:
    """The bars of an upright bar chart read off its y axis, or None when none are found.

    ``shading`` holds colours of pale bands behind the bars (highlighted periods), found on a
    first pass; their pixels are background on the second.
    """

    if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
        return None
    if _composite(ocr):
        return None  # several charts on one page: one scale cannot read them
    img = image.astype(np.int16)
    height, width = img.shape[:2]
    role_of = {assignment.token_id: assignment.role for assignment in roles.assignments}
    y_ticks = [token for token in ocr.tokens if role_of.get(token.token_id) == "y_tick"]
    x_labels = [token for token in ocr.tokens if role_of.get(token.token_id) == "x_label"]
    # the plot lies between the tick labels the scale was fitted on (numbers printed over bars
    # can be taken for ticks too, but are not inliers)
    axis_ids = {point.token_id for point in calibration.inliers}
    axis_ticks = [t for t in y_ticks if t.token_id in axis_ids] or y_ticks
    left = int(max((t.box.right for t in axis_ticks if t.box.right < width / 2), default=0)) + 1
    right = int(min((t.box.left for t in axis_ticks if t.box.left > width / 2), default=width))
    low, high = calibration.visible_labeled_range or (None, None)
    zero = None
    if calibration.scale == "linear" and low is not None and high is not None and low <= 0 <= high:
        zero = int(round(-calibration.intercept / calibration.slope))
    # the plot stands on zero, or on its lowest tick when zero is off the axis
    # the plot's foot is its lowest tick; bars stand on zero, or on that tick when zero is off
    # the axis
    foot = max((point.pixel_y for point in calibration.inliers), default=None)
    floor = zero if zero is not None else foot
    x_labels = _label_row(img, np.median(img.reshape(-1, 3), axis=0), ocr, role_of, x_labels, floor, foot)
    # the legend and series names read the corrected roles
    label_ids = {t.token_id for t in x_labels}
    role_of = {
        **{tid: ("other" if role == "x_label" else role) for tid, role in role_of.items()},
        **dict.fromkeys(label_ids, "x_label"),
    }
    # the plot ends at the x labels under it; labels printed above (over bars that hang
    # below zero) do not end it
    under_labels = [t.box.top for t in x_labels if floor is None or t.box.center_y > floor]
    bottom = int(min(under_labels, default=height))
    if right - left < 4 or bottom < 4:
        return None

    tick_rows = sorted(point.pixel_y for point in calibration.inliers) or [0.0, float(bottom)]
    band_top = int(max(0, tick_rows[0]))
    band_bottom = int(min(bottom, band_top + max(4, 0.1 * (tick_rows[-1] - tick_rows[0]))))
    region = img[band_top:band_bottom, left:right]
    if region.size == 0:
        region = img[:bottom, left:right]
    colours, counts = np.unique((region // 8).reshape(-1, 3), axis=0, return_counts=True)
    background = colours[counts.argmax()] * 8 + 4
    strength = np.abs(img - background).max(-1)

    ink = strength > _INK
    for colour in shading:  # a shading band behind the bars is background
        ink &= np.abs(img - colour).max(-1) > _INK // 2
    text = np.zeros_like(ink)
    for token in ocr.tokens:
        box = token.box
        junk = box.width * box.height > _JUNK_AREA * height * width
        if junk or not any(character.isalnum() for character in token.normalized_text):
            continue
        text[
            max(0, int(box.top) - 1) : int(np.ceil(box.bottom)) + 1,
            max(0, int(box.left) - 1) : int(np.ceil(box.right)) + 1,
        ] = True
    ink &= ~text
    ink[:, :left] = False
    ink[:, right:] = False
    ink[bottom:, :] = False
    raw_ink = ink.copy()
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((_CLOSE, 1), np.uint8)).astype(bool)
    row_count = ink.sum(1)
    if not row_count.any():
        return None

    if zero is not None and 0 < zero < bottom + 2:  # labels can start right at the zero line
        # the best-covered row within two pixels of the zero pixel: the zero line, or the
        # bars' foot; not a row inside bars that hang below it
        rows = range(max(1, zero - 2), min(bottom, zero + 3))
        base = max(rows, key=lambda row: (row_count[row], -abs(row - zero)))
    else:
        base = int(np.flatnonzero(row_count >= 0.5 * row_count.max()).max())
    near = np.flatnonzero(ink[max(0, base - 2) : base + 1].any(0))
    if near.size:
        rule = 0
        while (
            rule <= _RULE_ROWS
            and base - rule > 0
            and ink[base - rule, near[0] : near[-1] + 1].mean() >= _RULE_COVER
        ):
            rule += 1
        if 0 < rule <= _RULE_ROWS:
            base -= rule
        else:
            rule = 0
    else:
        rule = 0
    if base < 2:
        return None
    hang = base + rule + 1  # first row under the baseline and its rule

    tops = np.full(width, np.nan)
    for x in range(left, right):
        if not (ink[base, x] or ink[base - 1, x] or text[base, x] or text[base - 1, x]):
            continue
        row = base
        while row > 1:
            if ink[row - 1, x] or ink[row - 2, x]:
                row -= 1
                continue
            if text[row - 1, x]:  # through a label inside the bar, if the bar goes on above it
                above = row - 1
                while above > 0 and text[above, x]:
                    above -= 1
                over = above if ink[above, x] else above - 1
                # the bar goes on above the label in its own colour (not a marker over a value)
                if (
                    above > 0
                    and ink[over, x]
                    # (at the foot, under a label overlapping it, there is no colour to compare)
                    and (
                        row >= base
                        or np.abs(img[over, x] - np.median(img[row:base, x], axis=0)).max() <= _BAR_COLOUR
                    )
                ):
                    row = above + 1
                    continue
                # a label box over the bar's top: the bar goes on under it in its own colour
                # (glyph strokes may break it for a row or two)
                own = img[min(row + 1, base), x]
                probe, misses, reached, matched = row - 1, 0, row, 0
                while probe > above and misses <= 2:
                    if np.abs(img[probe, x] - own).max() <= _INK:
                        reached, misses, matched = probe, 0, matched + 1
                    else:
                        misses += 1
                    probe -= 1
                # solid bar colour, not the odd glyph pixel of a label above a short bar
                if reached < row and matched >= _UNDER_LABEL * (row - reached):
                    row = reached
            break
        body = strength[min(row + 1, base), x]
        fraction = min(strength[row - 1, x] / body, 1.0) if body > 0 and row > 0 else 0.0
        tops[x] = row - fraction
    # with 0 on the axis, a column with no bar up may hang one down: its far end is the value
    if zero is not None:
        for x in range(left, right):
            if np.isfinite(tops[x]) and base + 1 - tops[x] >= _MIN_HEIGHT:
                continue
            if hang >= bottom or not (ink[hang, x] or ink[min(hang + 1, bottom - 1), x]):
                continue
            row = hang
            while row + 2 < bottom and (ink[row + 1, x] or ink[row + 2, x]):
                row += 1
            body = strength[max(row - 1, hang), x]
            fraction = min(strength[row + 1, x] / body, 1.0) if body > 0 and row + 1 < height else 0.0
            if row + 1 - hang >= _MIN_HEIGHT:
                tops[x] = row + 1 + fraction
    heights = np.abs(np.nan_to_num(np.where(tops > base + 1, tops - hang, base + 1 - tops)))

    standing = heights >= _MIN_HEIGHT
    edges = np.flatnonzero(np.diff(np.r_[0, standing.astype(int), 0]))
    runs = list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))
    if not runs:
        return None
    runs = _split_by_hue(image, runs, tops, base)

    def through_base(a: int, b: int) -> bool:
        # a callout box drawn across the baseline holds lines of text and goes on solid under
        # the axis rule; a bar ends at the baseline, or hangs from it alone, and a shading band
        # behind bars holds no text
        if not np.isfinite(tops[a:b]).any() or np.nanmin(tops[a:b]) >= base - 2 * _MIN_HEIGHT:
            return False
        inside = [
            t for t in ocr.tokens if a <= t.box.center_x < b and np.nanmin(tops[a:b]) <= t.box.center_y < base
        ]
        if len(inside) < 2:
            return False
        text_line = float(np.median([t.box.height for t in y_ticks])) if y_ticks else 0.0
        rows = slice(hang + 1, hang + 1 + max(6, int(text_line)))
        # off the text (labels under the rule), the box is still solid; the page is not
        free = ~text[rows, a:b]
        if free.sum() == 0 or (strength[rows, a:b] > _INK)[free].mean() < 0.9:
            return False
        # one box: the same colour above the baseline as under the rule (not the page around
        # a shaded plot area)
        above = img[max(0, base - 6) : base - 1, a:b][~text[max(0, base - 6) : base - 1, a:b]]
        below = img[rows, a:b][free]
        return bool(above.size and np.abs(np.median(above, 0) - np.median(below, 0)).max() <= _INK)

    runs = [(a, b) for a, b in runs if not through_base(a, b)]
    if not runs:
        return None
    line = float(np.median([t.box.height for t in y_ticks])) if y_ticks else 0.0
    labels = _joined_labels(x_labels, line)
    run_width = float(np.median([end - start for start, end in runs]))
    pieces: list[tuple[int, int]] = []
    for start, end in runs:
        if end - start <= 1.6 * run_width and len(runs) >= 0.7 * max(1, len(labels)):
            pieces.append((start, end))
            continue
        cuts = [start]
        cuts += [x for x in range(start + 1, end) if abs(tops[x] - tops[x - 1]) > _STEP]
        cuts.append(end)
        pieces += [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    top_tick = tick_rows[0]
    pieces = [(a, b) for a, b in pieces if not (b - a <= 3 and np.nanmin(tops[a:b]) <= top_tick + 2)]

    # a gap between bars crossed by close gridlines stands to the top tick once they are
    # joined, but is mostly empty in the ink as drawn; several such gaps mean a dense grid that
    # can hide pale bars (3-D cylinders on a grid), so the chart is left to another reader
    def hollow_gap(a: int, b: int) -> bool:
        top = int(np.nanmin(tops[a:b]))
        drawn = raw_ink[top : base + 1, a:b]
        return top <= top_tick + 3 and drawn.size > 0 and drawn.mean() < _HOLLOW

    hollow = [(a, b) for a, b in pieces if hollow_gap(a, b)]
    # a shading band behind the bars (a highlighted period) stands to the top tick, much wider
    # than a bar, and hides the bars drawn on it: its colour is taken out and the chart read again
    median_width = float(np.median([b - a for a, b in pieces])) if pieces else 0.0

    def shading_band(a: int, b: int) -> bool:
        top = int(np.nanmin(tops[a:b]))
        if b - a <= _SHADING_WIDTH * median_width or top > top_tick + 3:
            return False
        if a <= left + 1 or b >= right - 1:
            return False  # touching the plot's side: the page margin around a shaded plot
        if raw_ink[top : base + 1, a:b].mean() < 0.5:
            return False  # mostly empty: a gap crossed by gridlines, not a solid band
        body = img[top + 2 : base - 1, a:b].reshape(-1, 3)
        off = np.abs(np.median(body, axis=0) - background).max() if body.size else 0
        if not _INK <= off < 60:
            return False  # a band is pale, yet not the plot's own background
        # and has no outline: a pale bar is drawn with dark edges, a band is not
        edges = [img[top + 2 : base - 1, x].reshape(-1, 3) for x in (a, a + 1, b - 2, b - 1)]
        return all(np.abs(np.median(edge, axis=0) - background).max() < 60 for edge in edges if edge.size)

    bands = [(a, b) for a, b in pieces if shading_band(a, b)]
    if bands:
        if shading:
            return None  # bands left after taking their colour out: not readable here
        colours = []
        for a, b in bands:
            top = int(np.nanmin(tops[a:b]))
            colours.append(np.median(img[top + 2 : base - 1, a + 2 : b - 2].reshape(-1, 3), axis=0))
        return read_value_bars(image, ocr, roles, calibration, tuple(colours))
    if len(hollow) >= _HOLLOW_GAPS:
        return None
    pieces = [piece for piece in pieces if piece not in hollow]
    if not pieces:
        return None
    # bars of one chart are about as wide as each other: drop pieces under half the width of
    # the taller ones (noise on the baseline, stray marks)
    piece_heights = [float(heights[a:b].max()) for a, b in pieces]
    reference = float(
        np.median(
            [b - a for (a, b), h in zip(pieces, piece_heights, strict=True) if h >= 0.25 * max(piece_heights)]
        )
    )
    pieces = [(a, b) for a, b in pieces if b - a >= max(1.0, 0.5 * reference)]

    # Dense: many evenly spaced bars per label, mostly standing apart (texture cut into
    # slivers is uneven and comes from few runs). Bars then keep their own slots: the runs
    # when the gaps show, otherwise slots of the bars' pitch.
    span_start, span_end = pieces[0][0], pieces[-1][1]
    label_pitch = (
        float(np.median(np.diff([x for x, _ in labels]))) if len(labels) > 1 else float(right - left)
    )
    steps = np.diff([(a + b) / 2 for a, b in pieces])
    dense = (
        bool(labels)
        and len(pieces) >= _DENSE_MIN
        and len(pieces) >= _DENSE_PER_LABEL * len(labels)
        and steps.size > 1
        and steps.std() < _DENSE_STEP_CV * steps.mean()
        and len(runs) >= _DENSE_RUNS * len(pieces)
    )
    # touching dense bars stand gap-free and their tops step at nearly every bar; slivers of
    # one textured bar share its top
    covered = float(standing[span_start:span_end].mean())
    jumps = np.diff(tops[span_start:span_end])
    stepping = np.abs(jumps) > _STEP
    top_steps = int(stepping.sum())
    # a one-column spike (up and straight back) is texture noise, not a bar
    spikes = int(np.sum(stepping[:-1] & stepping[1:] & (np.sign(jumps[:-1]) != np.sign(jumps[1:]))))
    dense = dense or (
        bool(labels)
        and len(pieces) >= _DENSE_MIN
        and covered >= _DENSE_COVER
        and top_steps >= _DENSE_STEPS * len(labels)
        and spikes < _DENSE_SPIKES * top_steps
    )
    # dense charts (20 bars or more) alternate shades of one series; only others are judged
    classes, colours = _colour_classes(image, pieces, tops, base)
    slot_of = [
        min(range(len(labels)), key=lambda k: abs(labels[k][0] - (a + b) / 2)) if labels else 0
        for a, b in pieces
    ]
    grouped = not dense and _grouped(classes, len(labels), slot_of)
    if dense and len(runs) < 0.7 * len(pieces):
        signal = strength[max(0, base - 15) : base - 1, span_start:span_end].mean(0)
        pitch = _pitch(signal)
        if pitch is not None and pitch < 0.5 * label_pitch:
            count = max(1, int(round((span_end - span_start) / pitch)))
            pitch = (span_end - span_start) / count
            pieces = [
                (int(round(span_start + k * pitch)), int(round(span_start + (k + 1) * pitch)))
                for k in range(count)
            ]

    def bar(start: int, end: int) -> dict | None:
        inner = slice(start + 1, end - 1) if end - start >= 4 else slice(start, end)
        columns = tops[inner][np.isfinite(tops[inner]) & (heights[inner] >= _MIN_HEIGHT)]
        top = float(np.median(columns)) if columns.size else base + 1.0
        value = calibration.value_at(top)
        if value is None or not np.isfinite(value):
            return None
        return {"start": start, "end": end, "x": (start + end - 1) / 2, "top": top, "value": value}

    bars = [one for one in (bar(a, b) for a, b in pieces) if one is not None]
    if not bars:
        return None
    # a label with no bar above it: exactly 0 when the axis shows 0, else the axis foot
    zero_value = 0.0 if zero is not None else calibration.value_at(base + 1.0)
    out: list[ValueBar] = []
    if dense:
        fit = _year_positions(labels)

        # overlaid series in a dense chart differ in hue (white bars behind blue ones); shades
        # of one hue are one series. Slots with no bar standing are dropped.
        def flat(one: dict) -> bool:
            # a bar has a flat top; a piece straddling a gap and a bar has its columns' tops
            # spread out, and their median lands mid-bar
            inner = (
                tops[one["start"] + 1 : one["end"] - 1]
                if one["end"] - one["start"] >= 4
                else tops[one["start"] : one["end"]]
            )
            inner = inner[np.isfinite(inner)]
            return inner.size == 0 or np.ptp(inner) <= max(3.0, 0.15 * abs(base + 1 - one["top"]))

        standing_bars = [one for one in bars if abs(base + 1 - one["top"]) >= _MIN_HEIGHT]
        hues = [_piece_hue(image, one, tops, base) for one in standing_bars]
        groups: list[list[int]] = []
        for index, hue in enumerate(hues):
            if hue == "unsure":
                continue
            for group in groups:
                if _same_hue(hues[group[0]], hue):
                    group.append(index)
                    break
            else:
                groups.append([index])
        major = [g for g in groups if len(g) >= _CLASS_SHARE * len(standing_bars)]
        if len(major) < 2:
            major = [list(range(len(standing_bars)))]
            seeds: list[np.ndarray] = []
        else:
            major.sort(key=lambda g: hues[g[0]] is not None)  # the grey series behind first
            seeds = [_piece_lab(image, standing_bars[g[0]], base) for g in major]
        # bars a round time apart (a year, half, quarter, month) are dated on that grid, which
        # takes out the small offset of a slanted label's anchor
        pitch = (
            float(np.median(np.diff(sorted(one["x"] for one in standing_bars))))
            if len(standing_bars) > 1
            else 0.0
        )
        step = _round_step(fit[0] * pitch) if fit and pitch > 0 else None
        for series, group in enumerate(major):
            # a series' bars are about as wide as each other: narrower slivers are its bars
            # peeking from behind another series, or noise
            typical = float(np.median([standing_bars[k]["end"] - standing_bars[k]["start"] for k in group]))
            for index in group:
                one = standing_bars[index]
                if len(major) > 1 and (one["end"] - one["start"] < 0.5 * typical or not flat(one)):
                    continue  # overlaid series only: one bar's own pieces are left alone
                nearest = min(labels, key=lambda label: abs(label[0] - one["x"]))
                on_label = abs(nearest[0] - one["x"]) <= 0.5 * (one["end"] - one["start"])
                out.append(
                    ValueBar(
                        label=nearest[1] if on_label or fit is None else "",
                        position=_on_grid(fit[0] * one["x"] + fit[1], step) if fit else None,
                        value=one["value"],
                        pixel_x=one["x"],
                        pixel_top=one["top"],
                        series=series,
                    )
                )
        names = _legend_names(image, ocr, role_of, seeds, background, line) if seeds else [""]
        # many "bars" hanging the same few pixels under the baseline are the axis rule under
        # gaps (a coloured plot area between real bars), not bars below zero
        hanging = [
            round(bar.pixel_top - (base + 1.0))
            for bar in out
            if 0 < bar.pixel_top - (base + 1.0) <= 3 * _MIN_HEIGHT
        ]
        if hanging and max(hanging.count(k) for k in hanging) >= _DENSE_FLAT * len(out):
            return None
        return ValueBars(bars=out, dense=True, baseline_pixel=base + 1.0, series_names=names)

    def paired(series_bars: list[dict], series: int) -> list[ValueBar]:
        """One series' bars with their x labels: in order, nearest, or merged slivers."""

        if labels and len(series_bars) > 1.3 * len(labels):
            # slivers of textured or broken bars: one bar per label from the pieces nearest it
            groups: dict[int, list[dict]] = {}
            for one in series_bars:
                index = min(range(len(labels)), key=lambda k: abs(labels[k][0] - one["x"]))
                groups.setdefault(index, []).append(one)
            series_bars = [
                merged
                for merged in (
                    bar(min(one["start"] for one in group), max(one["end"] for one in group))
                    for _, group in sorted(groups.items())
                )
                if merged is not None
            ]
        if labels and len(series_bars) == len(labels):
            pairs = list(zip(labels, series_bars, strict=True))
        elif labels and len(series_bars) <= 1.3 * len(labels):
            free = list(series_bars)
            pairs = []
            for label in labels:
                close = [one for one in free if abs(one["x"] - label[0]) <= 0.6 * label_pitch]
                if close:
                    chosen = min(close, key=lambda one: abs(one["x"] - label[0]))
                    free.remove(chosen)
                    pairs.append((label, chosen))
                else:
                    pairs.append((label, None))
        else:
            pairs = [
                (min(labels, key=lambda label: abs(label[0] - one["x"])) if labels else (one["x"], ""), one)
                for one in series_bars
            ]
        out: list[ValueBar] = []
        for (label_x, text_), one in pairs:
            if one is None:
                if zero_value is not None:
                    out.append(
                        ValueBar(
                            label=text_,
                            value=zero_value,
                            pixel_x=label_x,
                            pixel_top=base + 1.0,
                            drawn=False,
                            series=series,
                        )
                    )
            else:
                out.append(
                    ValueBar(
                        label=text_, value=one["value"], pixel_x=one["x"], pixel_top=one["top"], series=series
                    )
                )
        return out

    if not grouped:
        if _legend_series(image, ocr, role_of, background, line) >= 2:
            return None  # the legend lists several series but one was seen: some are hidden
        if len(labels) == 1 and len(pieces) >= 3:
            return None  # one "label" over several bars is not their categories (a legend line)
        out = paired(bars, 0)
        if labels and sum(bar.drawn for bar in out) < 0.5 * len(labels):
            return None  # most labels have no bar: the bars are hidden or not bars at all
        return ValueBars(bars=out, dense=False, baseline_pixel=base + 1.0) if out else None
    # grouped series: one series per colour class that holds a share of the bars, ordered by
    # where its bars sit within their label's group (left first, as legends list them)
    by_piece = {(one["start"], one["end"]): one for one in bars}
    members: dict[int, list[dict]] = {}
    for (start, end), cls in zip(pieces, classes, strict=True):
        if cls >= 0 and (start, end) in by_piece:
            members.setdefault(cls, []).append(by_piece[(start, end)])
    # a series needs two bars and its share of them; one whose bars all stand under _FLAT
    # pixels is the gaps or axis ink between one series' bars, which is then read alone
    # a series needs two bars, or one per category on a one-category chart whose legend names
    # at least as many colours
    fewest = 2
    if len(labels) == 1 and _legend_series(image, ocr, role_of, background, line) >= len(members):
        fewest = 1
    major = [cls for cls, group in members.items() if len(group) >= max(fewest, _CLASS_SHARE * len(pieces))]
    standing_up = [cls for cls in major if max(abs(one["top"] - (base + 1)) for one in members[cls]) >= _FLAT]
    if len(standing_up) < 2:
        if len(major) < 2 or not standing_up:
            return None  # colours that do not make two series: left to another reader
        if _legend_series(image, ocr, role_of, background, line) >= 2:
            return None  # the legend lists several series but one was seen: some are hidden
        out = paired(members[standing_up[0]], 0)
        return ValueBars(bars=out, dense=False, baseline_pixel=base + 1.0) if out else None
    major = standing_up
    offset = {
        cls: float(
            np.median(
                [
                    one["x"] - min(labels, key=lambda label: abs(label[0] - one["x"]))[0]
                    for one in members[cls]
                ]
            )
        )
        if labels
        else 0.0
        for cls in major
    }
    major.sort(key=lambda cls: offset[cls])
    out = [one for series, cls in enumerate(major) for one in paired(members[cls], series)]
    names = _legend_names(image, ocr, role_of, [colours[cls] for cls in major], background, line)
    return ValueBars(bars=out, dense=False, baseline_pixel=base + 1.0, series_names=names) if out else None
