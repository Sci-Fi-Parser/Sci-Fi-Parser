"""Read a bar chart that prints each bar's value: labels, values, and a check.

The allocation charts of SEC fund reports (sectors, states, security types) are rows of
a label, a bar and the bar's percentage, with no value axis at all. As with pies, the
printed numbers are the data and the drawing is the check on them.

1. Rows. A value is a bare percentage; its label is the text on its row, to its left.
2. Bars. Between a row's label and its value, the inked columns are the bar; their count
   is its length.
3. The check. Bar lengths are proportional to the values: with one pixels-per-point
   factor for the chart, every bar is as long as its value says.

The same chart turned upright puts each value above its bar and the label under it; it is
read the same way, by columns. Charts read off a value axis, and grouped or stacked bars,
are not read here.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..models import LabelledBar, LabelledBars, OcrOutput, OcrToken
from .pie import _MIN_LETTERS, _SHARE, _clean, _letters, _row_label, _share_value, _stacked

_INK_MIN = 25.0
_MIN_ROWS = 3
# A bar is as long as its value says, within this many pixels or this share of itself.
_LENGTH_PIXELS = 3.0
_LENGTH_SHARE = 0.06
_MIN_AGREEMENT = 0.9
# Bars expected shorter than this many pixels are too faint to check.
_TINY = 6.0
# A bar ends within this many text heights of the value printed after it, fills this share of
# the value's row, and all bars start within this many pixels of one left edge.
_GAP_LINES = 1.5
_BAR_FILL = 0.5
_LEFT_EDGE = 3
# A label stands under its bar's value: their centres this close, as a share of the wider.
_COLUMN_ALIGN = 0.6


def _checked(bars: list[LabelledBar], vertical: bool) -> LabelledBars:
    """The bars, with the share of the positive ones that are as long as their values say."""

    # a zero or negative value has no bar to measure on this side of the axis
    positive = [bar for bar in bars if bar.value > 0]
    drawn = [bar for bar in positive if bar.length > 0]
    agreement = 0.0
    if drawn:
        scale = float(np.median([bar.length / bar.value for bar in drawn]))
        fits = [
            abs(bar.length - scale * bar.value) <= max(_LENGTH_PIXELS, _LENGTH_SHARE * scale * bar.value)
            for bar in positive
        ]
        agreement = sum(fits) / len(positive)
    return LabelledBars(
        bars=bars, vertical=vertical, agreement=agreement, verified=agreement >= _MIN_AGREEMENT
    )


def _checked_with_offset(bars: list[LabelledBar]) -> LabelledBars:
    """Like ``_checked`` for bars measured from the image's edge: length = a * value + b.

    The fit leaves out bars under a tenth of the largest value; bars expected to be shorter
    than ``_TINY`` pixels are drawn too faint to measure and are not checked.
    """

    positive = [bar for bar in bars if bar.value > 0]
    big = [bar for bar in positive if bar.value >= 0.1 * max(bar.value for bar in positive)]
    agreement = 0.0
    if len(big) >= 2:
        slope, offset = np.polyfit([bar.value for bar in big], [bar.length for bar in big], 1)
        checkable = [bar for bar in positive if slope * bar.value + offset >= _TINY]
        fits = [
            abs(bar.length - (slope * bar.value + offset))
            <= max(_LENGTH_PIXELS, _LENGTH_SHARE * slope * bar.value)
            for bar in checkable
        ]
        agreement = sum(fits) / len(checkable) if checkable and slope > 0 else 0.0
    return LabelledBars(bars=bars, vertical=False, agreement=agreement, verified=agreement >= _MIN_AGREEMENT)


def _value_then_label_rows(
    tokens: list[OcrToken], shares: dict, labels: list[OcrToken], inked: np.ndarray
) -> list[LabelledBar]:
    """Rows of bar, then value and label to its right ("58.1% Equity"), from the left edge.

    The label is the token's text after its percentage, with any text on the same row to its
    right and a wrapped line just under it. The bar is the solid run of ink that ends just left
    of the value; every drawn bar starts at one left edge, else there are no such rows (a
    callout box or a stray figure is not a bar). A row with no ink left of its value keeps a
    zero length (a bar too thin to draw).
    """

    rows, starts = [], []
    for token in tokens:
        match = shares[token.token_id]
        if match is None or token.original_text[: match.start()].strip():
            continue  # the percentage must lead its token
        beside = [
            label
            for label in labels
            if label.box.left >= token.box.right - 1
            and abs(label.box.center_y - token.box.center_y) <= 0.5 * token.box.height
        ]
        # a wrapped label goes on in a line just under the row, starting within its span
        below = [
            label
            for label in labels
            if token.box.left <= label.box.left <= token.box.right
            and -0.3 * token.box.height <= label.box.top - token.box.bottom <= 0.8 * token.box.height
        ]
        words = [
            token.original_text[match.end() :].strip(),
            *(_clean(w.original_text) for w in sorted(beside, key=lambda w: w.box.left)),
            *(_clean(w.original_text) for w in sorted(below, key=lambda w: w.box.top)),
        ]
        label = " ".join(word for word in words if word)
        if _letters(label) < _MIN_LETTERS:
            continue
        band = inked[int(token.box.top) : int(np.ceil(token.box.bottom)), : max(int(token.box.left) - 2, 0)]
        start, end = _bar_before(band, _GAP_LINES * token.box.height)
        if start is not None:
            starts.append(start)
        rows.append(
            LabelledBar(
                label=_clean(label),
                value=_share_value(match, token.original_text),
                length=float(end - start) if start is not None else 0.0,
            )
        )
    if len(starts) < 2 or max(starts) - min(starts) > _LEFT_EDGE:
        return []
    return rows


def _bar_before(band: np.ndarray, gap: float) -> tuple[int | None, int]:
    """The (start, end) columns of the solid run of ink ending within ``gap`` of the band's right
    end, or (None, 0) when there is none: a bar fills most of its row."""

    columns = band.any(axis=0) if band.size else np.zeros(0, dtype=bool)
    inked = np.flatnonzero(columns)
    if inked.size == 0 or columns.size - 1 - inked[-1] > gap:
        return None, 0
    end = int(inked[-1]) + 1
    start = end
    while start > 0 and columns[start - 1]:
        start -= 1
    if band[:, start:end].mean() < _BAR_FILL:
        return None, 0
    return start, end


def read_labelled_bars(image: np.ndarray, ocr: OcrOutput) -> LabelledBars | None:
    """The chart's bars, or ``None`` when it is not bars that each print their percentage.

    Rows of label, bar and value are read as they stand. Rows of bar, then value and label
    ("58.1% Equity"), and columns (the value above its bar, the label under it) are looser
    layouts, in which other numbers can pass for values, so they are only returned when the
    bar lengths confirm them.
    """

    tokens = sorted(ocr.tokens, key=lambda token: token.box.center_y)
    shares = {token.token_id: _SHARE.search(token.original_text) for token in tokens}
    labels = [
        token
        for token in tokens
        if shares[token.token_id] is None and _letters(token.original_text) >= _MIN_LETTERS
    ]
    bare = [
        token
        for token in tokens
        if (match := shares[token.token_id]) is not None
        and _letters(token.original_text[: match.start()] + token.original_text[match.end() :]) < _MIN_LETTERS
    ]
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    inked = np.abs(gray.astype(float) - float(np.median(gray))) > _INK_MIN
    used: set[str] = set()
    rows = []
    for token in bare:
        side, words = _row_label(token, [label for label in labels if label.token_id not in used])
        if side >= 0:
            continue  # the label is left of the value, with the bar between them
        used.update(word.token_id for word in words)
        first = int(np.ceil(max(word.box.right for word in words))) + 1
        band = inked[int(token.box.top) : int(np.ceil(token.box.bottom)), first : int(token.box.left) - 1]
        rows.append(
            LabelledBar(
                label=" ".join(_clean(word.original_text) for word in words),
                value=_share_value(shares[token.token_id], token.original_text),  # type: ignore[arg-type]
                length=float(band.any(axis=0).sum()) if band.size else 0.0,
            )
        )
    if len(rows) >= _MIN_ROWS:
        return _checked(rows, vertical=False)
    leading = _value_then_label_rows(tokens, shares, labels, inked)
    if len(leading) >= 2:
        # two rows always fit a line with an offset; they must be proportional through zero
        checked = (
            _checked_with_offset(leading) if len(leading) >= _MIN_ROWS else _checked(leading, vertical=False)
        )
        if checked.verified:
            return checked
    columns = []
    for token in sorted(bare, key=lambda token: token.box.center_x):  # bars left to right
        under = [
            label
            for label in labels
            if label.box.top > token.box.bottom
            and abs(label.box.center_x - token.box.center_x)
            <= _COLUMN_ALIGN * max(label.box.width, token.box.width)
        ]
        if not under:
            continue
        slanted = [label for label in under if label.box.height > 1.5 * token.box.height]
        if slanted and len(slanted) == len(under):
            # tilted labels end at their bar: the one whose upper right end is nearest
            head = min(
                slanted, key=lambda label: abs(label.box.right - 0.5 * token.box.height - token.box.center_x)
            )
            lines = [head]
        else:
            head = min(under, key=lambda label: label.box.top)
            lines = [head, *(label for label in under if label is not head and _stacked(head, label))]
        centre = int(round(token.box.center_x))
        band = inked[
            int(np.ceil(token.box.bottom)) + 1 : int(head.box.top) - 1, max(centre - 2, 0) : centre + 3
        ]
        columns.append(
            LabelledBar(
                label=" ".join(_clean(line.original_text) for line in lines),
                value=_share_value(shares[token.token_id], token.original_text),  # type: ignore[arg-type]
                length=float(band.any(axis=1).sum()) if band.size else 0.0,
            )
        )
    checked = _checked(columns, vertical=True) if len(columns) >= _MIN_ROWS else None
    return checked if checked is not None and checked.verified else None
