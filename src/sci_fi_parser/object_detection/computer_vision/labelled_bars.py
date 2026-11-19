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

from ..models import LabelledBar, LabelledBars, OcrOutput
from .pie import _MIN_LETTERS, _SHARE, _clean, _letters, _row_label, _share_value, _stacked

_INK_MIN = 25.0
_MIN_ROWS = 3
# A bar is as long as its value says, within this many pixels or this share of itself.
_LENGTH_PIXELS = 3.0
_LENGTH_SHARE = 0.06
_MIN_AGREEMENT = 0.9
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


def read_labelled_bars(image: np.ndarray, ocr: OcrOutput) -> LabelledBars | None:
    """The chart's bars, or ``None`` when it is not bars that each print their percentage.

    Rows of label, bar and value are read as they stand. Columns (the value above its bar,
    the label under it) are a looser layout, in which an axis's tick labels can pass for
    values, so they are only returned when the bar heights confirm them.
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
