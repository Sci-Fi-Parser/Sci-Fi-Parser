"""Split an image that holds several charts (a report page) into one panel per chart.

The page is cut along blank bands, first across (full-width rows with almost no ink), then,
inside each strip, down (full-height columns with almost no ink); a thin vertical rule standing
in blank space between charts counts as blank. A piece is a chart panel when it holds a value
axis: three or more evenly spaced numbers stacked in a column, stepping by one value. The
image is split only when at least two pieces are panels; titles, notes and legends that sit
apart from a chart hold no axis and are left out.
"""

from __future__ import annotations

import numpy as np

from ..models import OcrBox, OcrOutput

# A pixel is ink when one channel differs from the page background by more than this.
_INK = 30
# A blank band holds less than this share of ink and is at least this thick (pixels, and as a
# share of the side it cuts across).
_BLANK = 0.002
_MIN_BAND = 6
_BAND_SHARE = 0.015
# A divider between charts is a vertical rule at most this wide, inked over this share of the height.
_DIVIDER = 3
_DIVIDER_HEIGHT = 0.6
_DIVIDER_MARGIN = 3
# A panel is at least this share of the page's height and width.
_MIN_PANEL = 0.12


def _bands(profile: np.ndarray, thick: int) -> list[tuple[int, int]]:
    """The spans between blank runs of at least ``thick`` along an ink profile."""

    blank = profile < _BLANK
    cuts, start, run = [], 0, 0
    for index, empty in enumerate(blank):
        run = run + 1 if empty else 0
        if run == thick:
            cuts.append(index - thick + 1)
    spans, start = [], 0
    for cut in cuts:
        if cut > start:
            spans.append((start, cut))
        # skip the blank run
        end = cut
        while end < len(blank) and blank[end]:
            end += 1
        start = end
    if start < len(blank):
        spans.append((start, len(blank)))
    return [(a, b) for a, b in spans if b - a > 0]


def _steps_by_one_value(rows: list) -> bool:
    """Whether the numbers step by one value, as ticks do and a table's column of figures does
    not: some step is shared by at least two of the steps and 40 % of them (OCR misreads a few)."""

    values = np.diff([t.parsed_number.value for t in rows])
    for step in values:
        if step != 0:
            same = int((np.abs(values - step) <= 0.1 * abs(step)).sum())
            if same >= 2 and same >= 0.4 * values.size:
                return True
    return False


def _has_axis(ocr: OcrOutput, box: tuple[int, int, int, int]) -> bool:
    """Whether three or more evenly spaced numbers stand in one column inside ``box``."""

    left, top, right, bottom = box
    numbers = [
        t
        for t in ocr.tokens
        if t.parsed_number is not None and left <= t.box.center_x <= right and top <= t.box.center_y <= bottom
    ]
    for anchor in numbers:
        column = sorted(
            (t for t in numbers if min(t.box.right, anchor.box.right) > max(t.box.left, anchor.box.left)),
            key=lambda t: t.box.center_y,
        )
        rows = []
        for token in column:  # one number per row: centres at least 0.6 text heights apart
            if not rows or token.box.center_y - rows[-1].box.center_y >= 0.6 * token.box.height:
                rows.append(token)
        if len(rows) < 3:
            continue
        steps = np.diff([t.box.center_y for t in rows])
        if steps.min() > 0 and steps.std() < 0.35 * steps.mean() and _steps_by_one_value(rows):
            return True
    return False


def _without_dividers(ink: np.ndarray, gap: int) -> np.ndarray:
    """``ink`` with thin vertical rules that stand in blank space (dividers between charts) cleared.

    A divider is at most ``_DIVIDER`` pixels wide, runs most of the image's height, and has
    ``gap`` blank columns on each side; a y axis spine does not (its plot's base line and
    gridlines touch it).
    """

    height, width = ink.shape
    tall = ink.mean(0) >= _DIVIDER_HEIGHT
    out = ink
    x = 0
    while x < width:
        if not tall[x]:
            x += 1
            continue
        end = x
        while end < width and tall[end]:
            end += 1
        rows = ink[:, x:end].any(1)
        left, right = ink[rows, max(0, x - gap) : x], ink[rows, end : end + gap]
        if (
            end - x <= _DIVIDER
            and x >= gap
            and end + gap <= width
            and left.mean() < _BLANK
            and right.mean() < _BLANK
        ):
            out = out.copy() if out is ink else out
            out[:, x:end] = False
        x = end
    return out


def split_panels(image: np.ndarray, ocr: OcrOutput) -> list[tuple[int, int, int, int]]:
    """The chart panels of a page, as (left, top, right, bottom); [] when it is one chart."""

    height, width = image.shape[:2]
    pixels = image.reshape(-1, image.shape[-1]) if image.ndim == 3 else image.reshape(-1, 1)
    background = np.median(pixels, axis=0)
    ink = (
        np.abs(image.astype(np.int16) - background).max(-1) > _INK
        if image.ndim == 3
        else (np.abs(image.astype(np.int16) - background) > _INK)
    )
    ink = _without_dividers(ink, _DIVIDER_MARGIN)
    pieces = []
    for top, bottom in _bands(ink.mean(1), max(_MIN_BAND, int(_BAND_SHARE * height))):
        strip = ink[top:bottom]
        for left, right in _bands(strip.mean(0), max(_MIN_BAND, int(_BAND_SHARE * width))):
            if bottom - top >= _MIN_PANEL * height and right - left >= _MIN_PANEL * width:
                pieces.append((left, top, right, bottom))
    panels = [piece for piece in pieces if _has_axis(ocr, piece)]
    return panels if len(panels) >= 2 else []


def crop_ocr(ocr: OcrOutput, panel: tuple[int, int, int, int]) -> OcrOutput:
    """The tokens whose centre lies inside ``panel``, moved into its frame."""

    left, top, right, bottom = panel
    tokens = []
    for token in ocr.tokens:
        box = token.box
        if left <= box.center_x <= right and top <= box.center_y <= bottom:
            moved = OcrBox(
                left=box.left - left, top=box.top - top, right=box.right - left, bottom=box.bottom - top
            )
            polygon = [[x - left, y - top] for x, y in token.polygon] if token.polygon else None
            tokens.append(token.model_copy(update={"box": moved, "polygon": polygon}))
    return ocr.model_copy(update={"tokens": tokens})
