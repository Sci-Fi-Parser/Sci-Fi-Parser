"""Tests for splitting a page of several charts into panels."""

from __future__ import annotations

import numpy as np

from sci_fi_parser.object_detection.computer_vision.panels import crop_ocr, split_panels
from sci_fi_parser.object_detection.normalization import normalize_ocr_output


def _axis(values, left, top, step=20):
    return [
        (str(v), [left - 7.0 * len(str(v)), top + step * k, float(left), top + step * k + 12.0])
        for k, v in enumerate(values)
    ]


def _page(charts):
    """A white page with one framed chart per (left, top, right, bottom) box, each with an axis."""

    image = np.full((520, 600, 3), 255, np.uint8)
    items = []
    for left, top, right, bottom in charts:
        image[top:bottom, left + 40 : left + 42] = 0  # spine
        image[bottom - 2 : bottom, left + 40 : right] = 0  # base line
        image[top + 60 : bottom - 2, left + 80 : left + 100] = (180, 120, 40)  # a bar
        items += _axis([40, 30, 20, 10, 0], left + 36, top + 4)
    for _, (x0, y0, x1, y1) in items:  # the labels are ink on the page too
        image[int(y0) + 2 : int(y1) - 2, int(x0) : int(x1)] = 0
    ocr = normalize_ocr_output([t for t, _ in items], [0.99] * len(items), [b for _, b in items])
    return image, ocr


def test_two_charts_stacked_on_a_page_are_split():
    image, ocr = _page([(10, 10, 580, 230), (10, 280, 580, 500)])

    panels = split_panels(image, ocr)

    assert len(panels) == 2
    assert panels[0][1] < 230 <= panels[1][1]


def test_one_chart_with_a_note_below_is_not_split():
    image, ocr = _page([(10, 10, 580, 300)])
    image[400:410, 20:300] = 0  # a source note under the chart: no axis

    assert split_panels(image, ocr) == []


def test_tokens_move_into_their_panel():
    image, ocr = _page([(10, 10, 580, 230), (10, 280, 580, 500)])
    panel = split_panels(image, ocr)[1]

    moved = crop_ocr(ocr, panel)

    assert len(moved.tokens) == 5
    assert all(0 <= t.box.top < panel[3] - panel[1] for t in moved.tokens)


def _side_by_side(divider: bool):
    """Two charts side by side, 18 px apart (too little to cut), with or without a dark rule
    in the middle of the gap."""

    image = np.full((300, 640, 3), 255, np.uint8)
    items = []
    for left in (10, 306):
        image[20:280, left + 40 : left + 42] = 0  # spine
        image[278:280, left + 40 : left + 300] = 0  # base line
        image[100:278, left + 80 : left + 100] = (180, 120, 40)
        items += _axis([40, 30, 20, 10, 0], left + 36, 24, step=50)
    if divider:
        image[5:295, 318:320] = 40
    for _, (x0, y0, x1, y1) in items:
        image[int(y0) + 2 : int(y1) - 2, int(x0) : int(x1)] = 0
    ocr = normalize_ocr_output([t for t, _ in items], [0.99] * len(items), [b for _, b in items])
    return image, ocr


def test_charts_divided_by_a_rule_are_split():
    image, ocr = _side_by_side(divider=True)

    panels = split_panels(image, ocr)

    assert len(panels) == 2
    assert panels[0][2] <= 318 and panels[1][0] >= 320


def test_a_column_of_figures_that_does_not_step_evenly_is_not_an_axis():
    image, ocr = _page([(10, 10, 580, 230)])
    table = _axis([10708, 10001, 9716, 9652], 560, 300)  # a table of ending values beside it
    for _, (x0, y0, x1, y1) in table:
        image[int(y0) + 2 : int(y1) - 2, int(x0) : int(x1)] = 0
    texts = [t.original_text for t in ocr.tokens] + [t for t, _ in table]
    boxes = [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in ocr.tokens] + [b for _, b in table]

    assert split_panels(image, normalize_ocr_output(texts, [0.99] * len(texts), boxes)) == []
