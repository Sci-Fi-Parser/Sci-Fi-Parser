import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.pie import (
    hint_entries,
    measure_slices,
    read_entries,
    read_pie,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

_COLOURS = [(160, 90, 30), (40, 120, 240), (90, 170, 90), (150, 150, 150), (60, 60, 200)]


def _pie(shares, *, size=(400, 640), centre=(200, 200), radius=120, hole=0, colours=_COLOURS):
    """A pie with the given shares in percent, drawn clockwise from the top."""

    image = np.full((*size, 3), 255, np.uint8)
    start = -90.0
    for share, colour in zip(shares, colours, strict=False):
        end = start + 360.0 * share / sum(shares)
        cv2.ellipse(image, centre, (radius, radius), 0, start, end, colour, -1)
        start = end
    if hole:
        cv2.circle(image, centre, hole, (255, 255, 255), -1)
    return image


def _ocr(texts):
    return normalize_ocr_output([text for text, _ in texts], [0.99] * len(texts), [box for _, box in texts])


def test_slices_are_measured_from_the_drawing():
    drawn = measure_slices(_pie([50, 30, 15, 5]), _ocr([]))
    assert sorted(drawn, reverse=True) == pytest.approx([50, 30, 15, 5], abs=0.7)


def test_a_doughnut_is_measured_across_its_band():
    drawn = measure_slices(_pie([60, 40], hole=55), _ocr([]))
    assert sorted(drawn, reverse=True) == pytest.approx([60, 40], abs=0.7)


def test_an_image_without_a_round_pie_measures_nothing():
    image = np.full((400, 640, 3), 255, np.uint8)
    cv2.rectangle(image, (100, 100), (500, 160), (160, 90, 30), -1)
    assert measure_slices(image, _ocr([])) is None


def test_labels_with_their_share_in_the_same_line_or_the_line_above():
    texts = [
        ("Loans 33.74%", [400, 40, 520, 56]),
        ("Bonds & notes of governments &", [400, 70, 620, 86]),
        ("agencies outside the U.S.", [400, 88, 590, 104]),
        ("0.65%", [400, 106, 440, 122]),
        ("Hardware", [30, 300, 100, 316]),
        ("19.8%", [45, 318, 85, 334]),
        ("Information - 10%", [400, 200, 520, 216]),
    ]
    assert read_entries(_ocr(texts), 640) == [
        ("Loans", 33.74),
        ("Bonds & notes of governments & agencies outside the U.S", 0.65),
        ("Information", 10.0),
        ("Hardware", 19.8),
    ]


def test_a_legend_in_columns_pairs_each_share_with_the_label_on_its_row():
    texts = [
        ("STRATEGY BREAKDOWN", [400, 20, 560, 36]),
        ("37.2%", [400, 44, 440, 58]),
        ("Multi-Strategy", [460, 44, 560, 58]),
        ("24.3%", [400, 62, 440, 76]),
        ("Global", [460, 62, 505, 76]),
        ("Macro", [510, 62, 550, 76]),
        ("(1.00)%", [400, 80, 450, 94]),
        ("Liabilities", [460, 80, 530, 94]),
    ]
    assert read_entries(_ocr(texts), 640) == [
        ("Multi-Strategy", 37.2),
        ("Global Macro", 24.3),
        ("Liabilities", -1.0),
    ]


def test_printed_shares_that_match_the_drawing_verify_the_pie():
    texts = [
        ("Stocks 50.0%", [400, 40, 520, 56]),
        ("Bonds 30.0%", [400, 70, 520, 86]),
        ("Loans 15.0%", [400, 100, 520, 116]),
        ("Cash 5.0%", [400, 130, 520, 146]),
    ]
    pie = read_pie(_pie([50, 30, 15, 5]), _ocr(texts))
    assert pie.verified and pie.drawn_slices == 4 and pie.agreement == 1.0
    assert [(one.label, one.value) for one in pie.slices][0] == ("Stocks", 50.0)
    assert pie.slices[1].measured == pytest.approx(30.0, abs=0.7)


def test_a_misread_share_leaves_the_pie_unverified():
    texts = [("Stocks 50.0%", [400, 40, 520, 56]), ("Bonds 80.0%", [400, 70, 520, 86])]
    pie = read_pie(_pie([50, 50]), _ocr(texts))
    assert not pie.verified and pie.total == 130.0


def test_shares_of_something_larger_are_compared_in_proportion():
    # the three largest holdings as shares of net assets: 12 + 8 + 4 = 24, drawn as a full pie
    texts = [
        ("Alpha Corp.: 12.0%", [400, 40, 560, 56]),
        ("Beta Inc.: 8.0%", [400, 70, 560, 86]),
        ("Gamma Ltd.: 4.0%", [400, 100, 560, 116]),
    ]
    pie = read_pie(_pie([12, 8, 4]), _ocr(texts))
    assert pie.verified and pie.total == 24.0
    assert pie.slices[0].measured == pytest.approx(50.0, abs=0.7)


def test_a_sliver_too_thin_to_measure_does_not_unverify_the_pie():
    texts = [
        ("Stocks 59.6%", [400, 40, 520, 56]),
        ("Bonds 40.0%", [400, 70, 520, 86]),
        ("Cash 0.4%", [400, 100, 520, 116]),
    ]
    pie = read_pie(_pie([59.8, 40.2]), _ocr(texts))  # the sliver is not drawn wide enough to see
    assert pie.verified and pie.drawn_slices == 2
    assert pie.slices[2].measured is None


def test_more_drawn_slices_than_printed_shares_leave_the_pie_unverified():
    texts = [("Stocks 60.0%", [400, 40, 520, 56]), ("Bonds 40.0%", [400, 70, 520, 86])]
    pie = read_pie(_pie([60, 25, 15]), _ocr(texts))  # one share was not read
    assert not pie.verified and pie.drawn_slices == 3


def _keyed(shares, colours, legend):
    """A pie with each share printed on its slice, and a legend of (label, swatch colour) rows."""

    image = _pie(shares, colours=colours)
    texts = []
    start = -90.0
    for share in shares:
        middle = np.deg2rad(start + 180.0 * share / sum(shares))
        x, y = 200 + 78 * np.cos(middle), 200 + 78 * np.sin(middle)
        texts.append((f"{share}%", [x - 16, y - 6, x + 16, y + 6]))
        start += 360.0 * share / sum(shares)
    for index, (label, colour) in enumerate(legend):
        y = 60 + 30 * index
        cv2.rectangle(image, (400, y - 5), (410, y + 5), colour, -1)
        texts.append((label, [420, y - 7, 520, y + 7]))
    return image, _ocr(texts)


def test_shares_printed_on_the_slices_take_their_labels_from_a_colour_key():
    # slices are drawn 50, 30, 20; the legend lists them in another order
    legend = [("Cash", _COLOURS[2]), ("Stocks", _COLOURS[0]), ("Bonds", _COLOURS[1])]
    pie = read_pie(*_keyed([50.0, 30.0, 20.0], _COLOURS[:3], legend))
    assert sorted((one.label, one.value) for one in pie.slices) == [
        ("Bonds", 30.0),
        ("Cash", 20.0),
        ("Stocks", 50.0),
    ]
    assert pie.verified


def test_a_colour_key_of_near_identical_greys_is_not_read():
    greys = [(150, 150, 150), (165, 165, 165), (180, 180, 180)]
    legend = list(zip(["Stocks", "Bonds", "Cash"], greys, strict=True))
    pie = read_pie(*_keyed([50.0, 30.0, 20.0], greys, legend))
    assert pie.slices == [] and pie.drawn_shares


# The text a document converter leaves around a pie that carries no labels of its own.
_TABLE = """As of March 31, 2023 (Unaudited)

<!-- image -->

|  | Security Type/Sector | Percent of Total Net Assets |
| --- | --- | --- |
| <!-- image --> | Corporate Bonds | 29.2% |
| <!-- image --> | U.S. Government and Agencies | 28.8% |
| <!-- image --> | Short-term Investments and Other Assets | 25.8% |
| <!-- image --> | Promissory Notes | 9.1% |
| <!-- image --> | Preferred Stocks | 7.1% |
|  | Total Net Assets | 100.0% |
"""


def test_label_and_share_pairs_are_read_from_text_around_the_chart():
    assert hint_entries(["Growth of $10,000", _TABLE]) == [
        ("Corporate Bonds", 29.2),
        ("U.S. Government and Agencies", 28.8),
        ("Short-term Investments and Other Assets", 25.8),
        ("Promissory Notes", 9.1),
        ("Preferred Stocks", 7.1),
    ]


def test_a_pie_without_labels_takes_them_from_hints_that_fit_its_slices():
    pie = read_pie(_pie([29.2, 28.8, 25.8, 9.1, 7.1]), _ocr([]), [_TABLE])
    assert pie.from_hints and pie.verified
    assert (pie.slices[0].label, pie.slices[0].value) == ("Corporate Bonds", 29.2)
    assert pie.slices[4].measured == pytest.approx(7.1, abs=0.7)


def test_hints_about_something_else_are_ignored():
    pie = read_pie(_pie([60, 40]), _ocr([]), [_TABLE])
    assert pie.slices == [] and not pie.from_hints and not pie.verified
    assert pie.drawn_shares == pytest.approx([60.0, 40.0], abs=0.7)


def test_a_pie_that_prints_its_own_labels_does_not_need_hints():
    texts = [("Stocks 60.0%", [400, 40, 520, 56]), ("Bonds 40.0%", [400, 70, 520, 86])]
    pie = read_pie(_pie([60, 40]), _ocr(texts), [_TABLE])
    assert [one.label for one in pie.slices] == ["Stocks", "Bonds"] and not pie.from_hints


def test_slices_drawn_apart_are_still_one_pie():
    image = _pie([40, 35, 25])
    for degrees in (-90.0, 54.0, 180.0):  # wide background gaps along the slice borders
        angle = np.deg2rad(degrees)
        end = (int(200 + 130 * np.cos(angle)), int(200 + 130 * np.sin(angle)))
        cv2.line(image, (200, 200), end, (255, 255, 255), 7)
    assert sorted(measure_slices(image, _ocr([])), reverse=True) == pytest.approx([40, 35, 25], abs=1.5)
