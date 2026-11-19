"""Doughnut (ring) pies: the hole, at every size it comes in.

The pie reader samples its slice colours on rings inside the pie's radius; a hole
swallows the inner ones. These tests sweep the hole from a tenth to five sixths of
the radius: the drawing must measure its slices on the band that is left, whatever
text the ring carries on it or in its centre.
"""

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.pie import (
    measure_slices,
    read_pie,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

_COLOURS = [(160, 90, 30), (40, 120, 240), (90, 170, 90), (150, 150, 150)]
_RADIUS = 120
_CENTRE = (200, 200)


def _donut(shares, hole, *, colours=_COLOURS):
    """A pie with a hollow centre swept to the given hole radius, drawn clockwise from the top."""

    image = np.full((400, 640, 3), 255, np.uint8)
    start = -90.0
    for share, colour in zip(shares, colours, strict=False):
        end = start + 360.0 * share / sum(shares)
        cv2.ellipse(image, _CENTRE, (_RADIUS, _RADIUS), 0, start, end, colour, -1)
        start = end
    if hole:
        cv2.circle(image, _CENTRE, hole, (255, 255, 255), -1)
    return image


def _ocr(texts):
    return normalize_ocr_output([text for text, _ in texts], [0.99] * len(texts), [box for _, box in texts])


def _legend(shares):
    """Row texts pairing each share with its label, to the right of the ring."""

    return [
        (f"{label} {share}%", [400, 40 + 30 * index, 520, 56 + 30 * index])
        for index, (label, share) in enumerate(
            zip(("Stocks", "Bonds", "Loans", "Cash"), shares, strict=False)
        )
    ]


@pytest.mark.parametrize("hole", [0.15, 0.35, 0.55, 0.65, 0.72, 0.85])
def test_a_doughnut_measures_its_slices_on_its_band_at_every_hole_size(hole):
    """Hole swept from a tenth to five sixths of the radius: the shares stay exact."""

    drawn = measure_slices(_donut([50.0, 30.0, 15.0, 5.0], int(hole * _RADIUS)), _ocr([]))
    assert sorted(drawn, reverse=True) == pytest.approx([50.0, 30.0, 15.0, 5.0], abs=0.8)


def test_a_thin_ring_with_legend_rows_still_verifies():
    """Before the fix, rings this wide collapsed the drawing into a single blank slice."""

    shares = [50.0, 30.0, 15.0, 5.0]
    pie = read_pie(_donut(shares, int(0.8 * _RADIUS)), _ocr(_legend(shares)))
    assert pie.verified and pie.agreement == 1.0 and pie.drawn_slices == 4
    assert [one.measured for one in pie.slices] != [None, None, None, None]


def test_a_note_set_in_the_hole_is_not_an_entry():
    """Doughnuts often say something in their centre; that text is not a slice label."""

    shares = [50.0, 30.0, 15.0, 5.0]
    image = _donut(shares, int(0.75 * _RADIUS))
    cv2.putText(image, "Percent of net assets", (200 - 90, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    texts = _legend(shares) + [("Percent of net assets", [110, 192, 290, 208])]
    pie = read_pie(image, _ocr(texts))
    assert pie.verified and [one.label for one in pie.slices] == ["Stocks", "Bonds", "Loans", "Cash"]
    assert pie.total == 100.0


def test_labels_printed_across_a_wide_band_do_not_break_the_measured_shares():
    """Real sighting shape: bare labels set inside the ring, larger than the band's middle is wide."""

    shares = [50.0, 30.0, 15.0, 5.0]
    image = _donut(shares, int(0.6 * _RADIUS))
    texts = _legend(shares)
    for index, word in enumerate(("ABS", "RMBS", "CLOs")):  # stacked across the widest slice's band
        cv2.putText(
            image,
            word,
            (_CENTRE[0] + 30, 200 + (index - 1) * 22 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
        )
        texts.append((word, [_CENTRE[0] + 28, 186 + index * 22, _CENTRE[0] + 66, 202 + index * 22]))
    drawn = measure_slices(image, _ocr(texts))
    assert sorted(drawn, reverse=True) == pytest.approx(shares, abs=0.8)


def test_a_wide_doughnut_with_shares_printed_on_its_band_reads_through_a_colour_key():
    """The band carries the shares; the labels stand in a legend keyed by colour swatches."""

    shares = [50.0, 30.0, 20.0]
    hole = int(0.75 * _RADIUS)
    image = _donut(shares, hole, colours=_COLOURS[:3])
    middle = (hole + _RADIUS) / 2.0
    texts = []
    start = -90.0
    for share in shares:
        angle = np.deg2rad(start + 180.0 * share / sum(shares))
        x, y = _CENTRE[0] + middle * np.cos(angle), _CENTRE[1] + middle * np.sin(angle)
        where = (int(x - 14), int(y + 5))
        cv2.putText(image, f"{share}%", where, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        texts.append((f"{share}%", [x - 16, y - 7, x + 16, y + 7]))
        start += 360.0 * share / sum(shares)
    legend = [("Cash", _COLOURS[2]), ("Stocks", _COLOURS[0]), ("Bonds", _COLOURS[1])]
    for index, (label, colour) in enumerate(legend):
        row = 60 + 30 * index
        cv2.rectangle(image, (400, row - 5), (410, row + 5), colour, -1)
        texts.append((label, [420, row - 7, 520, row + 7]))
    pie = read_pie(image, _ocr(texts))
    assert sorted((one.label, one.value) for one in pie.slices) == [
        ("Bonds", 30.0),
        ("Cash", 20.0),
        ("Stocks", 50.0),
    ]
    assert pie.verified and pie.agreement == 1.0


def test_a_plain_pie_is_still_measured_on_its_fixed_rings():
    """No hole: the measurement is the one the pie reader always took."""

    drawn = measure_slices(_donut([50.0, 30.0, 15.0, 5.0], 0), _ocr([]))
    assert sorted(drawn, reverse=True) == pytest.approx([50.0, 30.0, 15.0, 5.0], abs=0.8)
