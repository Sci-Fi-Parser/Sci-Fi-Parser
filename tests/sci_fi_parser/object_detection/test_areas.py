"""Tests for the filled-area finder and for filled series in the multi-series tracer.

Charts are drawn with numpy on the multi-series tests' 512x320 canvas; the drawn fill tops
are the truth.
"""

import numpy as np

from sci_fi_parser.object_detection.computer_vision.areas import find_areas
from sci_fi_parser.object_detection.computer_vision.multi_series import trace_series
from sci_fi_parser.object_detection.models import OcrBox, PlotRegion

_REGION = PlotRegion(
    box=OcrBox(left=60, top=60, right=461, bottom=260),
    edge_sources={"left": "spine", "top": "band", "right": "band", "bottom": "band"},
    confidence=1.0,
)
_BOUNDS = (60, 60, 461, 260)
_BLACK, _NAVY = (20, 20, 20), (120, 60, 10)


def _blank():
    image = np.full((320, 512, 3), 255, np.uint8)
    image[60:261, 60] = 120  # left spine
    image[260, 60:461] = 120  # bottom spine
    return image


def _height(points, x):
    xs, ys = zip(*points, strict=True)
    return float(np.interp(x, xs, ys))


def _fill(image, points, colour, floor=None):
    """Fill from the polyline down to ``floor`` (a polyline too), or to the bottom spine."""

    for x in range(points[0][0], points[-1][0] + 1):
        top = int(round(_height(points, x)))
        bottom = int(round(_height(floor, x))) if floor else 260
        image[top:bottom, x] = colour


def _line(image, points, colour, thickness=2):
    for x in range(points[0][0], points[-1][0] + 1):
        y = int(round(_height(points, x)))
        image[y : y + thickness, x] = colour


def test_a_filled_area_is_found_with_its_top_edge():
    image = _blank()
    top = [(61, 200), (200, 150), (330, 170), (460, 100)]
    _fill(image, top, (150, 150, 150))
    _line(image, [(61, 120), (460, 140)], _NAVY)

    areas, background = find_areas(image, _BOUNDS)

    assert len(areas) == 1 and tuple(background) == (255, 255, 255)
    for x in (100, 200, 330, 450):
        assert abs(areas[0].tops[x] - _height(top, x)) <= 1


def test_stacked_pastel_layers_are_separate_areas_lowest_first():
    image = _blank()
    layers = [
        [(61, 230), (460, 200)],
        [(61, 200), (460, 140)],
        [(61, 170), (460, 80)],
    ]
    colours = [(199, 218, 231), (171, 198, 218), (143, 180, 206)]
    floor = None
    for points, colour in zip(layers, colours, strict=True):
        _fill(image, points, colour, floor)
        _line(image, points, (110, 150, 180), thickness=1)  # the darker rim between layers
        floor = points

    areas, _ = find_areas(image, _BOUNDS)

    assert len(areas) == 3
    assert [area.stands_on for area in areas] == [None, 0, 1]
    for area, points in zip(areas, layers, strict=True):
        for x in (100, 260, 450):
            assert abs(area.tops[x] - _height(points, x)) <= 2


def test_a_gradient_fill_is_one_area():
    image = _blank()
    top = [(61, 150), (460, 110)]
    for x in range(61, 461):
        first = int(round(_height(top, x)))
        for y in range(first, 260):
            shade = 200 + 50 * (y - first) / (260 - first)  # darker at the top, fading down
            image[y, x] = (shade, shade, 230)

    areas, _ = find_areas(image, _BOUNDS)

    assert len(areas) == 1
    assert abs(areas[0].tops[300] - _height(top, 300)) <= 1


def test_lines_alone_are_not_areas():
    image = _blank()
    _line(image, [(61, 200), (200, 120), (460, 150)], _NAVY, thickness=3)
    _line(image, [(61, 210), (300, 230), (460, 90)], _BLACK)
    image[100, 61:461] = 200  # a gridline

    areas, _ = find_areas(image, _BOUNDS)

    assert areas == []


def test_a_thick_line_that_floats_is_not_an_area():
    image = _blank()
    _line(image, [(61, 200), (200, 120), (460, 150)], _NAVY, thickness=10)

    areas, _ = find_areas(image, _BOUNDS)

    assert areas == []


def test_stacked_layers_are_kept_over_the_lines_between_them():
    image = _blank()
    lower, upper = [(61, 220), (460, 180)], [(61, 170), (460, 90)]
    _fill(image, lower, (199, 218, 231))
    _fill(image, upper, (143, 180, 206), lower)
    for points in (lower, upper):
        _line(image, points, (90, 120, 150), thickness=2)

    traced = trace_series(image, _REGION)

    assert len(traced) == 2
    top, bottom = sorted(traced, key=lambda item: item.trace.y_by_column["300"])
    assert top.base is bottom and bottom.base is None
    assert abs(top.trace.y_by_column["300"] - _height(upper, 300)) <= 3


def test_a_shaded_band_from_the_top_of_the_plot_is_not_a_series():
    image = _blank()
    image[60:260, 200:420] = (225, 225, 225)
    _line(image, [(61, 200), (460, 150)], _BLACK)

    areas, _ = find_areas(image, _BOUNDS)

    assert areas == []


def test_the_tracer_reads_an_area_as_one_series_beside_the_lines():
    image = _blank()
    top = [(61, 200), (200, 150), (330, 170), (460, 100)]
    _fill(image, top, (150, 150, 150))
    line = [(61, 190), (200, 120), (330, 190), (460, 140)]
    _line(image, line, _NAVY)

    traced = trace_series(image, _REGION)

    assert len(traced) == 2
    area = min(traced, key=lambda item: abs(item.trace.y_by_column["330"] - 170))
    drawn = min(traced, key=lambda item: abs(item.trace.y_by_column["330"] - 190))
    assert area is not drawn
    for x in (100, 200, 450):
        assert abs(area.trace.y_by_column[str(x)] - _height(top, x)) <= 1.5
        assert abs(drawn.trace.y_by_column[str(x)] - _height(line, x)) <= 2.5


def test_an_area_outlined_by_its_own_line_is_one_series():
    image = _blank()
    top = [(61, 200), (200, 150), (330, 170), (460, 100)]
    _fill(image, top, (230, 200, 160))
    _line(image, top, (150, 90, 30), thickness=3)

    traced = trace_series(image, _REGION)

    assert len(traced) == 1
    for x in (100, 200, 450):
        assert abs(traced[0].trace.y_by_column[str(x)] - _height(top, x)) <= 2.5


def test_a_gridline_just_above_a_pale_fill_is_not_its_top():
    image = _blank()
    top = [(61, 170), (200, 166), (330, 168), (460, 164)]
    _fill(image, top, (232, 232, 232))
    _line(image, top, (110, 110, 110), thickness=1)  # the fund's line along the fill's top
    # a one-row gridline a few white rows above: its blurred segment reads as pale as the fill
    image[159, 61:460] = (193, 193, 193)

    areas, _ = find_areas(image, _BOUNDS)

    assert len(areas) == 1
    for x in (100, 200, 330, 450):
        assert abs(areas[0].tops[x] - _height(top, x)) <= 2
