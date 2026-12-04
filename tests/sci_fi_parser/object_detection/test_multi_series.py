import cv2
import numpy as np

from sci_fi_parser.object_detection.computer_vision.multi_series import trace_series
from sci_fi_parser.object_detection.models import OcrBox, PlotRegion
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# A 512x320 chart whose plot box is (60, 60)-(460, 260), like the line-series tests.
_REGION = PlotRegion(
    box=OcrBox(left=60, top=60, right=461, bottom=260),
    edge_sources={"left": "spine", "top": "band", "right": "band", "bottom": "band"},
    confidence=1.0,
)
_NAVY, _ORANGE, _BLACK, _GREY = (120, 60, 10), (40, 120, 240), (20, 20, 20), (150, 150, 150)


def _blank():
    image = np.full((320, 512, 3), 255, np.uint8)
    image[60:261, 60] = 120  # left spine
    image[260, 60:461] = 120  # bottom spine
    return image


def _line(image, points, colour, *, thickness=2, dash=None):
    """A polyline; ``dash`` is (inked, blank) pixel lengths along x."""

    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        for x in range(x0, x1 + 1):
            if dash and (x - points[0][0]) % sum(dash) >= dash[0]:
                continue
            y = int(round(y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1)))
            image[y : y + thickness, x] = colour


def _height(series, x):
    return series.trace.y_by_column[str(x)]


def _nearest(traced, colour):
    return min(traced, key=lambda item: np.linalg.norm(np.array(item.colour) - np.array(colour)))


def test_lines_of_different_colours_are_separate_series():
    image = _blank()
    upper = [(70, 200), (200, 120), (330, 150), (450, 80)]
    lower = [(70, 200), (200, 180), (330, 190), (450, 140)]
    _line(image, upper, _NAVY)
    _line(image, lower, _ORANGE)

    traced = trace_series(image, _REGION)

    assert len(traced) == 2
    for points, colour in ((upper, _NAVY), (lower, _ORANGE)):
        series = _nearest(traced, colour)
        for x, y in points[1:]:
            assert abs(_height(series, x) - y) <= 2.0


def test_a_dashed_line_crossing_a_solid_one_of_the_same_colour_is_its_own_series():
    image = _blank()
    solid = [(70, 220), (260, 120), (450, 100)]
    dashed = [(70, 120), (260, 200), (450, 230)]
    _line(image, solid, _BLACK, thickness=3)
    _line(image, dashed, _BLACK, dash=(8, 6))

    traced = trace_series(image, _REGION)

    assert len(traced) == 2
    full, broken = sorted(traced, key=lambda item: -item.duty)
    assert full.duty > 0.95 and 0.4 < broken.duty < 0.75
    assert abs(_height(full, 450) - 101) <= 2.0
    assert abs(_height(broken, 440) - 229) <= 3.0


def test_one_line_is_one_series_even_with_markers_and_gridlines():
    image = _blank()
    for y in (100, 160, 220):
        image[y, 60:461] = 215  # pale gridlines
    points = [(80, 200), (170, 120), (260, 170), (350, 90), (440, 140)]
    _line(image, points, _GREY, thickness=2)
    for x, y in points:
        cv2.circle(image, (x, y), 4, _BLACK, -1)

    traced = trace_series(image, _REGION)

    assert len(traced) == 1
    assert abs(_height(traced[0], 300) - 137) <= 3.0


def test_a_framed_legend_inside_the_plot_is_not_data():
    image = _blank()
    _line(image, [(70, 240), (450, 150)], _BLACK, thickness=3)
    _line(image, [(70, 240), (450, 200)], _BLACK, dash=(8, 6))
    cv2.rectangle(image, (90, 70), (300, 120), (0, 0, 0), 1)  # legend frame
    image[86:89, 240:285] = 20  # solid sample
    for x in range(240, 285, 14):
        image[106:108, x : x + 8] = 20  # dashed sample
    ocr = normalize_ocr_output(["Fund", "Index"], [0.99, 0.99], [[100, 80, 150, 94], [100, 100, 150, 114]])

    traced = trace_series(image, _REGION, ocr)

    assert len(traced) == 2
    assert all(item.trace.x_end > 400 for item in traced)


def test_a_series_hidden_under_another_runs_on_through_it():
    image = _blank()
    shared = [(70, 220), (200, 180)]
    _line(image, [*shared, (450, 100)], _ORANGE, thickness=3)
    _line(image, [*shared, (450, 160)], _NAVY, thickness=3)
    _line(image, shared, _ORANGE, thickness=3)  # orange is drawn last over the shared stretch

    traced = trace_series(image, _REGION)

    hidden = _nearest(traced, _NAVY)
    assert len(traced) == 2
    assert hidden.trace.x_start <= 80  # it starts where the lines start, not where it emerges
    assert hidden.trace.kind_by_column["120"] == "walk"
    assert hidden.trace.kind_by_column["400"] == "piece"


def test_two_grey_lines_that_cross_each_keep_their_shade():
    # black and light grey, both solid: nothing but the shade says which is which after they meet
    image = _blank()
    dark = [(70, 220), (200, 190), (260, 150), (450, 90)]
    light = [(70, 120), (200, 140), (260, 150), (450, 230)]
    _line(image, light, (170, 170, 170), thickness=3)
    _line(image, dark, _BLACK, thickness=3)

    traced = trace_series(image, _REGION)

    assert len(traced) == 2
    for item in traced:
        is_dark = max(item.colour) < 100
        expected = dark if is_dark else light
        assert (
            abs(_height(item, 100) - (expected[0][1] + (expected[1][1] - expected[0][1]) * 30 / 130)) <= 3.0
        )
        assert abs(_height(item, 440) - (229 if not is_dark else 93)) <= 4.0


def test_a_hidden_box_holds_no_series_ink():
    image = _blank()
    _line(image, [(60, 200), (460, 100)], _NAVY)
    _line(image, [(60, 210), (460, 150)], _ORANGE)
    _line(image, [(90, 80), (190, 80)], _BLACK, thickness=3)  # a legend's line sample in the plot
    assert len(trace_series(image, _REGION)) == 3
    traced = trace_series(image, _REGION, hidden=[(90, 80, 191, 83)])
    assert len(traced) == 2
    assert {_nearest(traced, colour).colour for colour in (_NAVY, _ORANGE)} == {one.colour for one in traced}


def test_legend_colours_keep_two_close_colours_apart_where_they_cross():
    orange, amber = (40, 120, 240), (60, 155, 215)  # closer than one ink cluster's reach
    image = _blank()
    _line(image, [(60, 200), (460, 100)], orange)
    _line(image, [(60, 110), (460, 190)], amber)
    traced = trace_series(image, _REGION, colours=[orange, amber])
    assert len(traced) == 2
    rising, falling = _nearest(traced, orange), _nearest(traced, amber)
    assert rising is not falling
    assert abs(_height(rising, 100) - 190) <= 2 and abs(_height(rising, 420) - 110) <= 2
    assert abs(_height(falling, 100) - 118) <= 2 and abs(_height(falling, 420) - 182) <= 2


def test_a_thin_stroke_owning_little_ink_beside_a_line_is_flagged_as_riding_it():
    image = _blank()
    _line(image, [(60, 200), (460, 100)], _NAVY, thickness=3)
    _line(image, [(60, 230), (460, 220)], _ORANGE)
    _line(image, [(300, 140), (380, 70)], _NAVY)  # an annotation arrow leaving the navy line
    traced = trace_series(image, _REGION)
    riders = [one for one in traced if one.rider]
    assert len(riders) == 1 and len(traced) == 3  # the path search ran the arrow on along the line
    assert {one.colour for one in traced if not one.rider} == {_NAVY, _ORANGE}
