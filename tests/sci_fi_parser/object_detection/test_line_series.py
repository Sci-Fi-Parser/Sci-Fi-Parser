import numpy as np

from sci_fi_parser.object_detection.computer_vision.line_series import trace_line_series
from sci_fi_parser.object_detection.models import OcrBox, PlotRegion

# A 512x320 chart whose plot box is (60, 60)-(460, 260), like the plot-region tests.


def _region():
    return PlotRegion(
        box=OcrBox(left=60, top=60, right=461, bottom=260),
        edge_sources={"left": "spine", "top": "band", "right": "band", "bottom": "band"},
        confidence=1.0,
    )


def _draw_lines(image):
    image[60:261, 60] = 120  # left spine
    for y in (140, 200, 260):
        image[y, 60:461] = 150  # gridlines
    image[260, 60:461] = 120  # bottom spine
    image[60, 60:461] = 120  # top spine


def _samples(points, *, series=True, dash=False, markers=False):
    image = np.full((320, 512, 3), 255, np.uint8)
    _draw_lines(image)
    if series:
        for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
            steps = x1 - x0
            for offset in range(steps):
                x = x0 + offset
                # real dashes are tens of pixels long, a couple of rows thick
                if dash and (offset // 16) % 2 == 1:
                    continue
                y = int(round(y0 + (y1 - y0) * offset / max(steps, 1)))
                image[y, x] = 40
                image[y + 1, x] = 40
        if markers:
            for x, y in points:
                image[y - 2 : y + 3, x - 2 : x + 3] = 25  # filled marker
    return image


def _y_at(trace, x, reach=2.0):
    assert trace is not None
    return trace.y_at(x, reach)


def test_solid_line_is_traced_at_every_point():
    points = [(100, 100), (200, 150), (300, 120)]
    trace = trace_line_series(_samples(points), _region())
    for x, y in points:
        assert abs(_y_at(trace, x) - y) <= 3.0


def test_dashed_line_is_chained_across_gaps():
    points = [(100, 100), (180, 130), (260, 150), (340, 120), (420, 100)]
    trace = trace_line_series(_samples(points, dash=True), _region())
    assert trace.pieces > 1  # dashes became separate pieces and were chained
    for x, y in points:
        assert abs(_y_at(trace, x) - y) <= 4.0


def test_markers_join_the_line():
    points = [(120, 120), (220, 180), (320, 140)]
    trace = trace_line_series(_samples(points, markers=True), _region())
    for x, y in points:
        assert abs(_y_at(trace, x) - y) <= 3.0


def test_a_flat_run_on_a_gridline_survives():
    image = _samples([(150, 200), (250, 200), (350, 200)])
    trace = trace_line_series(image, _region())
    for x in (150, 200, 250, 300, 350):
        assert _y_at(trace, x, reach=3.0) is not None
        assert abs(_y_at(trace, x, reach=3.0) - 200) <= 6.0


def test_text_inside_the_plot_is_not_part_of_the_line():
    image = _samples([(100, 100), (200, 120), (300, 150)])
    # a data label floating above a vertex, well off the line's height
    image[70:90, 190:230] = 30
    trace = trace_line_series(image, _region())
    assert abs(_y_at(trace, 200) - 120) <= 3.0


def test_no_series_returns_none():
    image = np.full((320, 512, 3), 255, np.uint8)
    _draw_lines(image)
    assert trace_line_series(image, _region()) is None


def test_y_at_reaches_out_for_endpoints_on_the_border():
    points = [(62, 100), (150, 130)]
    trace = trace_line_series(_samples(points), _region())
    # one pixel outside the box spine: the trace should still answer nearby
    assert trace.y_at(62.0) is not None


def test_shaded_plot_area_is_not_taken_for_ink():
    points = [(100, 100), (200, 150), (300, 120)]
    image = _samples(points)
    shade = image[61:260, 61:461]
    shade[shade == 255] = 215  # grey plot background, darker than the page around it
    trace = trace_line_series(image, _region())
    assert trace is not None
    assert abs(_y_at(trace, 200) - 150) <= 3.0


def test_text_inside_the_plot_never_seeds_the_trace():
    from sci_fi_parser.object_detection.normalization import normalize_ocr_output

    points = [(100, 100), (150, 150), (200, 120)]
    image = _samples(points)
    image[170:174, 280:450] = 40  # a caption wider than the series, lying inside the plot
    ocr = normalize_ocr_output(["note"], [0.99], [[278, 164, 452, 180]])
    assert trace_line_series(image, _region()).x_end > 440  # without OCR the caption wins
    trace = trace_line_series(image, _region(), ocr)
    assert trace.x_end < 210
