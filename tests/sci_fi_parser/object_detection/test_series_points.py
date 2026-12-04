import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.line_series import trace_line_series
from sci_fi_parser.object_detection.computer_vision.series_points import read_line_series
from sci_fi_parser.object_detection.models import (
    OcrBox,
    PlotRegion,
    RoleAssignment,
    RoleInferenceResult,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# A 512x320 chart with plot box (60, 60)-(460, 260); value = 0.5 * (260 - y), ticks every 100 px.
_REGION = PlotRegion(box=OcrBox(left=60, top=60, right=460, bottom=260), confidence=1.0)
_CALIBRATION = YCalibrationResult(succeeded=True, slope=-0.5, intercept=130.0)


def _chart(points, labels, *, gridlines=()):
    image = np.full((320, 512, 3), 255, np.uint8)
    image[260, 60:461] = 120
    image[60:261, 60] = 120
    for y in gridlines:
        image[y, 60:461] = 150
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        for x in range(x0, x1):
            y = int(round(y0 + (y1 - y0) * (x - x0) / (x1 - x0)))
            image[y - 1 : y + 2, x] = 30
    texts = [text for text, _ in labels]
    boxes = [[x - 12, 272, x + 12, 286] for _, x in labels]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=token.token_id, role="x_label", confidence=1.0, reason="")
            for token in ocr.tokens
        ],
        confidence=1.0,
    )
    return image, ocr, roles


def _read(points, labels, **kwargs):
    image, ocr, roles = _chart(points, labels, **kwargs)
    trace = trace_line_series(image, _REGION, ocr)
    return read_line_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION, trace)


def test_points_are_read_at_the_vertices_with_full_precision():
    points = [(100, 220), (200, 100), (300, 200), (400, 120)]
    series = _read(points, [("a", 100), ("b", 200), ("c", 300), ("d", 400)])
    assert [point.x for point in series.points] == ["a", "b", "c", "d"]
    for point, (_, y) in zip(series.points, points, strict=True):
        assert point.pixel_y == pytest.approx(y, abs=1.0)
        assert point.value == pytest.approx(0.5 * (260 - y), abs=0.6)
    assert [point.method for point in series.points][0] == "one_sided"
    assert series.polyline_pixels


def test_a_label_the_line_does_not_reach_gets_no_point():
    series = _read([(100, 220), (200, 100), (300, 200)], [("a", 100), ("b", 200), ("c", 300), ("d", 420)])
    assert [point.x for point in series.points] == ["a", "b", "c"]


def test_a_gridline_crossing_does_not_cut_the_series():
    # the line crosses the gridline at y=140 on its way down from the peak at x=200
    points = [(100, 220), (200, 100), (300, 200)]
    series = _read(points, [("a", 100), ("b", 200), ("c", 300)], gridlines=(140, 200))
    assert [point.x for point in series.points] == ["a", "b", "c"]
    assert series.points[2].pixel_y == pytest.approx(200, abs=1.5)


def test_stacked_tokens_form_one_label():
    image, ocr, roles = _chart([(100, 220), (200, 100), (300, 200)], [("a", 100), ("b", 200), ("c", 300)])
    stacked = normalize_ocr_output(
        ["OCT", "2019", "b", "c"],
        [0.99] * 4,
        [[88, 272, 112, 284], [86, 286, 114, 298], [188, 272, 212, 286], [288, 272, 312, 286]],
    )
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=token.token_id, role="x_label", confidence=1.0, reason="")
            for token in stacked.tokens
        ],
        confidence=1.0,
    )
    trace = trace_line_series(image, _REGION, stacked)
    series = read_line_series(image, stacked, roles, _CALIBRATION, YCalibrationResult(), _REGION, trace)
    assert [point.x for point in series.points] == ["OCT 2019", "b", "c"]


def _with_tokens(image, texts, boxes):
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=token.token_id, role="x_label", confidence=1.0, reason="")
            for token in ocr.tokens
        ],
        confidence=1.0,
    )
    trace = trace_line_series(image, _REGION, ocr)
    return read_line_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION, trace)


def test_stacked_tokens_whose_boxes_overlap_still_form_one_label():
    image, _, _ = _chart([(100, 220), (200, 100), (300, 200)], [])
    texts = ["Aug.", "1999", "Aug.", "2000", "Aug.", "2001"]
    boxes = []
    for x in (100, 200, 300):  # OCR boxes 15 px tall, the year's box starting 4 px into the month's
        boxes += [[x - 11, 272, x + 11, 287], [x - 12, 283, x + 12, 298]]
    series = _with_tokens(image, texts, boxes)
    assert [point.x for point in series.points] == ["Aug. 1999", "Aug. 2000", "Aug. 2001"]


def test_two_date_labels_read_as_one_token_are_split():
    image, _, _ = _chart([(100, 220), (200, 100), (300, 200)], [])
    series = _with_tokens(image, ["04/9912/99", "12/00"], [[85, 272, 215, 286], [285, 272, 315, 286]])
    assert [point.x for point in series.points] == ["04/99", "12/99", "12/00"]
    assert series.points[1].pixel_y == pytest.approx(100, abs=4)


def test_polyline_x_follows_the_ticks_of_rotated_labels():
    from sci_fi_parser.object_detection.models import CalibrationLabel

    points = [(100, 220), (200, 100), (300, 200)]
    image, _, _ = _chart(points, [("a", 100)])
    # 45 degree labels end at their tick: the box centre lies 4.2 px left of it
    boxes = [[tick + 7.8 - 24, 272, tick + 7.8, 296] for tick in (100, 200, 300)]
    ocr = normalize_ocr_output(["2000", "2010", "2020"], [0.99] * 3, boxes)
    for token in ocr.tokens:
        token.text_height = 12.0
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=token.token_id, role="x_label", confidence=1.0, reason="")
            for token in ocr.tokens
        ],
        confidence=1.0,
    )
    # a scale fitted on the box centres, as the label calibration does
    label_scale = YCalibrationResult(
        value_axis="x",
        succeeded=True,
        slope=0.1,
        intercept=2000 - 0.1 * 95.8,
        inliers=[
            CalibrationLabel(
                token_id=token.token_id,
                text=token.normalized_text,
                value=float(token.normalized_text),
                pixel_y=token.box.center_x,
                residual_value=0.0,
                residual_pixels=0.0,
            )
            for token in ocr.tokens
        ],
    )
    trace = trace_line_series(image, _REGION, ocr)
    series = read_line_series(image, ocr, roles, _CALIBRATION, label_scale, _REGION, trace)
    assert [point.pixel_x for point in series.points][1] == pytest.approx(200, abs=0.1)
    at_peak = min(series.polyline_values, key=lambda pair: abs(pair[1] - 0.5 * (260 - 100)))
    assert at_peak[0] == pytest.approx(2010, abs=0.1)  # the box-centre scale would say 2010.42
