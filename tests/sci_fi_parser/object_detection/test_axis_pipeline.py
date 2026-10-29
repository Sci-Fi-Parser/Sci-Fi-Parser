import json

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.axis_analysis import _prefer_rotated, analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.detection_pipeline import OcrExtractionResult, format_ocr_output
from sci_fi_parser.object_detection.models import AxisCandidate, RoleInferenceResult, YCalibrationResult
from sci_fi_parser.object_detection.normalization import normalize_ocr_output, parse_numeric_token


def test_line_chart_uses_chart_neutral_axis_evidence():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    ocr = normalize_ocr_output(
        ["100", "50", "0", "A", "B", "Quarterly results"],
        [0.99] * 6,
        [
            [5, 15, 25, 25],
            [5, 45, 25, 55],
            [5, 75, 25, 85],
            [40, 88, 50, 98],
            [70, 88, 80, 98],
            [35, 2, 75, 12],
        ],
    )

    result = analyze_ocr_cv(image, ocr, "line_chart")

    assert result.chart_type == "line_chart"
    assert result.initial_elements == []
    assert result.roles.selected_y_candidate_id is not None
    selected = next(
        candidate
        for candidate in result.roles.y_candidates
        if candidate.candidate_id == result.roles.selected_y_candidate_id
    )
    assert "elements_on_right" in selected.score_components
    assert result.calibration.succeeded
    assert result.calibration.slope is not None
    assert result.calibration.slope < 0

    context = json.loads(
        format_ocr_output(
            OcrExtractionResult(
                image_name="line.png",
                chart_type="line_chart",
                element_candidates=[],
                ocr_result=ocr,
                element_ocr_matches=[],
                stage_result=result,
            )
        )
    )
    calibration = context["y_calibration"]
    assert calibration["visible_labeled_range"] == [0.0, 100.0]
    assert calibration["extrapolation_limits"]["value_at_pixel_y_min"] == pytest.approx(125.0)
    assert calibration["extrapolation_limits"]["value_at_pixel_y_max"] == pytest.approx(-25.0)
    assert "normally remain near" in context["calibration_guidance"]
    assert context["image_size"] == {"width": 100, "height": 100}
    assert len(context["ocr_tokens"]) == 6
    title = next(token for token in context["ocr_tokens"] if token["text"] == "Quarterly results")
    assert title["role"] == "other"
    assert title["bbox"] == {"left": 35.0, "top": 2.0, "right": 75.0, "bottom": 12.0}


def _horizontal_bar_chart():
    image = np.full((280, 360, 3), 255, np.uint8)
    for y, value in zip((50, 100, 150, 200), (40, 90, 65, 20), strict=True):
        cv2.rectangle(image, (80, y - 15), (80 + int(value * 2.4), y + 15), (90, 90, 90), -1)
    labels = ["0", "25", "50", "75", "100", "Alpha", "Beta", "Gamma", "Delta"]
    boxes = [
        *[[x - 10, 244, x + 10, 256] for x in (80, 140, 200, 260, 320)],
        *[[20, y - 6, 70, y + 6] for y in (50, 100, 150, 200)],
    ]
    return image, normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def _vertical_bar_chart_with_years():
    image = np.full((280, 360, 3), 255, np.uint8)
    for x, value in zip((90, 150, 210, 270, 330), (40, 90, 65, 20, 75), strict=True):
        cv2.rectangle(image, (x - 18, 230 - int(value * 2)), (x + 18, 230), (90, 90, 90), -1)
    labels = ["100", "75", "50", "25", "0", "2001", "2002", "2003", "2004", "2005"]
    boxes = [
        *[[22, y - 6, 48, y + 6] for y in (30, 80, 130, 180, 230)],
        *[[x - 14, 244, x + 14, 256] for x in (90, 150, 210, 270, 330)],
    ]
    return image, normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def test_horizontal_bar_chart_gets_an_x_value_axis_in_image_coordinates():
    image, ocr = _horizontal_bar_chart()

    result = analyze_ocr_cv(image, ocr, "bar_chart", detect_bars(image))

    assert result.value_axis == "x"
    assert result.calibration.value_axis == "x"
    assert result.calibration.succeeded
    values = [
        result.calibration.slope * token.box.center_x + result.calibration.intercept
        for token in ocr.tokens[:5]
    ]
    assert values == pytest.approx([0, 25, 50, 75, 100], abs=1e-6)
    assert sorted(label.pixel_y for label in result.calibration.inliers) == pytest.approx(
        [80, 140, 200, 260, 320]
    )
    roles = [assignment.role for assignment in result.roles.assignments]
    assert roles == ["y_tick"] * 5 + ["x_label"] * 4
    selected = next(
        candidate
        for candidate in result.roles.y_candidates
        if candidate.candidate_id == result.roles.selected_y_candidate_id
    )
    assert selected.bounds.model_dump() == {"left": 70.0, "top": 244.0, "right": 330.0, "bottom": 256.0}


def test_line_charts_and_vertical_bars_with_year_labels_stay_upright():
    image, ocr = _horizontal_bar_chart()
    assert analyze_ocr_cv(image, ocr, "line_chart").value_axis == "y"

    image, ocr = _vertical_bar_chart_with_years()
    result = analyze_ocr_cv(image, ocr, "bar_chart", detect_bars(image))
    assert result.value_axis == "y"
    assert [assignment.role for assignment in result.roles.assignments] == ["y_tick"] * 5 + ["x_label"] * 5


def _frame(confidence, succeeded, values=("100", "50", "0")):
    parsed = {f"ocr-{index}": parse_numeric_token(value) for index, value in enumerate(values)}
    candidate = AxisCandidate(
        candidate_id="y-0",
        kind="y_column",
        token_ids=list(parsed),
        score=confidence,
        score_components={},
        bounds={"left": 0, "top": 0, "right": 10, "bottom": 10},
        parsed_values=parsed,
    )
    roles = RoleInferenceResult(
        y_candidates=[candidate], selected_y_candidate_id="y-0", confidence=confidence
    )
    return roles, YCalibrationResult(succeeded=succeeded)


@pytest.mark.parametrize(
    ("upright", "rotated", "expected"),
    [
        (_frame(0.90, True), _frame(0.93, True), False),  # within the margin: keep upright
        (_frame(0.80, True), _frame(0.95, True), True),
        (
            _frame(0.80, True),
            _frame(0.98, True, ("1990", "1995", "2000")),
            False,
        ),  # rotated value axis is years
        (
            _frame(0.98, True, ("2001", "2002", "2003")),
            _frame(0.60, True),
            True,
        ),  # upright value axis is years
        (_frame(0.00, False), _frame(0.70, True), False),  # nothing upright, weak rotated: abstain
        (_frame(0.00, False), _frame(0.90, True), True),
        (_frame(0.00, False), _frame(0.95, False), False),
    ],
)
def test_orientation_selection(upright, rotated, expected):
    assert _prefer_rotated(upright, rotated) is expected
