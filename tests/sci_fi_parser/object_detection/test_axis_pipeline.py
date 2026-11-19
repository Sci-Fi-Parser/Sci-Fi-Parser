import json

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.axis_analysis import _prefer_rotated, analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.computer_vision.risk import (
    axis_risk_features,
    load_risk_model,
    score_axis_risk,
)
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
        (
            _frame(0.90, True, ("0.5", "0")),
            _frame(0.90, True, ("30", "20", "10", "0")),
            True,
        ),  # two labels upright against a full rotated scale
    ],
)
def test_orientation_selection(upright, rotated, expected):
    assert _prefer_rotated(upright, rotated) is expected


def test_numeric_labels_of_a_horizontal_chart_are_calibrated_along_the_image_y_axis():
    # Value axis along the bottom; numeric categories 1..4 down the left, 1 at the top.
    labels = ["1", "2", "3", "4", "0", "50", "100"]
    boxes = [[20, top, 34, top + 12] for top in (40, 100, 160, 220)]
    boxes += [[centre - 12, 270, centre + 12, 282] for centre in (100, 250, 400)]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    result = analyze_ocr_cv(np.full((300, 512, 3), 255, np.uint8), ocr, "bar_chart")

    assert result.value_axis == "x"
    assert result.calibration.visible_labeled_range == (0.0, 100.0)
    assert result.label_calibration.value_axis == "y"
    assert result.label_calibration.visible_labeled_range == (1.0, 4.0)
    assert result.label_calibration.value_at(166) == pytest.approx(3, rel=0.01)


def test_ocr_evidence_lists_both_axes_with_their_scale_and_range():
    labels = ["10000", "100", "1", "2000", "2010", "2020"]
    boxes = [[20, top, 50, top + 12] for top in (30, 130, 230)]
    boxes += [[centre - 15, 270, centre + 15, 282] for centre in (100, 250, 400)]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)
    stage = analyze_ocr_cv(np.full((300, 512, 3), 255, np.uint8), ocr, "line_chart")

    evidence = json.loads(
        format_ocr_output(
            OcrExtractionResult(
                image_name="line.png",
                chart_type="line_chart",
                element_candidates=[],
                ocr_result=ocr,
                element_ocr_matches=[],
                stage_result=stage,
            )
        )
    )

    assert evidence["axes"]["y"]["scale"] == "log"
    assert evidence["axes"]["y"]["role"] == "value"
    assert evidence["axes"]["y"]["range"] == [1.0, 10000.0]
    assert evidence["axes"]["x"]["scale"] == "linear"
    assert evidence["axes"]["x"]["role"] == "label"
    assert evidence["axes"]["x"]["range"] == [2000.0, 2020.0]
    assert "10^(slope" in evidence["calibration_guidance"]


def _stage():
    labels = ["30", "20", "10", "Apples", "Pears", "Plums"]
    boxes = [[20, top, 44, top + 12] for top in (40, 130, 220)]
    boxes += [[centre - 20, 270, centre + 20, 282] for centre in (120, 250, 380)]
    ocr = normalize_ocr_output(labels, [0.5] * len(labels), boxes)
    return ocr, analyze_ocr_cv(np.full((300, 512, 3), 255, np.uint8), ocr, "line_chart")


def _risk_model(weight):
    return {
        "features": ["label_confidence_min"],
        "mean": [0.9],
        "scale": [0.1],
        "intercept": 0.0,
        "weights": [weight],
        "threshold": 0.5,
    }


def test_low_confidence_labels_raise_axis_risk():
    _, stage = _stage()

    risky = score_axis_risk(stage, _risk_model(-1.0))
    safe = score_axis_risk(stage, _risk_model(1.0))

    assert risky.needs_review and risky.probability > 0.9
    assert not safe.needs_review and safe.probability < 0.1


def test_every_risk_feature_is_a_finite_number():
    _, stage = _stage()

    assert all(np.isfinite(value) for value in axis_risk_features(stage).values())


def test_a_chart_with_no_axes_still_has_risk_features():
    ocr = normalize_ocr_output([], [], [])

    stage = analyze_ocr_cv(np.full((300, 512, 3), 255, np.uint8), ocr, "line_chart")

    assert axis_risk_features(stage)["calibration_failed"] == 1.0


def test_flagged_charts_tell_the_vlm_to_doubt_the_axes():
    ocr, stage = _stage()
    stage.axis_risk = score_axis_risk(stage, _risk_model(-1.0))

    evidence = json.loads(
        format_ocr_output(
            OcrExtractionResult(
                image_name="line.png",
                chart_type="line_chart",
                element_candidates=[],
                ocr_result=ocr,
                element_ocr_matches=[],
                stage_result=stage,
            )
        )
    )

    assert evidence["axis_risk"]["needs_review"] is True
    assert "likely wrong" in evidence["axis_guidance"]


def test_packaged_risk_model_scores_a_chart():
    model = load_risk_model()
    assert model is not None and set(model["features"]) == set(axis_risk_features(_stage()[1]))

    assert _stage()[1].axis_risk is not None
