"""The chart-level risk gate: whole-chart features, scoring, and the output integration."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection import axis_analysis, detection_pipeline
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.risk import (
    _SERIES_FEATURE_NAMES,
    CHART_MODEL_FILE,
    chart_risk_features,
    score_chart_risk,
)
from sci_fi_parser.object_detection.models import (
    ChartRisk,
    OcrBox,
    OcrCvStageResult,
    OcrOutput,
    OcrToken,
    RoleAssignment,
    RoleInferenceResult,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# A 512x320 line chart: value = (260 - pixel_y) * 5 / 6, five labelled ticks, a title.
_XS = [100, 190, 280, 370, 440]
_YEARS = ["2001", "2002", "2003", "2004", "2005"]
_POINTS = [(100, 200), (190, 120), (280, 170), (370, 80), (440, 110)]


@pytest.fixture(autouse=True)
def _no_packaged_models(monkeypatch):
    """Keep each test's models local: nothing may load the packaged weights."""

    monkeypatch.setattr(axis_analysis, "load_risk_model", lambda name="": None)


def _stage(last_x: int = 440, labels: list[str] = _YEARS):
    """A line chart through the points, drawn up to ``last_x``, analysed from pixels and text."""

    image = np.full((320, 512, 3), 255, np.uint8)
    cv2.rectangle(image, (60, 40), (460, 260), (120, 120, 120), 1)
    for y in (100, 160, 220):
        cv2.line(image, (60, y), (460, y), (215, 215, 215), 1)
    for x in _XS:
        cv2.line(image, (x, 260), (x, 264), (100, 100, 100), 1)
    visible = [point for point in _POINTS if point[0] <= last_x]
    cv2.polylines(image, [np.array(visible, np.int32)], False, (30, 30, 200), 2)
    ticks = {"0": 260, "50": 200, "100": 140, "150": 80}
    texts = [*ticks, *labels, "Sales"]
    boxes = [[30, y - 6, 52, y + 6] for y in ticks.values()]
    boxes += [[x - 14, 270, x + 14, 282] for x in _XS[: len(labels)]]
    boxes.append([5, 100, 18, 180])
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return analyze_ocr_cv(image, ocr, "line_chart", [])


def _bar_like_stage() -> OcrCvStageResult:
    """A minimal analysed bar chart: two bars' labels, one tick row, no traced series."""

    ticks = ["0", "10"]
    labels = ["a", "b"]
    tokens = [
        OcrToken(
            token_id=f"t{index}",
            original_text=text,
            normalized_text=text,
            confidence=0.9,
            box=OcrBox(left=10, top=50 + 30 * index, right=30, bottom=60 + 30 * index),
        )
        for index, text in enumerate(ticks)
    ] + [
        OcrToken(
            token_id=f"x{index}",
            original_text=text,
            normalized_text=text,
            confidence=0.8,
            box=OcrBox(left=50 + 40 * index, top=200, right=80 + 40 * index, bottom=220),
        )
        for index, text in enumerate(labels)
    ]
    assignments = [
        RoleAssignment(
            token_id=token.token_id,
            role="y_tick" if token.token_id.startswith("t") else "x_label",
            confidence=0.9,
            reason="",
        )
        for token in tokens
    ]
    return OcrCvStageResult(
        chart_type="bar_chart",
        image_width=400,
        image_height=300,
        ocr=OcrOutput(tokens=tokens),
        roles=RoleInferenceResult(assignments=assignments, confidence=0.7),
        calibration=YCalibrationResult(succeeded=True, confidence=0.9),
    )


def test_chart_features_describe_a_clean_line_reading():
    features = chart_risk_features(_stage())

    assert all(np.isfinite(value) for value in features.values())
    # the axis and series signals of the aspect models, and the whole-chart ones
    assert features["ocr_tokens"] > 0.0 and features["ocr_confidence_min"] == 0.99
    assert features["plot_present"] == 1.0 and features["plot_confidence"] > 0.0
    assert features["chart_image_width"] == float(np.log(512))
    assert features["axis_risk_probability"] == 0.0  # no axis model: no prior flag
    assert features["series_features_present"] == 1.0
    assert features["series_points_share"] == 1.0  # every label has a point
    assert features["line_series_risk"] == 0.0  # no series model: no prior flag


def test_chart_features_report_zeros_without_a_traced_series():
    features = chart_risk_features(_bar_like_stage())

    assert features["series_features_present"] == 0.0
    assert all(features[f"series_{name}"] == 0.0 for name in _SERIES_FEATURE_NAMES)
    assert features["printed_values"] == 0.0  # no percentages printed beside the bars
    assert features["roles_abstained"] == 0.0 and features["y_candidates"] == 0.0


def test_series_feature_names_match_what_series_risk_reports():
    stage = _stage()

    from sci_fi_parser.object_detection.computer_vision.risk import series_risk_features

    reported = {f"series_{name}" for name in series_risk_features(stage)}
    assert {f"series_{name}" for name in _SERIES_FEATURE_NAMES} == reported


def test_score_chart_risk_follows_the_model():
    def model(weight: float) -> dict:
        return _chart_model(weight, threshold=0.6)

    features = chart_risk_features(_stage())
    assert features["ocr_tokens"] == pytest.approx(float(np.log1p(10)))  # ten tokens

    # the ten tokens sit five scale units above the mean of five: strongly risky or safe
    risky = score_chart_risk(_stage(), model(1.0))
    assert risky.probability > 0.9 and risky.needs_review
    safe = score_chart_risk(_stage(), model(-1.0))
    assert safe.probability < 0.1 and not safe.needs_review
    middling = score_chart_risk(_stage(), model(1.0) | {"weights": [0.0]})  # 0.5 of nothing
    assert middling.probability == pytest.approx(0.5) and not middling.needs_review


def _chart_model(weight: float = 1.0, threshold: float = 0.6) -> dict:
    """A model that scores by one standardised feature: ``ocr_tokens``."""

    return {
        "features": ["ocr_tokens"],
        "mean": [float(np.log1p(5))],
        "scale": [0.1],
        "intercept": 0.0,
        "weights": [weight],
        "threshold": threshold,
    }


def _fake_weights(monkeypatch, models: dict[str, dict]) -> None:
    """Let ``load_risk_model`` read weights from this dict instead of the package."""

    def load(name: str = "axis_risk_model.json") -> dict | None:
        return models.get(name)

    monkeypatch.setattr(axis_analysis, "load_risk_model", load)


def test_analyze_ocr_cv_scores_chart_risk_when_weights_exist(monkeypatch, tmp_path):
    model = _chart_model()  # exactly the payload the packaged weights file carries
    path = tmp_path / CHART_MODEL_FILE
    path.write_text(json.dumps(model), encoding="utf-8")
    _fake_weights(monkeypatch, {CHART_MODEL_FILE: json.loads(path.read_text(encoding="utf-8"))})

    stage = _stage()

    assert stage.chart_risk is not None
    tokens = chart_risk_features(stage)["ocr_tokens"]
    assert stage.chart_risk.probability == pytest.approx(
        1.0 / (1.0 + np.exp(-(tokens - float(np.log1p(5))) * 10.0))
    )
    assert stage.chart_risk.needs_review  # ten tokens against a mean of five: well over 0.6


def test_analyze_ocr_cv_leaves_chart_risk_none_without_weights(monkeypatch, tmp_path):
    _fake_weights(monkeypatch, {})  # no chart model file: nothing scores

    stage = _stage()

    assert stage.chart_risk is None


def test_pie_charts_never_carry_a_chart_risk(monkeypatch, tmp_path):
    model = _chart_model()
    (tmp_path / CHART_MODEL_FILE).write_text(json.dumps(model), encoding="utf-8")
    _fake_weights(monkeypatch, {CHART_MODEL_FILE: model})

    image = np.full((100, 100, 3), 255, np.uint8)
    ocr = normalize_ocr_output(["50", "50"], [0.99, 0.99], [[10, 10, 20, 20], [30, 30, 40, 40]])
    stage = analyze_ocr_cv(image, ocr, "pie_chart", [])

    assert stage.pie is not None and stage.chart_risk is None


def _result(stage: OcrCvStageResult) -> detection_pipeline.OcrExtractionResult:
    return detection_pipeline.OcrExtractionResult(
        image_name="chart.png",
        chart_type=stage.chart_type,
        element_candidates=[],
        ocr_result=stage.ocr,
        element_ocr_matches=[],
        stage_result=stage,
        chart_risk=stage.chart_risk,
    )


def test_line_evidence_carries_the_chart_flag():
    stage = _stage()
    stage.chart_risk = ChartRisk(probability=0.9, needs_review=True)
    stage.line_series.risk = None

    evidence = json.loads(detection_pipeline.format_ocr_output(_result(stage)))

    assert evidence["chart_risk"]["probability"] == 0.9
    assert evidence["chart_risk"]["needs_review"] is True
    assert "may be partly wrong" in evidence["chart_guidance"]


def test_chart_guidance_comes_only_with_a_needs_review_flag():
    stage = _stage()
    stage.chart_risk = ChartRisk(probability=0.4, needs_review=False)

    evidence = json.loads(detection_pipeline.format_ocr_output(_result(stage)))

    assert evidence["chart_risk"]["needs_review"] is False
    assert "chart_guidance" not in evidence


def test_evidence_without_a_chart_risk_keeps_its_old_shape():
    evidence = json.loads(detection_pipeline.format_ocr_output(_result(_stage())))

    assert "chart_risk" not in evidence and "chart_guidance" not in evidence


def test_axis_evidence_of_an_unanalyzed_chart_carries_the_chart_flag():
    stage = _bar_like_stage()
    stage.chart_risk = ChartRisk(probability=0.8, needs_review=True)

    evidence = json.loads(detection_pipeline.format_ocr_output(_result(stage)))

    assert evidence["chart_risk"]["probability"] == 0.8
    assert "ocr_tokens" in evidence  # the generic axis branch carries it too


def test_to_dict_is_json_safe_with_a_chart_risk():
    stage = _stage()
    stage.chart_risk = ChartRisk(probability=0.9, needs_review=True)
    stage.axis_risk = None
    stage.line_series = None

    payload = json.loads(json.dumps(_result(stage).to_dict()))

    assert payload["chart_risk"] == {"probability": 0.9, "needs_review": True}
    assert payload["stage_result"]["chart_risk"] == {"probability": 0.9, "needs_review": True}


def test_to_dict_without_a_chart_risk_stays_json_safe():
    payload = json.loads(json.dumps(_result(_bar_like_stage()).to_dict()))

    assert payload["chart_risk"] is None


def test_extract_ocr_data_copies_the_stage_chart_risk(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    ocr_output = normalize_ocr_output(["Label 1"], [0.99], [[12, 0, 2, 0]])
    stage = _bar_like_stage()
    stage.chart_risk = ChartRisk(probability=0.7, needs_review=True)

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    monkeypatch.setattr(
        detection_pipeline.cv2, "imread", lambda path: np.zeros((100, 100, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(detection_pipeline, "detect_bars", lambda image: [])
    monkeypatch.setattr(
        detection_pipeline, "analyze_ocr_cv", lambda *args, **kwargs: stage.model_copy(deep=True)
    )

    results = detection_pipeline.extract_ocr_data([("chart-1", image_path, "bar_chart")], FakeOcr())

    assert results[0].chart_risk is not None and results[0].chart_risk.needs_review
    assert json.dumps(results[0].to_dict())  # the whole record stays JSON-safe


def test_the_packaged_model_scores_any_analysed_chart():
    """The chart model in the package, if this tree carries one, matches the feature vector."""

    from sci_fi_parser.object_detection.computer_vision.risk import load_risk_model

    model = load_risk_model(CHART_MODEL_FILE)
    if model is None:
        pytest.skip("no packaged chart risk model")

    features = chart_risk_features(_stage())

    assert set(model["features"]) <= set(features)
    scored = score_chart_risk(_stage(), model)
    assert 0.0 <= scored.probability <= 1.0
