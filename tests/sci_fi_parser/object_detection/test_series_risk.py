"""The series gate: risk features, ``cv_result``, the compact evidence, and the hand-off to the VLM step."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection import axis_analysis, detection_pipeline
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.risk import (
    SERIES_MODEL_FILE,
    score_series_risk,
    series_doubts,
    series_risk_features,
)
from sci_fi_parser.object_detection.models import AxisRisk, SeriesRisk
from sci_fi_parser.object_detection.normalization import normalize_ocr_output
from sci_fi_parser.schema import ImageSet
from sci_fi_parser.vlm.vlm_pipeline import start_vlm
from sci_fi_parser.vlm.vlm_schema import ChartData

# A 512x320 chart: value = (260 - pixel_y) * 5 / 6, five labelled ticks, a title left of the value ticks.
_XS = [100, 190, 280, 370, 440]
_YEARS = ["2001", "2002", "2003", "2004", "2005"]
_POINTS = [(100, 200), (190, 120), (280, 170), (370, 80), (440, 110)]


@pytest.fixture(autouse=True)
def _no_packaged_models(monkeypatch):
    monkeypatch.setattr(axis_analysis, "load_risk_model", lambda name="": None)


def _stage(last_x: int = 440, labels: list[str] = _YEARS):
    """A line chart through the points, drawn up to ``last_x``, analysed from its pixels and text."""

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


def _result(stage):
    return detection_pipeline.OcrExtractionResult(
        image_name="chart.png",
        chart_type="line_chart",
        element_candidates=[],
        ocr_result=stage.ocr,
        element_ocr_matches=[],
        stage_result=stage,
    )


def test_features_describe_a_clean_reading():
    features = series_risk_features(_stage())

    assert all(np.isfinite(value) for value in features.values())
    assert features["points_share"] == 1.0
    assert features["labels_without_point"] == 0.0
    assert features["reconstruction_mean"] < 0.05


def test_a_label_the_line_does_not_reach_is_a_feature_and_a_doubt():
    stage = _stage(last_x=370)

    features = series_risk_features(stage)

    assert features["points_share"] == 0.8
    assert features["labels_without_point"] > 0
    assert any('No point was read for 1 of 5 labels: "2005"' in doubt for doubt in series_doubts(stage))


def test_flagged_axes_are_a_doubt():
    stage = _stage()
    stage.axis_risk = AxisRisk(probability=0.9, needs_review=True)

    assert any("axes may be misread" in doubt for doubt in series_doubts(stage))
    assert series_risk_features(stage)["axis_risk"] == 0.9


def _model(weight: float) -> dict:
    return {
        "features": ["points_share"],
        "mean": [1.0],
        "scale": [0.1],
        "intercept": 0.0,
        "weights": [weight],
        "threshold": 0.5,
    }


def test_series_risk_follows_the_model():
    stage = _stage(last_x=370)  # points_share 0.8, two scale units below the mean

    risky = score_series_risk(stage, _model(-1.0))
    safe = score_series_risk(stage, _model(1.0))

    assert risky.needs_llm and risky.probability > 0.8
    assert not safe.needs_llm and safe.probability < 0.2


def test_the_packaged_model_scores_a_series_when_the_analysis_runs(monkeypatch):
    monkeypatch.setattr(
        axis_analysis,
        "load_risk_model",
        lambda name="": _model(-1.0) if name == SERIES_MODEL_FILE else None,
    )

    stage = _stage()

    assert stage.line_series is not None and stage.line_series.risk is not None
    assert stage.axis_risk is None


def test_cv_result_without_a_model_asks_for_an_llm():
    stage = _stage()

    cv = detection_pipeline.cv_result(stage)

    assert cv["needs_llm"] is True and cv["probability"] is None
    chart = ChartData.model_validate(cv["chart_data"])
    assert chart.chart_type == "line" and not chart.log_scale
    assert chart.series[0].name == "Sales"
    assert [point.x for point in chart.series[0].points] == _YEARS
    # full precision: the value is the unrounded calibration read
    assert [point.y for point in chart.series[0].points] == [p.value for p in stage.line_series.points]


def test_cv_result_follows_the_series_risk():
    stage = _stage()
    stage.line_series.risk = SeriesRisk(probability=0.04, needs_llm=False)

    cv = detection_pipeline.cv_result(stage)

    assert cv["needs_llm"] is False and cv["probability"] == 0.04


def test_cv_result_has_no_chart_data_without_points():
    stage = _stage()
    stage.line_series = None

    cv = detection_pipeline.cv_result(stage)

    assert cv == {
        "chart_data": None,
        "needs_llm": True,
        "probability": None,
        "reader": "none",
        "verified": False,
    }


def test_without_a_y_title_the_series_is_called_series():
    stage = _stage()
    stage.ocr.tokens = [token for token in stage.ocr.tokens if token.original_text != "Sales"]
    stage.roles.assignments = [
        a for a in stage.roles.assignments if a.token_id in {t.token_id for t in stage.ocr.tokens}
    ]

    assert detection_pipeline.cv_result(stage)["chart_data"]["series"][0]["name"] == "series"


def test_line_evidence_is_compact_and_rounds_to_a_tenth_of_a_pixel():
    stage = _stage(last_x=370)

    evidence = json.loads(detection_pipeline.format_ocr_output(_result(stage)))

    assert set(evidence) == {"chart_type", "image_size", "y_axis", "x_axis", "other_text", "measured_series"}
    assert evidence["y_axis"]["tick_labels"] == ["0", "50", "100", "150"]
    assert evidence["x_axis"] == {"labels": _YEARS, "numeric": True}
    assert evidence["other_text"] == ["Sales"]
    series = evidence["measured_series"]
    assert series["labels_without_point"] == ["2005"]
    assert series["needs_review"] is True
    # a tenth of a pixel is 0.083 units, so values keep two decimals: 116.6626... shows as 116.66
    shown = dict(series["points"])
    assert shown["2002"] == 116.66
    assert abs(shown["2002"] - stage.line_series.points[1].value) < 0.05


def test_line_charts_without_points_keep_the_full_evidence():
    stage = _stage()
    stage.line_series.points = []

    evidence = json.loads(detection_pipeline.format_ocr_output(_result(stage)))

    assert "ocr_tokens" in evidence and evidence["series_evidence"]["proposed_points"] == []


def _image_set(raw: dict, evidence: str, tmp_path) -> MagicMock:
    image_set = MagicMock(spec=ImageSet)
    image_set.filter_by_type.return_value = ["chart"]
    image_set.get_classification_result.return_value = "line_chart"
    image_set.get_ocrcv_result.return_value = evidence
    image_set.get_image_path.return_value = Path(tmp_path / "chart.png")
    image_set.get_ocrcv_raw.return_value = raw
    return image_set


@pytest.mark.parametrize("needs_llm", [False, True])
def test_the_gate_decides_whether_the_vlm_step_sends_a_request(needs_llm, tmp_path):
    stage = _stage()
    stage.line_series.risk = SeriesRisk(probability=0.07, needs_llm=needs_llm)
    result = _result(stage)
    raw = json.loads(json.dumps(result.to_dict()))  # as the image set stores it
    image_set = _image_set(raw, detection_pipeline.format_ocr_output(result), tmp_path)
    client = MagicMock()
    client.extract.return_value = ({"chart_type": "line"}, {})

    start_vlm(image_set, client, skip_confident=True)

    if needs_llm:
        client.extract.assert_called_once_with(
            Path(tmp_path / "chart.png"), image_set.get_ocrcv_result.return_value, repair=True
        )
    else:
        client.extract.assert_not_called()
        image_set.add_vlm_result.assert_called_once_with(
            "chart", ChartData.model_validate(raw["cv_result"]["chart_data"]).model_dump(exclude_none=True)
        )
        image_set.add_vlm_result_raw.assert_called_once_with(
            "chart", {"source": "cv", "probability": 0.07, "reader": "line_series", "verified": False}
        )


def test_a_doubtful_title_read_gives_no_series_name():
    from sci_fi_parser.object_detection.detection_pipeline import _series_name
    from sci_fi_parser.object_detection.models import (
        OcrBox,
        OcrCvStageResult,
        OcrOutput,
        OcrToken,
        PlotRegion,
        RoleAssignment,
        RoleInferenceResult,
        YCalibrationResult,
    )

    def stage(confidence):
        title = OcrToken(
            token_id="t",
            original_text="Freqncy",
            normalized_text="Freqncy",
            confidence=confidence,
            box=OcrBox(left=5, top=100, right=20, bottom=200),
        )
        return OcrCvStageResult(
            chart_type="line_chart",
            image_width=512,
            image_height=320,
            ocr=OcrOutput(tokens=[title]),
            roles=RoleInferenceResult(
                assignments=[RoleAssignment(token_id="t", role="other", confidence=0.5, reason="")],
                confidence=1.0,
            ),
            calibration=YCalibrationResult(),
            plot_region=PlotRegion(box=OcrBox(left=60, top=60, right=460, bottom=260)),
        )

    assert _series_name(stage(0.99)) == "Freqncy"
    assert _series_name(stage(0.9)) == "series"
