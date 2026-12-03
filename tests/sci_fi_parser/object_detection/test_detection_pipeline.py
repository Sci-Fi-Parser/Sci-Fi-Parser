from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sci_fi_parser.object_detection import detection_pipeline
from sci_fi_parser.object_detection.computer_vision.bars import BarCandidate, BoundingBox
from sci_fi_parser.object_detection.normalization import normalize_ocr_output
from sci_fi_parser.schema import ImageSet


def _bar(x: int, y: int, width: int, height: int) -> BarCandidate:
    return BarCandidate(bbox=BoundingBox(x=x, y=y, width=width, height=height))


def _empty_image_record(image_path: Path, chart_type: str = "bar_chart") -> dict:
    record = ImageSet._empty_record(image_path)
    record["classification"]["result"] = chart_type
    return record


def test_match_bars_and_ocr_filters_low_confidence_and_outside_boxes():
    bar = _bar(10, 5, 12, 30)
    ocr_json = {
        "confidence": [0.95, 0.91, 0.5],
        "bbox": [
            [25, 0, 8, 0],
            [18, 0, 12, 0],
            [20, 0, 10, 0],
        ],
    }

    assert detection_pipeline.match_bars_and_ocr([bar], ocr_json) == [
        (
            bar,
            [
                {"left": 8.0, "top": 0.0, "right": 25.0, "bottom": 0.0},
                {"left": 12.0, "top": 0.0, "right": 18.0, "bottom": 0.0},
            ],
        )
    ]


def test_extract_ocr_data_uses_detected_bars_and_ocr_output(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_array = np.zeros((100, 100, 3), dtype=np.uint8)
    bar = _bar(4, 0, 6, 20)
    ocr_output = normalize_ocr_output(["Label 1"], [0.99], [[12, 0, 2, 0]])

    calls: list[object] = []

    class FakeOcr:
        def read_image(self, input_image):
            calls.append(input_image)

        def run_ocr(self):
            return ocr_output

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    monkeypatch.setattr(detection_pipeline, "detect_bars", lambda image: [bar])

    results = detection_pipeline.extract_ocr_data([("chart-1", image_path, "bar_chart")], FakeOcr())

    assert calls == [image_array]
    assert len(results) == 1
    assert results[0].image_name == "chart.png"
    assert results[0].chart_type == "bar_chart"
    assert results[0].element_candidates == [bar]
    assert results[0].ocr_result == ocr_output
    assert results[0].element_ocr_matches == [
        (bar, [{"left": 2.0, "top": 0.0, "right": 12.0, "bottom": 0.0}])
    ]
    assert results[0].stage_result is not None
    assert results[0].to_dict()["stage_result"]["schema_version"] == "ocr-cv-stage-v2"


def test_extract_ocr_data_skips_bar_detection_for_line_charts(monkeypatch, tmp_path):
    image_path = tmp_path / "line.png"
    image_array = np.zeros((100, 100, 3), dtype=np.uint8)
    ocr_output = normalize_ocr_output(["10"], [0.99], [[12, 0, 2, 0]])

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    monkeypatch.setattr(
        detection_pipeline,
        "detect_bars",
        lambda image: (_ for _ in ()).throw(AssertionError("bar detector called for line chart")),
    )
    result = detection_pipeline.extract_ocr_data([("line-1", image_path, "line_chart")], FakeOcr())[0]

    assert result.chart_type == "line_chart"
    assert result.element_candidates == []
    assert result.element_ocr_matches == []
    assert result.stage_result is not None
    assert result.stage_result.chart_type == "line_chart"
    assert result.stage_result.initial_elements == []


@pytest.mark.parametrize("chart_type", ["line_chart", "bar_chart"])
def test_a_chart_without_any_digit_gets_no_cv(monkeypatch, tmp_path, chart_type):
    image_array = np.zeros((60, 200, 3), dtype=np.uint8)
    ocr_output = normalize_ocr_output(["PricewaterhouseCoopers LLP"], [0.95], [[12, 0, 2, 0]])

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    monkeypatch.setattr(
        detection_pipeline,
        "analyze_ocr_cv",
        lambda *args: (_ for _ in ()).throw(AssertionError("CV ran on a non-chart")),
    )
    (result,) = detection_pipeline.extract_ocr_data([("sig", tmp_path / "sig.png", chart_type)], FakeOcr())

    assert result.non_chart
    assert result.stage_result is None
    assert result.to_dict()["cv_result"] is None


def test_a_pie_without_digits_still_gets_cv(monkeypatch, tmp_path):
    image_array = np.zeros((100, 100, 3), dtype=np.uint8)

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return normalize_ocr_output([], [], [])

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    (result,) = detection_pipeline.extract_ocr_data([("pie", tmp_path / "pie.png", "pie_chart")], FakeOcr())

    assert not result.non_chart
    assert result.stage_result is not None


@pytest.mark.parametrize(
    ("scores", "label"),
    [
        ({"signature": 0.08, "logo": 0.01}, "signature"),
        ({"signature": 0.01, "logo": 0.2}, "logo"),
        ({}, "signature"),
    ],
)
def test_start_ocr_relabels_a_non_chart(monkeypatch, tmp_path, scores, label):
    image_set = ImageSet()
    image_set.add("sig", _empty_image_record(tmp_path / "sig.png", "line_chart"))
    image_set.add_classification_raw("sig", {"line_chart": 0.6, **scores})
    result = detection_pipeline.OcrExtractionResult(
        image_name="sig.png",
        chart_type="line_chart",
        element_candidates=[],
        ocr_result=normalize_ocr_output([], [], []),
        element_ocr_matches=[],
        non_chart=True,
    )
    monkeypatch.setattr(detection_pipeline, "extract_ocr_data", lambda paths, ocr, hints: [result])

    detection_pipeline.start_ocr(image_set, object())

    assert image_set.get_classification_result("sig") == label
    assert image_set.filter_by_type(list(detection_pipeline.SUPPORTED_CHARTS)) == []


def test_start_ocr_writes_results_for_each_matching_image(monkeypatch, tmp_path):
    image_set = ImageSet()
    first_path = tmp_path / "chart-1.png"
    second_path = tmp_path / "chart-2.png"
    image_set.add("chart-1", _empty_image_record(first_path))
    image_set.add("chart-2", _empty_image_record(second_path))

    first_result = detection_pipeline.OcrExtractionResult(
        image_name="chart-1.png",
        chart_type="bar_chart",
        element_candidates=["bar-1"],
        ocr_result=normalize_ocr_output(["one"], [0.99], [[12, 0, 2, 0]]),
        element_ocr_matches=[("bar-1", [[12, 0, 2, 0]])],
    )
    second_result = detection_pipeline.OcrExtractionResult(
        image_name="chart-2.png",
        chart_type="bar_chart",
        element_candidates=["bar-2"],
        ocr_result=normalize_ocr_output(["two"], [0.98], [[22, 0, 14, 0]]),
        element_ocr_matches=[("bar-2", [[22, 0, 14, 0]])],
    )

    def fake_extract(image_paths, _, hints):
        assert hints is None  # nothing was passed, and nothing is needed
        assert image_paths == [
            ("chart-1", first_path, "bar_chart"),
            ("chart-2", second_path, "bar_chart"),
        ]
        return [first_result, second_result]

    monkeypatch.setattr(detection_pipeline, "extract_ocr_data", fake_extract)

    calls: list[object] = []

    class FakeOcr:
        def read_image(self, input_image):
            calls.append(input_image)

        def run_ocr(self):
            return []

    detection_pipeline.start_ocr(image_set, FakeOcr())

    first_record = image_set.get("chart-1")
    second_record = image_set.get("chart-2")

    assert first_record["ocrcv"]["raw"] == first_result.to_dict()
    assert second_record["ocrcv"]["raw"] == second_result.to_dict()
    assert first_record["ocrcv"]["result"] == detection_pipeline.format_ocr_output(first_result)
    assert second_record["ocrcv"]["result"] == detection_pipeline.format_ocr_output(second_result)


def test_start_ocr_processes_bar_and_line_charts(monkeypatch, tmp_path):
    image_set = ImageSet()
    for index, chart_type in enumerate(("bar_chart", "line_chart", "line_chart")):
        image_set.add(
            f"chart-{index}",
            _empty_image_record(tmp_path / f"chart-{index}.png", chart_type),
        )

    calls = []

    def fake_extract(image_paths, ocr, hints):
        calls.append((image_paths, ocr))
        return [
            detection_pipeline.OcrExtractionResult(
                image_name=path.name,
                chart_type=chart_type,
                element_candidates=[],
                ocr_result=normalize_ocr_output([], [], []),
                element_ocr_matches=[],
            )
            for _, path, chart_type in image_paths
        ]

    monkeypatch.setattr(detection_pipeline, "extract_ocr_data", fake_extract)

    ocr = object()
    detection_pipeline.start_ocr(image_set, ocr)

    assert [item[0] for item in calls[0][0]] == ["chart-0", "chart-1", "chart-2"]
    assert calls[0][1] is ocr
    assert image_set.get_ocrcv_raw("chart-2")["chart_type"] == "line_chart"


def test_image_set_stores_ocrcv_results(tmp_path):
    image_set = ImageSet()
    image_path = tmp_path / "chart.png"
    image_set.add("chart-1", _empty_image_record(image_path))

    image_set.add_ocrcv_result("chart-1", "ocr text")
    image_set.add_ocrcv_raw("chart-1", {"confidence": [1.0]})

    record = image_set.get("chart-1")
    assert record["ocrcv"]["result"] == "ocr text"
    assert record["ocrcv"]["raw"] == {"confidence": [1.0]}
    assert "chart-1" in repr(image_set)


def _traced_line_stage():
    """A minimal line-chart stage with a value axis, labelled columns, and a trace."""

    from sci_fi_parser.object_detection.computer_vision.series_points import read_line_series
    from sci_fi_parser.object_detection.models import (
        LineTrace,
        OcrBox,
        OcrCvStageResult,
        PlotRegion,
        RoleAssignment,
        RoleInferenceResult,
        YCalibrationResult,
    )

    texts = ["40", "30", "20", "10", "a", "b", "c"]
    boxes = [
        [20, 73, 46, 87],
        [20, 133, 46, 147],
        [20, 193, 46, 207],
        [20, 253, 46, 267],
        [120, 270, 136, 284],
        [220, 270, 236, 284],
        [320, 270, 336, 284],
    ]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = ["y_tick"] * 4 + ["x_label"] * 3
    stage = OcrCvStageResult(
        chart_type="line_chart",
        image_width=512,
        image_height=320,
        ocr=ocr,
        roles=RoleInferenceResult(
            assignments=[
                RoleAssignment(token_id=f"ocr-{index}", role=role, confidence=1.0, reason="")
                for index, role in enumerate(roles)
            ],
            confidence=1.0,
        ),
        calibration=YCalibrationResult(succeeded=True, slope=-0.2, intercept=140.0),
    )
    stage.series_trace = LineTrace(
        y_by_column={str(x): 128.0 for x in range(118, 340, 2)},
        kind_by_column={str(x): "piece" for x in range(118, 340, 2)},
        x_start=118,
        x_end=338,
        pieces=1,
        confidence=1.0,
    )
    region = PlotRegion(box=OcrBox(left=100, top=60, right=360, bottom=260))
    stage.plot_region = region
    stage.line_series = read_line_series(
        np.full((320, 512, 3), 255, np.uint8),
        ocr,
        stage.roles,
        stage.calibration,
        stage.label_calibration,
        region,
        stage.series_trace,
    )
    return stage


def test_a_line_chart_with_a_series_gets_compact_evidence():
    stage = _traced_line_stage()
    result = detection_pipeline.OcrExtractionResult(
        image_name="chart.png",
        chart_type="line_chart",
        element_candidates=[],
        ocr_result=stage.ocr,
        element_ocr_matches=[],
        stage_result=stage,
    )
    evidence = json.loads(detection_pipeline.format_ocr_output(result))
    # the trace is flat at y=128 with value = -0.2 * 128 + 140
    assert [x for x, _ in evidence["measured_series"]["points"]] == ["a", "b", "c"]
    assert [value for _, value in evidence["measured_series"]["points"]] == [pytest.approx(114.4)] * 3
    assert evidence["measured_series"]["needs_review"] is True  # no risk model scored it
    assert evidence["x_axis"] == {"labels": ["a", "b", "c"], "numeric": False}
    assert "series_evidence" not in evidence and "ocr_tokens" not in evidence


def test_series_evidence_is_absent_without_a_trace():
    stage = _traced_line_stage()
    stage.series_trace = None
    result = detection_pipeline.OcrExtractionResult(
        image_name="chart.png",
        chart_type="line_chart",
        element_candidates=[],
        ocr_result=stage.ocr,
        element_ocr_matches=[],
        stage_result=stage,
    )
    evidence = json.loads(detection_pipeline.format_ocr_output(result))
    assert evidence["series_evidence"] is None
    assert "line-series extraction" in evidence["unsupported_scope"]


def _result_for(stage):
    return detection_pipeline.OcrExtractionResult(
        image_name="chart.png",
        chart_type=stage.chart_type,
        element_candidates=[],
        ocr_result=stage.ocr,
        element_ocr_matches=[],
        stage_result=stage,
    )


def _two_series_stage(*, measured_end=17950.0, names=("Fund", "Index"), unpaired=0.0):
    """A line-chart stage with two named series that print their end values."""

    from sci_fi_parser.object_detection.models import LineSeries, SeriesPoint

    stage = _traced_line_stage()
    stage.calibration.visible_labeled_range = (0.0, 20000.0)
    stage.series = [
        LineSeries(
            points=[SeriesPoint(x="a", value=value, pixel_x=10, pixel_y=10, method="two_sided")],
            colour=(10, 60, 120),
            duty=duty,
            name=name,
            end_label=value,
            diagnostics={"end_measured": measured, "end_labels_unpaired": unpaired},
        )
        for name, value, measured, duty in (
            (names[0], 18000.0, measured_end, 1.0),
            (names[1], 14000.0, 14010.0, 0.5),
        )
    ]
    return stage


def test_a_chart_with_several_series_reports_each_by_name():
    stage = _two_series_stage()
    result = detection_pipeline.cv_result(stage)
    assert [series["name"] for series in result["chart_data"]["series"]] == ["Fund", "Index"]
    assert result["chart_data"]["series"][0]["points"] == [{"x": "a", "y": 18000.0}]
    assert result["needs_llm"] is False and result["probability"] is None
    evidence = json.loads(detection_pipeline.format_ocr_output(_result_for(stage)))
    assert evidence["measured_series"][0] == {
        "name": "Fund",
        "drawn": "solid #783c0a",
        "points": [["a", 18000.0]],
        "printed_end_value": 18000.0,
    }
    assert evidence["measured_series"][1]["drawn"].startswith("dotted")
    assert evidence["needs_review"] is False


@pytest.mark.parametrize(
    "changes",
    [{"measured_end": 17000.0}, {"names": ("Fund", None)}, {"unpaired": 1.0}],
    ids=["end disagrees", "unnamed", "an end value without a line"],
)
def test_several_series_need_the_llm_unless_names_and_end_values_check(changes):
    result = detection_pipeline.cv_result(_two_series_stage(**changes))
    assert result["needs_llm"] is True
    assert result["chart_data"]["series"][1]["name"] in ("Index", "series 2")


def test_a_pie_reports_its_printed_shares_as_one_series():
    from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv

    image = np.full((200, 400, 3), 255, np.uint8)
    ocr = normalize_ocr_output(
        ["Stocks 60.0%", "Bonds 40.0%"], [0.99, 0.99], [[220, 40, 330, 56], [220, 70, 330, 86]]
    )
    stage = analyze_ocr_cv(image, ocr, "pie_chart")
    result = detection_pipeline.cv_result(stage)
    assert result["chart_data"] == {
        "chart_type": "pie",
        "log_scale": False,
        "series": [{"name": "share", "points": [{"x": "Stocks", "y": 60.0}, {"x": "Bonds", "y": 40.0}]}],
    }
    assert result["needs_llm"] is False  # no round pie to measure, but the shares add up to 100
    evidence = json.loads(detection_pipeline.format_ocr_output(_result_for(stage)))
    assert evidence["measured_series"]["points"] == [["Stocks", 60.0], ["Bonds", 40.0]]
    assert evidence["measured_series"]["printed_total"] == 100.0


def test_a_bar_chart_that_prints_its_values_reports_them():
    from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv

    image = np.full((220, 640, 3), 255, np.uint8)
    rows = [("Technology", 40.0), ("Financials", 35.0), ("Energy", 25.0)]
    texts = []
    for index, (label, value) in enumerate(rows):
        y = 40 + 50 * index
        image[y - 8 : y + 8, 160 : 160 + int(6 * value)] = (90, 70, 10)
        texts += [
            (label, [20, y - 7, 140, y + 7]),
            (f"{value}%", [170 + int(6 * value), y - 7, 215 + int(6 * value), y + 7]),
        ]
    ocr = normalize_ocr_output([text for text, _ in texts], [0.99] * len(texts), [box for _, box in texts])
    stage = analyze_ocr_cv(image, ocr, "bar_chart")
    result = detection_pipeline.cv_result(stage)
    assert result["chart_data"]["chart_type"] == "horizontal_bar"
    assert result["chart_data"]["series"][0]["points"][0] == {"x": "Technology", "y": 40.0}
    assert result["needs_llm"] is False
    evidence = json.loads(detection_pipeline.format_ocr_output(_result_for(stage)))
    assert evidence["measured_series"]["points"][2] == ["Energy", 25.0]


def test_hints_reach_the_analysis_by_image_id_and_the_evidence(monkeypatch, tmp_path):
    import cv2

    path = tmp_path / "pie.png"
    cv2.imwrite(str(path), np.full((120, 200, 3), 255, np.uint8))

    class _Ocr:
        def read_image(self, image):
            pass

        def run_ocr(self):
            return normalize_ocr_output(
                ["Stocks 60.0%", "Bonds 40.0%"], [0.99, 0.99], [[20, 20, 130, 36], [20, 50, 130, 66]]
            )

    hints = {"chart-1": ["Portfolio composition as of March 31"], "another": ["not this chart's"]}
    (result,) = detection_pipeline.extract_ocr_data([("chart-1", path, "pie_chart")], _Ocr(), hints)
    assert result.stage_result.hints == ["Portfolio composition as of March 31"]
    evidence = json.loads(detection_pipeline.format_ocr_output(result))
    assert evidence["text_around_chart"] == ["Portfolio composition as of March 31"]
    (plain,) = detection_pipeline.extract_ocr_data([("chart-1", path, "pie_chart")], _Ocr())
    assert "text_around_chart" not in json.loads(detection_pipeline.format_ocr_output(plain))


def test_long_hints_are_cut_for_the_model():
    stage = _two_series_stage()
    stage.hints = ["a" * 1000, "b" * 1000, "c" * 1000]
    evidence = json.loads(detection_pipeline.format_ocr_output(_result_for(stage)))
    assert [len(hint) for hint in evidence["text_around_chart"]] == [1000, 500]


def test_extract_ocr_data_routes_table_pages_away_from_chart_reading(monkeypatch, tmp_path):
    image_path = tmp_path / "table.png"
    image_array = np.zeros((100, 100, 3), dtype=np.uint8)
    ocr_output = normalize_ocr_output([], [], [])

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    class FakeDecision:
        is_table = True
        confidence = 0.9
        reasons = ["rules", "row_grid"]

        def to_dict(self):
            return {"is_table": True, "confidence": 0.9, "reasons": ["rules", "row_grid"], "signals": {}}

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    monkeypatch.setattr(
        detection_pipeline, "detect_table_page", lambda image, tokens=None, threshold=0.45: FakeDecision()
    )
    monkeypatch.setattr(
        detection_pipeline,
        "analyze_ocr_cv",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("stage ran for a gated table")),
    )

    result = detection_pipeline.extract_ocr_data([("t-1", image_path, "line_chart")], FakeOcr())[0]

    assert result.stage_result is None
    assert result.chart_risk is None
    assert result.element_candidates == []
    assert result.element_ocr_matches == []
    assert result.table_gate is not None and result.table_gate.is_table
    payload = result.to_dict()
    assert payload["table_gate"]["is_table"] is True
    assert "signals" in payload["table_gate"]
    assert detection_pipeline.format_ocr_output(result) == ""


def test_extract_ocr_data_keeps_chart_reading_when_the_gate_does_not_fire(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_array = np.zeros((100, 100, 3), dtype=np.uint8)
    ocr_output = normalize_ocr_output(["10"], [0.99], [[12, 0, 2, 0]])

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    class FakeDecision:
        is_table = False
        confidence = 0.1
        reasons = []

        def to_dict(self):
            return {"is_table": False, "confidence": 0.1, "reasons": [], "signals": {}}

    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    monkeypatch.setattr(
        detection_pipeline, "detect_table_page", lambda image, tokens=None, threshold=0.45: FakeDecision()
    )

    result = detection_pipeline.extract_ocr_data([("c-1", image_path, "line_chart")], FakeOcr())[0]

    assert result.stage_result is not None
    assert result.table_gate is not None and not result.table_gate.is_table
    assert result.to_dict()["table_gate"]["is_table"] is False


def test_gated_table_row_flows_through_start_ocr_with_empty_format(monkeypatch, tmp_path):
    image_set = ImageSet()
    image_path = tmp_path / "table.png"
    image_array = np.full((100, 100, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(detection_pipeline.cv2, "imread", lambda path: image_array)
    image_set.add("table", _empty_image_record(image_path, "line_chart"))
    ocr_output = normalize_ocr_output([], [], [])

    class FakeOcr:
        def read_image(self, input_image):
            pass

        def run_ocr(self):
            return ocr_output

    class FakeDecision:
        is_table = True
        confidence = 0.9
        reasons = []

        def to_dict(self):
            return {"is_table": True, "confidence": 0.9, "reasons": [], "signals": {}}

    monkeypatch.setattr(
        detection_pipeline, "detect_table_page", lambda image, tokens=None, threshold=0.45: FakeDecision()
    )
    detection_pipeline.start_ocr(image_set, FakeOcr())
    assert image_set.get_ocrcv_result("table") == ""
    raw = image_set.get_ocrcv_raw("table")
    assert raw["table_gate"]["is_table"] is True


@pytest.mark.parametrize(("axis_bars", "expected"), [(10, "vertical_bar"), (2, "horizontal_bar")])
def test_a_checked_printed_value_reading_wins_unless_the_axis_found_more_bars(axis_bars, expected):
    from sci_fi_parser.object_detection.models import (
        LabelledBar,
        LabelledBars,
        OcrCvStageResult,
        RoleInferenceResult,
        ValueBar,
        ValueBars,
        YCalibrationResult,
    )

    stage = OcrCvStageResult(
        chart_type="bar_chart",
        image_width=300,
        image_height=200,
        ocr=normalize_ocr_output([], [], []),
        roles=RoleInferenceResult(assignments=[], confidence=1.0),
        calibration=YCalibrationResult(succeeded=True, slope=-1.0, intercept=100.0),
    )
    stage.value_bars = ValueBars(
        bars=[
            ValueBar(label=str(k), position=None, value=1.0, pixel_x=10.0 * k, pixel_top=50.0)
            for k in range(axis_bars)
        ],
        dense=False,
        baseline_pixel=100.0,
    )
    stage.labelled_bars = LabelledBars(
        bars=[LabelledBar(label="a", value=1.0, length=10.0), LabelledBar(label="b", value=2.0, length=20.0)],
        agreement=1.0,
        verified=True,
    )

    assert detection_pipeline.cv_result(stage)["chart_data"]["chart_type"] == expected
