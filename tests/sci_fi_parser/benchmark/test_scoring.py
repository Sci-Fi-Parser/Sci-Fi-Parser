from __future__ import annotations

import json
from pathlib import Path

import pytest

from sci_fi_parser.benchmark.dataset import Sample, load_samples
from sci_fi_parser.benchmark.scoring import breakdowns, score_chart, summarize
from sci_fi_parser.vlm.vlm_schema import ChartData, Series


def _sample(series: list[dict], metadata: dict | None = None) -> Sample:
    return Sample(
        image_path=Path("chart.png"),
        chart_type="grouped_bar",
        series=[Series.model_validate(s) for s in series],
        data_range=(0.0, 200.0),
        metadata=metadata or {},
    )


def _pred(series: list[dict]) -> ChartData:
    return ChartData(chart_type="grouped_bar", log_scale=False, series=series)


def test_matching_ignores_case_and_whitespace_but_not_series_when_multi_series():
    sample = _sample(
        [
            {"name": "A", "points": [{"x": "Q1", "y": 10.0}]},
            {"name": "B", "points": [{"x": "Q1", "y": 20.0}]},
        ]
    )
    pred = _pred(
        [
            {"name": " a ", "points": [{"x": "q1", "y": 14.0}]},
            {"name": "C", "points": [{"x": "Q1", "y": 20.0}]},
        ]
    )

    score = score_chart(sample, pred)

    assert [p.pred for p in score.points] == [14.0, None]
    assert score.errors_pct == [pytest.approx(2.0)]
    assert (score.matched, score.missed, score.extra) == (1, 1, 1)


def test_single_series_names_are_ignored_and_integer_floats_match_labels():
    sample = _sample([{"name": "Revenue", "points": [{"x": "2018", "y": 100.0}]}])
    pred = _pred([{"name": "series", "points": [{"x": 2018.0, "y": 100.0}]}])

    score = score_chart(sample, pred)

    assert score.matched == 1
    assert score.errors_pct == [0.0]


def test_missing_prediction_counts_every_point_as_missed():
    sample = _sample([{"name": "A", "points": [{"x": "Q1", "y": 10.0}]}], {"preset": "simple"})

    score = score_chart(sample, None)
    summary = summarize([score])

    assert score.type_pred is None
    assert summary["no_prediction"] == 1
    assert summary["recall"] == 0.0
    assert summary["precision"] is None
    assert summary["mean_pct"] is None
    assert summary["type_accuracy"] == 0.0
    assert breakdowns([score], ("preset", "density")) == {"preset": {"simple": summary}}


def test_load_benetech_samples_skips_nonfinite_values_and_missing_images(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"")
    annotation = {
        "chart-type": "vertical_bar",
        "data-series": [{"x": "x1", "y": 2.0}, {"x": "x2", "y": "nan"}],
    }
    (tmp_path / "annotations" / "a.json").write_text(json.dumps(annotation), encoding="utf-8")
    (tmp_path / "annotations" / "no_image.json").write_text(json.dumps(annotation), encoding="utf-8")

    (sample,) = load_samples(tmp_path, "benetech")

    assert sample.image_path.name == "a.jpg"
    assert sample.chart_type == "vertical_bar"
    assert [(p.x, p.y) for p in sample.series[0].points] == [("x1", 2.0)]
    assert sample.metadata["skipped_nonfinite_y"] == 1


def test_series_summary_counts_exact_charts_and_errors():
    from sci_fi_parser.benchmark.axes import _series_summary

    exact = {
        "series_truth": 2, "series_pred": 2, "series_matched": 2, "series_tick_ok": 2,
        "series_errors": [0.01, 0.03], "series_errors_raw": [0.02, 0.04],
        "series_bias_px": [-0.5], "series_bias_px_raw": [-1.0],
        "series_max_error": 0.03, "series_max_error_raw": 0.04,
        "series_exact_x": True, "series_ok_5": True, "series_needs_llm": False,
    }  # fmt: skip
    extra = {
        **exact,
        "series_pred": 3,
        "series_max_error": 0.01,
        "series_exact_x": False,
        "series_ok_5": False,
    }
    rejected = {**exact, "series_needs_llm": True}
    summary = _series_summary([exact, extra])
    assert summary["gate_accepted"] == 1.0
    assert summary["gate_ok_5"] == 0.5
    assert summary["gate_exact_x"] == 0.5
    assert _series_summary([rejected])["gate_accepted"] == 0.0
    assert _series_summary([rejected])["gate_ok_5"] is None
    assert summary["series_exact_x"] == 0.5
    assert summary["series_ok_5"] == 0.5
    assert summary["series_ok_2"] == 0.0
    assert summary["series_precision"] == 4 / 5
    assert summary["tick_x_ok"] == 1.0
