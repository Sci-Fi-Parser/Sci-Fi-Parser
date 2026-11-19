"""Tests of the chart risk trainer: labels, rows, fits and the operating point."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sci_fi_parser.benchmark.train_chart_risk import (
    auc,
    chart_is_faulty,
    cross_validated,
    feature_matrix,
    fit,
    load_rows,
    operating_threshold,
    predict,
    recall_at_precision,
)


def _data():
    generator = np.random.default_rng(1)
    features = generator.normal(size=(300, 4))
    wrong = (features[:, 0] + generator.normal(scale=0.4, size=300) > 0).astype(float)
    return features, wrong


def test_faulty_is_the_whole_chart_truth_covered():
    ok = {
        "orientation_ok": True,
        "calibration_error": 0.001,
        "both_tolerant": True,
        "chart_type": "line",
        "series_max_error": 0.01,
    }
    assert not chart_is_faulty(ok)

    assert chart_is_faulty({"orientation_ok": False, "both_tolerant": True})
    assert chart_is_faulty({"orientation_ok": True, "calibration_error": 0.01, "both_tolerant": True})
    assert not chart_is_faulty({"orientation_ok": True, "calibration_error": 0.0099, "both_tolerant": True})
    assert chart_is_faulty({"orientation_ok": True, "calibration_error": None, "both_tolerant": False})
    assert chart_is_faulty(
        {"orientation_ok": True, "both_tolerant": True, "chart_type": "line", "series_max_error": 0.051}
    )
    # a line chart without a measured series, and a bar chart, never fail on the series clause
    assert not chart_is_faulty(
        {"orientation_ok": True, "both_tolerant": True, "chart_type": "line", "series_max_error": None}
    )
    assert not chart_is_faulty(
        {"orientation_ok": True, "both_tolerant": True, "chart_type": "vertical_bar", "series_max_error": 0.9}
    )


def test_load_rows_keeps_every_chart_and_sorts_names(tmp_path):
    rows = [
        {"stem": "a", "chart_type": "line", "faulty": True, "features": {"b": 1.0, "a": 2.0}},
        {"stem": "b", "chart_type": "line", "faulty": False, "features": {"a": 0.0, "b": 0.5}},
    ]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    loaded = load_rows(path)

    assert [row["stem"] for row in loaded] == ["a", "b"]
    assert feature_matrix(loaded, ["a", "b"]).tolist() == [[2.0, 1.0], [0.0, 0.5]]


def test_load_rows_rejects_charts_whose_features_differ(tmp_path):
    rows = [
        {"stem": "a", "features": {"a": 1.0}},
        {"stem": "b", "features": {"a": 1.0, "b": 0.0}},
    ]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    with pytest.raises(AssertionError):
        load_rows(path)


def test_fit_recovers_a_signal_from_wide_features():
    features, wrong = _data()

    model = fit(features, wrong, penalty=6.0)

    assert model["weights"][0] > 0.5
    assert auc(predict(model, features), wrong) > 0.85


def test_cross_validated_scores_every_chart_out_of_fold():
    features, wrong = _data()

    scores = cross_validated(features, wrong, penalty=6.0)

    assert scores.shape == wrong.shape
    assert auc(scores, wrong) > 0.8


def test_recall_at_precision_takes_the_best_prefix():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    wrong = np.array([1, 1, 0, 1], dtype=float)

    recall, precision = recall_at_precision(scores, wrong, 0.9)
    assert (recall, precision) == (2 / 3, 1.0)  # only the first two keep precision at one

    recall, precision = recall_at_precision(scores, wrong, 0.7)
    assert (recall, precision) == (1.0, 0.75)  # all three caught, flagging the clean one too

    recall, precision = recall_at_precision(scores, wrong, 1.01)
    assert (recall, precision) == (0.0, 0.0)  # beyond one: nothing flagged

    scores = np.array([0.9, 0.8, 0.7, 0.5])
    wrong = np.array([0, 0, 1, 1], dtype=float)  # only flagging everything can reach it

    recall, precision = recall_at_precision(scores, wrong, 0.5)
    assert (recall, precision) == (1.0, 0.5)


def test_operating_threshold_flags_that_prefix():
    scores = np.array([0.9, 0.8, 0.7, 0.5])
    wrong = np.array([1, 1, 0, 0], dtype=float)

    assert operating_threshold(scores, wrong, 1.01) == 1.0  # out of reach: flag nothing
    assert operating_threshold(scores, wrong, 1.0) == 0.8  # the two wrong charts, and no more
    assert operating_threshold(scores, wrong, 0.5) == 0.8  # more flags add no caught chart
    flagged = scores >= operating_threshold(scores, wrong, 0.5)
    assert flagged.tolist() == [True, True, False, False]  # recall was already full at two
