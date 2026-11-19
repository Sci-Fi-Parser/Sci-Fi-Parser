"""Tests of the chart risk trainer: labels, rows, cross-fit priors, fits, operating point."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sci_fi_parser.benchmark import train_axis_risk
from sci_fi_parser.benchmark.train_chart_risk import (
    PRIOR_FEATURES,
    auc,
    chart_is_faulty,
    cross_fit_priors,
    cross_validated,
    feature_names,
    fit,
    load_rows,
    operating_point,
    operating_threshold,
    predict,
    recall_at_precision,
)


def _data():
    generator = np.random.default_rng(1)
    features = generator.normal(size=(300, 4))
    wrong = (features[:, 0] + generator.normal(scale=0.4, size=300) > 0).astype(float)
    return features, wrong


def _row(index: int) -> dict:
    series = index % 3 == 0  # a line chart every third row; the rest are bars
    return {
        "stem": f"chart{index:02d}",
        "chart_type": "line" if series else "vertical_bar",
        "faulty": bool(index % 4 == 0),
        "axis_ok": bool(index % 2 == 0),
        "series_ok": bool(index % 4 < 2) if series else None,
        "axis_features": {"i": float(index)},
        "series_features": {"s": float(index)} if series else None,
        "features": {
            "axis_risk_probability": 0.9,  # the in-split look cross-fitting must replace
            "axis_risk_needs_review": 0.0,
            "line_series_risk": 0.9,
            "line_series_needs_llm": 0.0,
            "series_axis_risk": 0.9 if series else 0.0,
            "other": float(index),
        },
    }


def _rows(count: int = 12) -> list[dict]:
    return [_row(index) for index in range(count)]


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


def test_load_rows_keeps_every_block_and_sorts_names(tmp_path):
    rows = _rows()[:10]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    loaded = load_rows(path)

    assert [row["stem"] for row in loaded] == [row["stem"] for row in rows]
    assert feature_names(loaded, "axis_features") == ["i"]
    assert feature_names(loaded, "features") == sorted(rows[0]["features"])


def test_load_rows_rejects_charts_whose_features_differ(tmp_path):
    rows = _rows()
    rows[3]["axis_features"] = {"a": 1.0}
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


def test_cross_fit_priors_hold_out_each_fold(monkeypatch):
    """Each chart's prior is predicted by a model fitted on the OTHER folds only."""

    def stub_fit(features, wrong):  # the fold every model trained on, as its intercept
        return {"intercept": float(features[:, 0].max())}

    def stub_predict(model, features):
        return np.full(len(features), model["intercept"])

    monkeypatch.setattr(train_axis_risk, "fit", stub_fit)
    monkeypatch.setattr(train_axis_risk, "predict", stub_predict)

    rows = cross_fit_priors(_rows(), thresholds=(5.5, 2.5))

    for index, row in enumerate(rows):
        expected = float(max(j for j in range(12) if j % 5 != index % 5))
        assert row["features"]["axis_risk_probability"] == expected
        assert row["features"]["axis_risk_needs_review"] == float(expected >= 5.5)
    # the last chart's own fold never fits it: a leak would have read 11
    assert rows[11]["features"]["axis_risk_probability"] == 10.0


def test_cross_fit_priors_score_series_rows_and_leave_bars_alone(monkeypatch):
    def stub_fit(features, wrong):
        return {"intercept": float(features[:, 0].max())}

    def stub_predict(model, features):
        return np.full(len(features), model["intercept"])

    monkeypatch.setattr(train_axis_risk, "fit", stub_fit)
    monkeypatch.setattr(train_axis_risk, "predict", stub_predict)

    rows = cross_fit_priors(_rows(), thresholds=(5.5, 2.5))

    for index, row in enumerate(rows):
        if index % 3 != 0:  # a bar chart: no series was traced, so no series signal
            assert row["features"]["line_series_risk"] == 0.0
            assert row["features"]["line_series_needs_llm"] == 0.0
            assert row["features"]["series_axis_risk"] == 0.0
            continue
        others = [j for j in range(12) if j % 3 == 0 and j % 5 != index % 5]
        expected = float(max(others))
        assert row["features"]["line_series_risk"] == expected
        assert row["features"]["line_series_needs_llm"] == float(expected >= 2.5)
        assert row["features"]["series_axis_risk"] == row["features"]["axis_risk_probability"]
    # nothing else moved, and the input rows were not disturbed
    assert rows[2]["features"]["other"] == 2.0
    assert rows[2]["features"] != _rows()[2]["features"]  # priors replaced, the rest kept
    for original, row in zip(_rows(), rows, strict=True):
        assert original["features"]["other"] == row["features"]["other"]
        assert original["axis_features"] == row["axis_features"]


def test_cross_fit_priors_only_touch_the_prior_features(monkeypatch):
    monkeypatch.setattr(train_axis_risk, "fit", lambda features, wrong: {"intercept": 0.0})
    monkeypatch.setattr(train_axis_risk, "predict", lambda model, features: np.zeros(len(features)))

    rows = cross_fit_priors(_rows(), thresholds=(0.5, 0.5))

    assert {name for name in rows[0]["features"]} == {name for name in _rows()[0]["features"]}
    for row in rows:
        assert row["features"]["other"] == float(int(row["stem"].removeprefix("chart")))
        assert set(PRIOR_FEATURES) <= set(row["features"])


def test_cross_fit_priors_with_the_real_trainers_recover_a_signal():
    """The priors train badly when folded, but still follow their own truth."""
    generator = np.random.default_rng(2)
    rows = []
    for index in range(150):
        wrong = bool(generator.random() < 0.5)
        rows.append(
            _row(index)
            | {
                "axis_ok": not wrong,
                "axis_features": {
                    "noise": float(generator.normal()),
                    "signal": 1.0 if wrong else -1.0,
                },
            }
        )

    cross_fit = cross_fit_priors(rows, thresholds=(0.5, 0.5))

    priors = np.array([row["features"]["axis_risk_probability"] for row in cross_fit])
    flags = np.array([float(not row["axis_ok"]) for row in rows])
    assert (priors >= 0.0).all() and (priors <= 1.0).all()
    assert auc(priors, flags) > 0.8  # out of fold, the prior still sees its truth coming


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


def test_operating_point_routes_at_the_precision_floor():
    scores = np.array([0.9, 0.8, 0.7, 0.5])
    wrong = np.array([1, 1, 0, 1], dtype=float)

    at_half = operating_point(scores, wrong, 0.5)
    assert at_half == {
        "floor": 0.5,
        "threshold": 0.5,  # flagging everything is what it takes to catch all three
        "recall": 1.0,
        "precision": 0.75,
        "flag_share": 1.0,
    }

    unreachable = operating_point(scores, wrong, 1.01)  # beyond one: flag nothing
    assert unreachable["threshold"] == 1.0 and unreachable["recall"] == 0.0
    assert unreachable["flag_share"] == 0.0

    at_ninety = operating_point(scores, wrong, 0.9)  # both wrong leaders alone keep one
    assert at_ninety["threshold"] == 0.8 and at_ninety["precision"] == 1.0
    assert at_ninety["recall"] == 2 / 3 and at_ninety["flag_share"] == 0.5
