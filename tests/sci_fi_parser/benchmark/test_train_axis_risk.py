import json

import numpy as np

from sci_fi_parser.benchmark.train_axis_risk import (
    auc,
    cross_validated,
    fit,
    load,
    predict,
    threshold_for_clean,
)


def _data():
    generator = np.random.default_rng(0)
    features = generator.normal(size=(200, 3))
    wrong = (features[:, 0] + generator.normal(scale=0.3, size=200) > 0).astype(float)
    return features, wrong


def test_fit_recovers_the_signal_and_ignores_constant_features():
    features, wrong = _data()
    features[:, 2] = 1.0

    model = fit(features, wrong)

    assert model["weights"][0] > 1.0
    assert model["weights"][2] == 0.0
    assert auc(predict(model, features), wrong) > 0.9


def test_cross_validation_scores_every_chart_out_of_fold():
    features, wrong = _data()

    scores = cross_validated(features, wrong)

    assert scores.shape == wrong.shape
    assert auc(scores, wrong) > 0.85


def test_auc_counts_ties_as_half():
    assert auc(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == 0.5
    assert auc(np.array([0.9, 0.1]), np.array([1.0, 0.0])) == 1.0


def test_charts_without_features_score_one_and_stay_out_of_the_fit():
    features, wrong = _data()
    features[:10] = np.nan

    scores = cross_validated(features, wrong)

    assert (scores[:10] == 1.0).all()
    assert auc(scores[10:], wrong[10:]) > 0.85


def test_series_model_reads_series_features_and_labels_charts_by_series_ok_5(tmp_path):
    charts = [
        {"series_truth": 3, "series_ok_5": True, "series_risk_features": {"a": 1.0}},
        {"series_truth": 3, "series_ok_5": False, "series_risk_features": None},
        {"chart_type": "bar", "series_ok_5": True},
    ]
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"charts": charts}))

    features, wrong, names = load(path, model="series")

    assert names == ["a"] and wrong.tolist() == [0.0, 1.0]
    assert features[0, 0] == 1.0 and np.isnan(features[1, 0])


def test_threshold_accepts_the_largest_set_that_stays_clean():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    wrong = np.array([0, 0, 0, 0, 1, 1], dtype=float)

    threshold = threshold_for_clean(scores, wrong, 0.95)

    assert 0.4 < threshold < 0.5
