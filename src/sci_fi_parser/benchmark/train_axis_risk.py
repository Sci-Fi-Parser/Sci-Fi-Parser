"""Fit a risk model from ``bench-axes`` results; no ML library is required.

``--model axis`` (the default) labels a chart by whether its axes came out wrong;
``--model series`` labels a line chart by whether its measured series is not within 5 %
of the truth everywhere (``series_ok_5`` false). Reports cross-validated numbers for the
training split and plain numbers for any other results file, as the share of wrong
charts caught at each share of charts sent for review. The series model also tables, per
threshold, how many charts its gate accepts and how many of those are right; a chart
with no points has no features, is never accepted and counts as wrong there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FOLDS = 5
PENALTY = 3.0  # L2 strength: the model has about as many weights as failing charts per 3


# model -> (record key of its features, record key that is true when the chart is right)
MODELS = {"axis": ("risk_features", "both_tolerant"), "series": ("series_risk_features", "series_ok_5")}
THRESHOLDS = (0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def load(
    path: Path, names: list[str] | None = None, model: str = "axis"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features (NaN rows where a chart has none) and wrong flags of the charts a model judges."""

    key, right = MODELS[model]
    charts = json.loads(path.read_text(encoding="utf-8"))["charts"]
    if model == "series":
        # the series model judges line charts; bar charts carry series scores but no features
        charts = [
            chart for chart in charts if "series_truth" in chart and chart.get("chart_type", "line") == "line"
        ]
    names = names or sorted(next(chart[key] for chart in charts if chart.get(key)))
    features = np.array(
        [[chart[key][name] if chart.get(key) else np.nan for name in names] for chart in charts], dtype=float
    )
    wrong = np.array([not chart[right] for chart in charts], dtype=float)
    return features, wrong, names


def fit(features: np.ndarray, wrong: np.ndarray) -> dict:
    """L2-penalised logistic regression by Newton steps on standardised features."""

    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    weights = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * PENALTY
    penalty[0, 0] = 0.0
    for _ in range(50):
        probability = 1.0 / (1.0 + np.exp(-design @ weights))
        curvature = (design.T * (probability * (1 - probability))) @ design + penalty
        step = np.linalg.solve(curvature, design.T @ (probability - wrong) + penalty @ weights)
        weights -= step
        if np.abs(step).max() < 1e-6:
            break
    return {"mean": mean, "scale": scale, "intercept": weights[0], "weights": weights[1:]}


def predict(model: dict, features: np.ndarray) -> np.ndarray:
    logits = model["intercept"] + ((features - model["mean"]) / model["scale"]) @ model["weights"]
    return np.asarray(1.0 / (1.0 + np.exp(-logits)))


def cross_validated(features: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """Out-of-fold scores; charts without features score 1."""

    known = ~np.isnan(features).any(axis=1)
    fold = np.arange(len(wrong)) % FOLDS
    scores = np.ones(len(wrong))
    for held_out in range(FOLDS):
        keep = fold != held_out
        train, test = keep & known, ~keep & known
        scores[test] = predict(fit(features[train], wrong[train]), features[test])
    return scores


def report(scores: np.ndarray, wrong: np.ndarray, title: str) -> None:
    order = np.argsort(-scores)
    print(f"{title}: {len(wrong)} charts, {wrong.mean():.1%} wrong, AUC {auc(scores, wrong):.3f}")
    print("  review  caught  clean among the rest")
    for share in (0.1, 0.2, 0.3, 0.4, 0.5):
        count = int(round(share * len(wrong)))
        caught = wrong[order[:count]].sum() / max(wrong.sum(), 1)
        rest = 1 - wrong[order[count:]].mean()
        print(f"  {share:6.0%}  {caught:6.1%}  {rest:6.1%}")


def auc(scores: np.ndarray, wrong: np.ndarray) -> float:
    positive, negative = scores[wrong == 1], scores[wrong == 0]
    return float(np.mean((positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)))


def gate_table(scores: np.ndarray, wrong: np.ndarray, exact_x: np.ndarray) -> None:
    print("  threshold  accepted  ok_5 among accepted  exact_x among accepted")
    for threshold in THRESHOLDS:
        accepted = scores < threshold
        if accepted.any():
            print(
                f"  {threshold:9.2f}  {accepted.mean():8.1%}  {1 - wrong[accepted].mean():19.1%}"
                f"  {exact_x[accepted].mean():22.1%}"
            )


def threshold_for_clean(scores: np.ndarray, wrong: np.ndarray, clean: float) -> float:
    """Accept the lowest scores for as long as the accepted charts stay at least ``clean`` right."""

    order = np.argsort(scores)
    right = np.cumsum(1 - wrong[order]) / np.arange(1, len(wrong) + 1)
    count = max((k for k in range(len(wrong) - 1) if right[k] >= clean), default=0)
    return float((scores[order][count] + scores[order][count + 1]) / 2)


def threshold_for(scores: np.ndarray, review_share: float) -> float:
    return float(np.quantile(scores, 1 - review_share))


def _exact_x(path: Path) -> np.ndarray:
    charts = json.loads(path.read_text(encoding="utf-8"))["charts"]
    return np.array([chart["series_exact_x"] for chart in charts if "series_truth" in chart], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="axis")
    parser.add_argument("--train", type=Path, default=Path("reports/axes/results_dev_detected.json"))
    parser.add_argument("--evaluate", type=Path, default=Path("reports/axes/results_test_detected.json"))
    parser.add_argument("--review-share", type=float, default=0.3, help="axis model: share sent for review")
    parser.add_argument("--clean", type=float, default=0.95, help="series model: share right among accepted")
    parser.add_argument("--out", type=Path, help="write the model here")
    args = parser.parse_args()

    series = args.model == "series"
    features, wrong, names = load(args.train, model=args.model)
    known = ~np.isnan(features).any(axis=1)
    held = cross_validated(features, wrong)
    report(held[known], wrong[known], "cross-validated on the training split")
    if series:
        gate_table(held, wrong, _exact_x(args.train))
    model = fit(features[known], wrong[known])
    if args.evaluate.exists():
        other, other_wrong, _ = load(args.evaluate, names, args.model)
        other_known = ~np.isnan(other).any(axis=1)
        scores = np.ones(len(other_wrong))
        scores[other_known] = predict(model, other[other_known])
        report(scores[other_known], other_wrong[other_known], f"evaluated on {args.evaluate.name}")
        if series:
            gate_table(scores, other_wrong, _exact_x(args.evaluate))
    ranked = sorted(zip(np.abs(model["weights"]), names, model["weights"], strict=True), reverse=True)
    print("largest weights:", [(name, round(float(weight), 2)) for _, name, weight in ranked[:8]])
    if args.out:
        threshold = (
            threshold_for_clean(held, wrong, args.clean) if series else threshold_for(held, args.review_share)
        )
        payload = {
            "features": names,
            "mean": model["mean"].tolist(),
            "scale": model["scale"].tolist(),
            "intercept": float(model["intercept"]),
            "weights": model["weights"].tolist(),
            "threshold": threshold,
        }
        args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
