"""Fit the chart-level risk model from Benetech dev charts; no ML library is required.

A chart is FAULTY when its reading is partly wrong anywhere: the orientation came out
wrong, or the calibration is off by at least 1 % of the tick span, or a tick label was
missed, or (a line chart) the measured series is more than 5 % off somewhere. The model
scores ``chart_risk_features`` of a finished analysis — axis signals, series signals and
whole-chart ones (OCR quality, layout, role uncertainty, prior-stage flags) — all truth
free, so it also scores fund charts later.

Some features are the axis and series risk MODELS' own probabilities, and those models
were fitted on this same dev split: training on them in-split would leak, and sound
better than they deploy. ``cross_fit_priors`` therefore replaces them with out-of-fold
predictions — per fold of the same five, each prior model is refitted on the other rows
by its own trainer code, and predicts its held-out rows — so the AUC here is an honest
number for the way the flag deploys (at deployment the priors are full-dev fits, slightly
stronger than the cross-fit ones this chart model was trained on; the direction favours
deployment, but the margin is the leak this scheme removes).

The stages come from the bench-axes pipeline run with a cached OCR out dir (a copy of the
baseline ``paddle_cache``, so no OCR engine is ever built; a cache miss raises instead of
running on GPU). Labels are re-scored with the current code, and the ``--rows`` file keeps
them, so a rerun trains without re-running the CV stages. The dev split only: 5-fold
cross-validated AUC on it, one L2-penalised logistic fit over it at the end. The flag
routes faulty charts to the add-only VLM repair harness: one wasted repair call is cheap,
bad data shipped is not, so the operating point takes the largest recall that keeps
precision at a floor (``--floor``, default 0.5), with the curve at other floors printed.
The Benetech test split is left out entirely: nothing here reads it, and holding it out
costs an honest number now.

The output is the same JSON the other risk models load: standardised features, weights,
intercept and threshold, written next to them (``chart_risk_model.json``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

FOLDS = 5
CALIBRATION_ERROR = 0.01  # mean tick value error as a share of the tick span that fails
SERIES_MAX_ERROR = 0.05  # a line series this far off the truth anywhere fails
PRECISIONS = (0.4, 0.5, 0.6, 0.7, 0.9)  # the floors the curve is reported at
PENALTY_SCAN = (3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
# Features of prior dev-fitted models; cross-fitted before the chart model trains on them.
PRIOR_FEATURES = (
    "axis_risk_probability",
    "axis_risk_needs_review",
    "line_series_risk",
    "line_series_needs_llm",
    "series_axis_risk",
)

_engine: Any = None  # the OCR helper of one worker process, reading cached pickles


def chart_is_faulty(record: dict[str, Any]) -> bool:
    """Whether this chart's whole reading is partly wrong, from a bench-axes record.

    Truth-based, for training only: wrong orientation, calibration off by
    ``CALIBRATION_ERROR`` of the tick span or more, any tick label missed (
    ``both_tolerant`` false), or a line series more than ``SERIES_MAX_ERROR`` off anywhere.
    Fields a record does not carry (``series_max_error`` of a chart without points, or a
    ``calibration_error`` that was never measured) do not fail the chart.
    """

    error = record.get("calibration_error")
    series_error = record.get("series_max_error")
    return bool(
        not record.get("orientation_ok", True)
        or (error is not None and error >= CALIBRATION_ERROR)
        or not record.get("both_tolerant", False)
        or (
            record.get("chart_type") == "line"
            and series_error is not None
            and series_error > SERIES_MAX_ERROR
        )
    )


def load_rows(path: Path) -> list[dict[str, Any]]:
    """The featurized dev charts: chart, axis and series features and their labels."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = payload["rows"]
    assert rows, "no rows in the file"
    for key in ("features", "axis_features"):
        _assert_consistent(rows, key)
    _assert_consistent([row for row in rows if row["series_features"]], "series_features")
    return rows


def _assert_consistent(rows: list[dict[str, Any]], key: str) -> None:
    names = sorted(rows[0][key])
    assert len(names) == len(rows[0][key]), f"{key} names are not unique"
    for row in rows:
        assert sorted(row[key]) == names and all(
            name in row[key] and np.isfinite(row[key][name]) for name in names
        ), f"{key} of {row['stem']} do not match the others"


def feature_names(rows: list[dict[str, Any]], key: str = "features") -> list[str]:
    return sorted(rows[0][key])


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([[row["features"][name] for name in names] for row in rows], dtype=float)


def fit(features: np.ndarray, wrong: np.ndarray, penalty: float) -> dict[str, Any]:
    """L2-penalised logistic regression by Newton steps on standardised features.

    The same model family ``train_axis_risk`` fits, with the strength of the ridge
    ``penalty``: the chart vector is wide (about a hundred signals for a few hundred
    charts), so its ridge runs stronger than the axis model's.
    """

    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    weights = np.zeros(design.shape[1])
    ridge = np.eye(design.shape[1]) * penalty
    ridge[0, 0] = 0.0
    for _ in range(50):
        probability = 1.0 / (1.0 + np.exp(-design @ weights))
        curvature = (design.T * (probability * (1 - probability))) @ design + ridge
        step = np.linalg.solve(curvature, design.T @ (probability - wrong) + ridge @ weights)
        weights -= step
        if np.abs(step).max() < 1e-6:
            break
    return {"mean": mean, "scale": scale, "intercept": weights[0], "weights": weights[1:]}


def predict(model: dict[str, Any], features: np.ndarray) -> np.ndarray:
    logits = model["intercept"] + ((features - model["mean"]) / model["scale"]) @ model["weights"]
    return np.asarray(1.0 / (1.0 + np.exp(-logits)))


def cross_validated(features: np.ndarray, wrong: np.ndarray, penalty: float) -> np.ndarray:
    """Out-of-fold scores of every chart, by five folds of the dev split."""

    fold = np.arange(len(wrong)) % FOLDS
    scores = np.empty(len(wrong))
    for held_out in range(FOLDS):
        keep = fold != held_out
        scores[~keep] = predict(fit(features[keep], wrong[keep], penalty), features[~keep])
    return scores


def auc(scores: np.ndarray, wrong: np.ndarray) -> float:
    positive, negative = scores[wrong == 1], scores[wrong == 0]
    return float(np.mean((positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)))


def recall_at_precision(scores: np.ndarray, wrong: np.ndarray, precision: float) -> tuple[float, float]:
    """The largest recall of any flagging rule that keeps precision ``precision``.

    Charts are flagged in score order; precision is the share of flagged charts that are
    truly faulty, recall the share of faulty charts flagged. Both are reported from the
    same prefix: the one that catches the most faulty charts, earliest on ties (the same
    charts the cutoff of ``operating_threshold`` flags).
    """

    order = np.argsort(-scores)
    faults = np.cumsum(wrong[order])
    counts = np.arange(1, len(wrong) + 1)
    good = np.flatnonzero(faults / np.maximum(counts, 1) >= precision)
    if good.size == 0:
        return 0.0, 0.0
    best = good[np.argmax(faults[good])]
    return float(faults[best] / max(wrong.sum(), 1)), float(faults[best] / counts[best])


def operating_threshold(scores: np.ndarray, wrong: np.ndarray, precision: float) -> float:
    """The score cutoff of ``recall_at_precision``: risky charts score at or above it."""

    order = np.argsort(-scores)
    faults = np.cumsum(wrong[order])
    counts = np.arange(1, len(wrong) + 1)
    precise = np.flatnonzero(faults / np.maximum(counts, 1) >= precision)
    if precise.size == 0:
        return 1.0  # no rule reaches the precision; nothing is flagged
    reach = counts[precise][np.argmax(faults[precise])]
    return float(scores[order][reach - 1])


def operating_point(scores: np.ndarray, wrong: np.ndarray, floor: float) -> dict[str, Any]:
    """The routing point: the largest recall that keeps precision at ``floor``.

    The flag sends charts to an add-only repair (a wasted call is cheap, shipped bad data
    is not), so recall is maximised subject to the precision floor; on ties the cutoff
    takes the earliest prefix, the fewest calls that catch as much.
    """

    recall, precision = recall_at_precision(scores, wrong, floor)
    threshold = operating_threshold(scores, wrong, floor)
    return {
        "floor": floor,
        "threshold": threshold,
        "recall": recall,
        "precision": precision,
        "flag_share": float((scores >= threshold).mean()),
    }


def report(scores: np.ndarray, wrong: np.ndarray, penalty: float) -> dict[str, Any]:
    """Print and return the headline numbers of one cross-validated fit."""

    print(
        f"penalty {penalty:g}: {len(wrong)} charts, {wrong.mean():.1%} faulty, AUC {auc(scores, wrong):.3f}"
    )
    numbers: dict[str, Any] = {"penalty": penalty, "charts": int(len(wrong)), "faulty": int(wrong.sum())}
    for precision in PRECISIONS:
        recall, reached = recall_at_precision(scores, wrong, precision)
        threshold = operating_threshold(scores, wrong, precision)
        flagged = float((scores >= threshold).mean())
        print(
            f"  floor {precision:.0%}: recall {recall:.1%}, precision {reached:.1%},"
            f" cutoff {threshold:.3f}, {flagged:.1%} flagged"
        )
        numbers[f"recall_at_{precision}"] = recall
        numbers[f"precision_at_{precision}"] = reached
        numbers[f"threshold_at_{precision}"] = threshold
        numbers[f"flag_share_at_{precision}"] = flagged
    return numbers


def _deployed_priors() -> tuple[float, float]:
    """The thresholds the packaged axis and series models flag at, from their weights."""

    from sci_fi_parser.object_detection.computer_vision.risk import (
        _MODEL_FILE,
        SERIES_MODEL_FILE,
        load_risk_model,
    )

    models = [load_risk_model(name) for name in (_MODEL_FILE, SERIES_MODEL_FILE)]
    assert all(model is not None and "threshold" in model for model in models), (
        "the packaged axis and series risk models and their thresholds are needed to"
        " cross-fit the prior features as they deploy"
    )
    return float(models[0]["threshold"]), float(models[1]["threshold"])  # type: ignore[index]


def cross_fit_priors(
    rows: list[dict[str, Any]], thresholds: tuple[float, float] | None = None
) -> list[dict[str, Any]]:
    """Rows like these, but the prior-model features are out-of-fold predictions.

    Per fold of the same five the chart model folds by, the axis risk model is refitted on
    the other rows' ``axis_features`` by ``train_axis_risk``'s own code (label
    ``both_tolerant``) and predicts its held-out rows; the series risk model likewise on
    the rows with series features and a label (``series_ok_5``). Each chart's prior
    features are then its fold-held-out probabilities and flags, with the two models'
    packaged thresholds setting the flag semantics deployed. A chart whose truth a prior
    model never carries (no series features) keeps the zeros the live stage reports.
    """

    from sci_fi_parser.benchmark import train_axis_risk

    axis_threshold, series_threshold = thresholds if thresholds is not None else _deployed_priors()
    axis_names = feature_names(rows, "axis_features")
    axis_features = np.array([[row["axis_features"][name] for name in axis_names] for row in rows])
    series_flags = [row["series_features"] is not None and row["series_ok"] is not None for row in rows]
    series_rows = [index for index, flag in enumerate(series_flags) if flag]
    series_names = sorted(rows[series_rows[0]]["series_features"]) if series_rows else []
    series_features = (
        np.array([[rows[index]["series_features"][name] for name in series_names] for index in series_rows])
        if series_rows
        else np.zeros((0, 0))
    )
    fold = np.arange(len(rows)) % FOLDS
    axis_probability = np.zeros(len(rows))
    series_probability = {index: 0.0 for index in series_rows}
    for held_out in range(FOLDS):
        keep = fold != held_out
        axis_train = keep
        if axis_train.any():
            model = train_axis_risk.fit(
                axis_features[axis_train],
                np.array([float(not rows[index]["axis_ok"]) for index in np.flatnonzero(axis_train)]),
            )
            held = [index for index in np.flatnonzero(~keep)]
            axis_probability[held] = train_axis_risk.predict(
                model,
                axis_features[~keep],  # type: ignore[arg-type]
            )
        series_fold = np.array([fold[index] for index in series_rows])
        series_train = series_fold != held_out
        if series_rows and series_train.any():
            wrong = np.array([float(not rows[index]["series_ok"]) for index in series_rows])
            model = train_axis_risk.fit(series_features[series_train], wrong[series_train])
            for position in np.flatnonzero(~series_train):
                series_probability[series_rows[position]] = float(
                    train_axis_risk.predict(model, series_features[position : position + 1])[0]
                )

    cross_fit_rows = []
    for index, row in enumerate(rows):
        has_series = index in series_probability
        probability = series_probability.get(index, 0.0)
        features = dict(row["features"])
        features["axis_risk_probability"] = float(axis_probability[index])
        features["axis_risk_needs_review"] = float(axis_probability[index] >= axis_threshold)
        features["line_series_risk"] = probability
        features["line_series_needs_llm"] = float(has_series and probability >= series_threshold)
        if has_series:
            features["series_axis_risk"] = float(axis_probability[index])
        cross_fit_rows.append(row | {"features": features})
    return cross_fit_rows


def featurize(data: Path, out_dir: Path, cache: Path, jobs: int, threads: int) -> list[dict[str, Any]]:
    """Run the dev charts through the pipeline with cached OCR; keep features and labels.

    The OCR cache is copied out of ``cache`` into ``out_dir/paddle_cache`` first: with every
    prediction cached, no OCR engine is ever built, and a miss raises instead of quietly
    training on the GPU.
    """

    from sci_fi_parser.benchmark import axes

    out_dir.mkdir(parents=True, exist_ok=True)
    local = out_dir / "paddle_cache"
    if not local.exists():
        shutil.copytree(cache, local)
    charts = axes.load_charts(data, "dev")
    if not charts:
        raise ValueError(f"no extracted Benetech charts under {data}")
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(local, threads)) as pool:
        rows = list(pool.map(_extract_chart, charts, chunksize=4))
    return rows


def _init_worker(cache: Path, threads: int) -> None:
    """Give one worker the cached paddle stand-in, and refuse to build a real one."""

    global _engine
    from sci_fi_parser.benchmark import axes
    from sci_fi_parser.object_detection import ocr as ocr_module

    def refused(**settings: Any) -> Any:
        raise RuntimeError("no cached OCR for this image; copy bench-axes' paddle_cache into the out dir")

    axes._REAL_PADDLE = refused  # a miss builds a real engine on the GPU: never here
    ocr_module.PaddleOCR = lambda **settings: axes._CachedPaddle(cache, threads, **settings)
    _engine = ocr_module.Ocr()


def _extract_chart(chart: Any) -> dict[str, Any]:
    """One dev chart's features and labels (current code, truth-scoring the fresh record)."""

    import cv2

    from sci_fi_parser.benchmark import axes
    from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
    from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
    from sci_fi_parser.object_detection.computer_vision.risk import chart_risk_features

    image = cv2.imread(str(chart.image_path))
    if image is None:
        raise ValueError(f"could not read image: {chart.image_path}")
    assert _engine is not None
    _engine.read_image(image)
    ocr = _engine.run_ocr()
    chart_type = axes.CHART_TYPES[chart.chart_type]
    bars = detect_bars(image) if chart_type == "bar_chart" else []
    stage = analyze_ocr_cv(image, ocr, chart_type, bars)
    record = axes.score_chart(chart, stage)
    return {
        "stem": chart.stem,
        "chart_type": record["chart_type"],
        "faulty": chart_is_faulty(record),
        # the truth each prior model trains on, and its own feature blocks, for cross-fitting
        "axis_ok": record["both_tolerant"],
        "series_ok": record.get("series_ok_5"),
        "axis_features": record["risk_features"],
        "series_features": record.get("series_risk_features"),
        "features": chart_risk_features(stage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("train_data/benetech_raw/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/chart_risk/run"))
    parser.add_argument("--cache", type=Path, default=Path("reports/detector/step0/baseline/paddle_cache"))
    parser.add_argument(
        "--out", type=Path, default=Path("src/sci_fi_parser/object_detection/chart_risk_model.json")
    )
    parser.add_argument("--rows", type=Path, help="override where the featurized rows live")
    parser.add_argument("--jobs", type=int, default=8, help="featurizer worker processes")
    parser.add_argument("--threads", type=int, default=2, help="idle OCR threads per worker")
    parser.add_argument(
        "--floor", type=float, default=0.5, help="precision floor kept at the operating point"
    )
    parser.add_argument("--penalty", type=float, help="L2 strength; default: the best of the scan")
    parser.add_argument("--refresh", action="store_true", help="re-featurize even if rows exist")
    args = parser.parse_args()

    rows_path = args.rows or (args.out_dir / "chart_rows_dev.json")
    if args.refresh or not rows_path.exists():
        rows = featurize(args.data, args.out_dir, args.cache, args.jobs, args.threads)
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    rows = load_rows(rows_path)
    leaky_features = feature_matrix(rows, feature_names(rows))  # priors as the stage saw them
    wrong = np.array([row["faulty"] for row in rows], dtype=float)
    cross_fit = cross_fit_priors(rows)
    names = feature_names(cross_fit)
    features = feature_matrix(cross_fit, names)
    (args.out_dir / "chart_rows_dev_crossfit.json").write_text(
        json.dumps({"rows": cross_fit}, indent=1), encoding="utf-8"
    )

    penalties = (args.penalty,) if args.penalty else PENALTY_SCAN
    results: dict[float, dict[str, Any]] = {}
    leaky: dict[float, float] = {}
    for penalty in penalties:
        scores = cross_validated(features, wrong, penalty)
        results[penalty] = report(scores, wrong, penalty)
        results[penalty]["auc"] = auc(scores, wrong)
        leaky[penalty] = auc(cross_validated(leaky_features, wrong, penalty), wrong)
    best_penalty = max(penalties, key=lambda penalty: results[penalty]["auc"])
    held = cross_validated(features, wrong, best_penalty)
    chosen = report(held, wrong, best_penalty)  # the scan's winner, printed again
    chosen["auc"] = results[best_penalty]["auc"]
    # the leak this trainer removes: the same rows, prior features from full-dev fits
    chosen["auc_leaky_priors"] = max(leaky.values())
    print(
        f"in-split priors (the leak): AUC {chosen['auc_leaky_priors']:.3f} at their own best penalty,"
        f" honest cross-fit ones {chosen['auc']:.3f} at penalty {best_penalty:g}"
    )
    floor = args.floor
    chosen.update({f"deploy_{key}": value for key, value in operating_point(held, wrong, floor).items()})
    threshold = chosen["deploy_threshold"]
    print(
        f"operating point: recall {chosen['deploy_recall']:.1%} at precision"
        f" {chosen['deploy_precision']:.1%}, threshold {threshold:.3f}"
        f" ({chosen['deploy_flag_share']:.1%} of charts flagged)"
    )

    model = fit(features, wrong, best_penalty)
    payload = {
        "features": names,
        "mean": model["mean"].tolist(),
        "scale": model["scale"].tolist(),
        "intercept": float(model["intercept"]),
        "weights": model["weights"].tolist(),
        "threshold": threshold,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"model: {len(names)} features, penalty {best_penalty:g}, written to {args.out}")
    ranked = sorted(zip(np.abs(model["weights"]), names, strict=True), reverse=True)
    print("largest weights:", [(name, round(float(weight), 2)) for weight, name in ranked[:10]])

    chosen["rows"] = str(rows_path)
    chosen["crossfit_rows"] = str(args.out_dir / "chart_rows_dev_crossfit.json")
    chosen["scan"] = {
        f"{penalty:g}": results[penalty] | {"auc_leaky": leaky[penalty]} for penalty in penalties
    }
    chosen["threshold_precision"] = floor
    metrics = args.out_dir / "chart_risk_metrics.json"
    metrics.write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    print(f"metrics: {metrics}")


if __name__ == "__main__":
    main()
