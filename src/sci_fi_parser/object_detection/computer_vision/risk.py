"""Predict from a finished analysis whether its axes, or its measured series, are likely to be wrong."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources

import numpy as np

from ..models import AxisRisk, ChartRisk, OcrCvStageResult, SeriesRisk
from .series_points import _labels

_MODEL_FILE = "axis_risk_model.json"
SERIES_MODEL_FILE = "series_risk_model.json"
CHART_MODEL_FILE = "chart_risk_model.json"
_LOW_CONFIDENCE = 0.9


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _bars_without_label(stage: OcrCvStageResult, labels: list) -> float:
    """Share of bars with no label across from them: a label was probably not read."""

    if not stage.initial_elements or stage.value_axis != "y":
        return 0.0
    missing = [
        not any(token.box.left <= bar.box.center_x <= token.box.right for token in labels)
        for bar in stage.initial_elements
    ]
    return float(np.mean(missing))


def axis_risk_features(stage: OcrCvStageResult) -> dict[str, float]:
    """Signals of a doubtful reading, available without any ground truth."""

    assignment = {item.token_id: item for item in stage.roles.assignments}
    tokens = stage.ocr.tokens
    ticks = [token for token in tokens if assignment[token.token_id].role == "y_tick"]
    labels = [token for token in tokens if assignment[token.token_id].role == "x_label"]
    others = [token for token in tokens if assignment[token.token_id].role == "other"]
    read_ticks = [token for token in ticks if not token.token_id.startswith("inferred")]
    calibration = stage.calibration
    span = max(calibration.pixel_span, 1.0)

    along = "center_x" if stage.value_axis == "y" else "center_y"
    centres = sorted(getattr(token.box, along) for token in labels)
    pitch = float(np.median(np.diff(centres))) if len(centres) > 1 else 0.0
    extent = [token.box.width if stage.value_axis == "y" else token.box.height for token in labels]
    pitches = np.diff(centres) if len(centres) > 2 else np.array([1.0])
    height = float(np.median([token.box.height for token in labels])) if labels else 0.0
    band_bottom = max((token.box.bottom for token in labels), default=0.0)
    band_top = min((token.box.top for token in labels), default=0.0)
    near_band = [
        token
        for token in others
        if token.box.top < band_bottom + 2 * height and token.box.bottom > band_top - 2 * height
    ]
    text = "".join(token.normalized_text for token in labels)
    median_length = float(np.median([len(token.normalized_text) for token in labels])) if labels else 0.0
    tick_axis = "center_y" if stage.value_axis == "y" else "center_x"
    tick_centres = sorted(getattr(token.box, tick_axis) for token in read_ticks)
    tick_pitches = np.diff(tick_centres) if len(tick_centres) > 2 else np.array([1.0])
    elements = len(stage.initial_elements)
    numeric = [token.parsed_number is not None for token in labels]

    return {
        "calibration_failed": float(not calibration.succeeded),
        "calibration_confidence": calibration.confidence,
        "fit_residual": (calibration.residual_pixel_mae or 0.0) / span,
        "fit_outliers": float(len(calibration.outliers)),
        "tick_marks_found": float(calibration.tick_offset_pixels != 0.0),
        "ticks": math.log1p(len(ticks)),
        "ticks_inferred": float(len(ticks) - len(read_ticks)),
        "tick_confidence_min": min((token.confidence for token in read_ticks), default=0.0),
        "tick_confidence_mean": _mean([token.confidence for token in read_ticks]),
        "labels": math.log1p(len(labels)),
        "label_confidence_min": min((token.confidence for token in labels), default=0.0),
        "label_confidence_mean": _mean([token.confidence for token in labels]),
        "labels_numeric": _mean([float(item) for item in numeric]),
        "labels_tall": _mean([float(token.box.height > token.box.width) for token in labels]),
        "labels_diagonal": _mean([float(token.text_height is not None) for token in labels]),
        "labels_wrapped": float(
            sum(assignment[token.token_id].reason.startswith("wrapped") for token in labels)
        ),
        "label_crowding": float(np.median(extent)) / pitch if extent and pitch > 0 else 0.0,
        "label_pitch_spread": float(np.std(pitches)) / max(float(np.mean(pitches)), 1.0),
        "label_gap": float(pitches.max()) / max(pitch, 1.0),
        "label_overflow": max(extent, default=0.0) / max(pitch, 1.0),
        "label_stub": _mean([float(len(token.normalized_text) < 0.4 * median_length) for token in labels]),
        "bars_without_label": _bars_without_label(stage, labels),
        "tick_gap": float(tick_pitches.max()) / max(float(np.median(tick_pitches)), 1.0),
        "low_confidence_labels": _mean([float(token.confidence < _LOW_CONFIDENCE) for token in labels]),
        "label_symbols": 1.0 - sum(c.isalnum() or c.isspace() for c in text) / max(len(text), 1),
        "text_near_labels": math.log1p(len(near_band)),
        "bars_minus_labels": math.log1p(abs(elements - len(labels))) if elements else 0.0,
        "roles_confidence": stage.roles.confidence,
        "roles_margin": stage.roles.winner_runner_up_margin or 0.0,
        "no_label_band": float(stage.roles.selected_x_candidate_id is None),
        "horizontal_chart": float(stage.value_axis == "x"),
        "line_chart": float(stage.chart_type == "line_chart"),
        "image_height": math.log(max(stage.image_height, 1)),
    }


@lru_cache(maxsize=4)
def load_risk_model(name: str = _MODEL_FILE) -> dict | None:
    """The packaged weights of ``name``, or None before a model has been trained."""

    path = resources.files("sci_fi_parser.object_detection").joinpath(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _probability(features: dict[str, float], model: dict) -> float:
    row = np.array([features[name] for name in model["features"]], dtype=float)
    scaled = (row - np.array(model["mean"])) / np.array(model["scale"])
    logit = float(model["intercept"] + scaled @ np.array(model["weights"]))
    return 1.0 / (1.0 + math.exp(-logit))


def score_axis_risk(stage: OcrCvStageResult, model: dict) -> AxisRisk:
    """Probability that at least one axis of this chart is wrong, by a logistic model."""

    probability = _probability(axis_risk_features(stage), model)
    return AxisRisk(probability=probability, needs_review=probability >= model["threshold"])


def score_series_risk(stage: OcrCvStageResult, model: dict) -> SeriesRisk:
    """Probability that the measured series is not within 5 % of the truth everywhere, by a logistic model."""

    probability = _probability(series_risk_features(stage), model)
    return SeriesRisk(probability=probability, needs_llm=probability >= model["threshold"])


def _chart_series_features(stage: OcrCvStageResult) -> dict[str, float]:
    """The series signals a traced series carries, under a ``series_`` prefix.

    Empty unless a line series was traced with points: a chart without them (every bar
    chart, an empty plot) reports the block as zeros, with
    ``series_features_present`` saying so.
    """

    series = stage.line_series
    if series is None or not series.points:
        return {}
    return {f"series_{name}": value for name, value in series_risk_features(stage).items()}


# Share of a plot's edges pinned only by the weakest sources (see PlotRegion.edge_sources).
_WEAK_EDGE_SOURCES = ("tick", "cv")


def _chart_generic_features(stage: OcrCvStageResult) -> dict[str, float]:
    """Whole-chart signals: OCR quality, layout, role candidates and prior-stage flags.

    Everything here is truth-free, cheap and available for any analysed chart, bar or
    line (pie charts abstain from roles, so they never reach this code).
    """

    tokens = stage.ocr.tokens
    heights = [token.box.height for token in tokens]

    def token_share(flags: list[bool]) -> float:
        return _mean([float(flag) for flag in flags])

    bars = stage.labelled_bars
    plot = stage.plot_region
    pairs = stage.roles.pair_diagnostics

    def series_feature(name: str) -> float:
        return _mean([float(one.diagnostics.get(name, 0.0)) for one in stage.series])

    return {
        "ocr_tokens": math.log1p(len(tokens)),
        "ocr_confidence_min": min((token.confidence for token in tokens), default=0.0),
        "ocr_confidence_mean": _mean([token.confidence for token in tokens]),
        "ocr_low_confidence": token_share([token.confidence < _LOW_CONFIDENCE for token in tokens]),
        "ocr_numeric": token_share([token.parsed_number is not None for token in tokens]),
        "ocr_tall": token_share([token.text_height is not None for token in tokens]),
        "ocr_rotated_pass": token_share([token.polygon is not None for token in tokens]),
        "ocr_height_spread": float(np.std(heights)) / max(float(np.mean(heights)), 1.0) if heights else 0.0,
        "ocr_tiny": token_share([token.box.height < _TINY_TOKEN_HEIGHT for token in tokens]),
        "chart_image_width": math.log(max(stage.image_width, 1)),
        "chart_elements": math.log1p(len(stage.initial_elements)),
        "plot_present": float(plot is not None),
        "plot_confidence": plot.confidence if plot is not None else 0.0,
        "plot_edges_weak": _mean(
            [float(source in _WEAK_EDGE_SOURCES) for source in (plot.edge_sources.values() if plot else [])]
        ),
        "roles_abstained": float(stage.roles.abstention_reason is not None),
        "x_abstained": float(stage.roles.x_abstention_reason is not None),
        "y_abstained": float(stage.roles.y_abstention_reason is not None),
        "y_candidates": math.log1p(len(stage.roles.y_candidates)),
        "x_candidates": math.log1p(len(stage.roles.x_candidates)),
        "pairs_rejected": _mean([float(not pair.accepted) for pair in pairs]),
        "label_calibration_failed": float(not stage.label_calibration.succeeded),
        "label_calibration_confidence": stage.label_calibration.confidence,
        "axis_risk_probability": stage.axis_risk.probability if stage.axis_risk else 0.0,
        "axis_risk_needs_review": float(bool(stage.axis_risk and stage.axis_risk.needs_review)),
        "printed_values": float(bars is not None),
        "printed_values_verified": float(bool(bars and bars.verified)),
        "printed_values_agreement": bars.agreement if bars is not None else 0.0,
        "series_multi": math.log1p(len(stage.series)),
        "series_ends_printed": _mean([float(one.end_label is not None) for one in stage.series]),
        "series_ends_unpaired": series_feature("end_labels_unpaired"),
        "line_series_risk": stage.line_series.risk.probability
        if stage.line_series is not None and stage.line_series.risk
        else 0.0,
        "line_series_needs_llm": _line_series_needs_llm(stage),
    }


def _line_series_needs_llm(stage: OcrCvStageResult) -> float:
    series = stage.line_series
    return float(bool(series is not None and series.risk and series.risk.needs_llm))


# Below this many pixels of text height a token is tiny: often a misread or printer's noise.
_TINY_TOKEN_HEIGHT = 8.0

# The names ``series_risk_features`` returns, so every chart's feature vector has the same
# keys: charts without a traced series report the whole block as zeros. Tests assert this
# list matches ``series_risk_features`` exactly, so a change there shows up here.
_SERIES_FEATURE_NAMES = (
    "labels",
    "points_share",
    "labels_without_point",
    "two_sided",
    "one_sided",
    "column_clean",
    "sides_disagree",
    "residual_median",
    "residual_max",
    "evidence_share",
    "evidence_used",
    "offset_spread",
    "tick_offset",
    "trace_coverage",
    "trace_pieces",
    "trace_confidence",
    "trace_unread",
    "reconstruction_mean",
    "reconstruction_max",
    "reconstruction_mean_px",
    "off_trace_max",
    "local_slope_max",
    "data_range_px",
    "data_range_share",
    "steepest_segment",
    "plot_confidence",
    "calibration_confidence",
    "fit_residual",
    "points_outside_limits",
    "axis_risk",
    "text_rotated",
)


def chart_risk_features(stage: OcrCvStageResult) -> dict[str, float]:
    """Signals that this chart's reading may be partly wrong, available without ground truth.

    The axis and series signals of the two aspect models, plus whole-chart ones (OCR
    quality and coverage, layout, the roles' uncertainty and the prior stages' flags).
    Series signals are an empty block of zeros on charts without a traced series, with
    ``series_features_present`` saying so, so every bar or line chart scores. Pie charts
    are outside this model: they have no roles, and ``chart_risk`` stays None on them.
    """

    features = {**axis_risk_features(stage), **_chart_generic_features(stage)}
    series = _chart_series_features(stage)
    features["series_features_present"] = float(bool(series))
    for name in _SERIES_FEATURE_NAMES:
        features[f"series_{name}"] = series.get(f"series_{name}", 0.0)
    return features


def score_chart_risk(stage: OcrCvStageResult, model: dict) -> ChartRisk:
    """Probability that this chart's reading is partly wrong somewhere, by a logistic model."""

    probability = _probability(chart_risk_features(stage), model)
    return ChartRisk(probability=probability, needs_review=probability >= model["threshold"])


# Series signals.
_DISAGREEING_RECONSTRUCTION = 0.1  # mean share of the data range the points miss the trace by
_UNREAD_TRACE = 0.1  # share of the plot's width the trace runs on past the first or last point
_DISAGREEING_SIDES = 1 / 3  # share of points whose two sides disagree before it is worth saying
_NAMES_SHOWN = 4
_LOCAL = 4.0  # columns either side of a point that give its local slope and trace height


def series_view(stage: OcrCvStageResult) -> dict:
    """What the series reading knows, without truth: labels, points and how they were read."""

    series = stage.line_series
    assert series is not None and stage.series_trace is not None and stage.plot_region is not None
    labels = _labels(stage.ocr, stage.roles)
    points = sorted(series.points, key=lambda point: point.pixel_x)
    read = {point.x for point in points}
    return {
        "series": series,
        "trace": stage.series_trace,
        "box": stage.plot_region.box,
        "labels": [label.text for label in labels],
        "points": points,
        "missing": [label.text for label in labels if label.text not in read],
        "interior": {label.text for label in labels[1:-1]},
    }


def series_risk_features(stage: OcrCvStageResult) -> dict[str, float]:
    """Signals of a doubtful series reading, available without any ground truth."""

    view = series_view(stage)
    series, trace, box, points = view["series"], view["trace"], view["box"], view["points"]
    count = max(len(points), 1)

    def share(method: str, test=lambda point: True) -> float:
        return float(sum(point.method == method and test(point) for point in points) / count)

    residuals = [point.residual for point in points]
    xs = np.array([point.pixel_x for point in points])
    ys = np.array([point.pixel_y for point in points])
    width, height = max(box.width, 1.0), max(box.height, 1.0)
    range_px = float(np.ptp(ys)) if len(ys) else 0.0
    columns = np.array(sorted(int(column) for column in trace.y_by_column), dtype=float)
    traced = np.array([trace.y_by_column[str(int(column))] for column in columns])
    inside = (columns >= xs.min()) & (columns <= xs.max()) if len(xs) else np.zeros(len(columns), dtype=bool)
    distance = np.abs(traced[inside] - np.interp(columns[inside], xs, ys)) if inside.any() else np.zeros(1)
    steps = np.abs(np.diff(ys)) / np.maximum(np.diff(xs), 1.0) if len(xs) > 1 else np.zeros(1)
    near = [np.abs(columns - x) <= _LOCAL for x in xs]
    off_trace = [abs(float(traced[mask].mean()) - y) for mask, y in zip(near, ys, strict=True) if mask.any()]
    slopes = [abs(float(np.polyfit(columns[mask], traced[mask], 1)[0])) for mask in near if mask.sum() > 2]
    limits = stage.calibration.extrapolation_limits
    outside = (
        float(np.mean((ys < limits.pixel_y_min) | (ys > limits.pixel_y_max))) if limits and len(ys) else 0.0
    )
    beyond = (
        (max(0.0, xs.min() - trace.x_start) + max(0.0, trace.x_end - xs.max())) / width if len(xs) else 0.0
    )
    diagnostics = series.diagnostics
    return {
        "labels": math.log1p(len(view["labels"])),
        "points_share": len(points) / max(len(view["labels"]), 1),
        "labels_without_point": math.log1p(len(view["missing"])),
        "two_sided": share("two_sided"),
        "one_sided": share("one_sided"),
        "column_clean": share("column", lambda point: point.residual == 0.0),
        "sides_disagree": share("column", lambda point: point.residual > 0.0),
        "residual_median": float(np.median(residuals)) if residuals else 0.0,
        "residual_max": max(residuals, default=0.0),
        "evidence_share": diagnostics.get("evidence_share", 0.0),
        "evidence_used": diagnostics.get("evidence_used", 0.0),
        "offset_spread": diagnostics.get("offset_spread", 0.0),
        "tick_offset": abs(diagnostics.get("tick_offset", 0.0)),
        "trace_coverage": (trace.x_end - trace.x_start) / width,
        "trace_pieces": math.log1p(trace.pieces),
        "trace_confidence": trace.confidence,
        "trace_unread": beyond,
        "reconstruction_mean": float(distance.mean()) / max(range_px, 1.0),
        "reconstruction_max": float(distance.max()) / max(range_px, 1.0),
        "reconstruction_mean_px": float(distance.mean()),
        "off_trace_max": max(off_trace, default=0.0) / max(range_px, 1.0),
        "local_slope_max": math.log1p(max(slopes, default=0.0)),
        "data_range_px": math.log1p(range_px),
        "data_range_share": range_px / height,
        "steepest_segment": math.log1p(float(steps.max())),
        "plot_confidence": stage.plot_region.confidence if stage.plot_region else 0.0,
        "calibration_confidence": stage.calibration.confidence,
        "fit_residual": (stage.calibration.residual_pixel_mae or 0.0)
        / max(stage.calibration.pixel_span, 1.0),
        "points_outside_limits": outside,
        "axis_risk": stage.axis_risk.probability if stage.axis_risk else 0.0,
        "text_rotated": _mean([float(token.text_height is not None) for token in stage.ocr.tokens]),
    }


def _quoted(names: list[str]) -> str:
    shown = ", ".join(f'"{name}"' for name in names[:_NAMES_SHOWN])
    return shown + (f" and {len(names) - _NAMES_SHOWN} more" if len(names) > _NAMES_SHOWN else "")


def series_doubts(stage: OcrCvStageResult) -> list[str]:
    """Short plain sentences naming what makes the measured series doubtful, from the risk signals."""

    view = series_view(stage)
    features = series_risk_features(stage)
    points, missing = view["points"], view["missing"]
    doubts = []
    if missing:
        doubts.append(
            f"No point was read for {len(missing)} of {len(view['labels'])} labels: {_quoted(missing)}."
        )
    one_sided = [point.x for point in points if point.method == "one_sided" and point.x in view["interior"]]
    if one_sided:
        doubts.append(f"The line was followed from one side only at {_quoted(one_sided)}.")
    disagree = [point.x for point in points if point.method == "column" and point.residual > 0.0]
    if disagree and features["sides_disagree"] > _DISAGREEING_SIDES:
        doubts.append(
            f"The two sides of the line disagree at {_quoted(disagree)}, so those values are rough."
        )
    if features["reconstruction_mean"] > _DISAGREEING_RECONSTRUCTION:
        doubts.append("The drawn line has structure between the labels that the points do not follow.")
    if features["trace_unread"] > _UNREAD_TRACE:
        doubts.append("The drawn line continues beyond the first or last point.")
    if stage.axis_risk and stage.axis_risk.needs_review:
        doubts.append("The axes may be misread: check the tick labels against the image.")
    return doubts
