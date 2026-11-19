"""Robust axis calibration, linear or log, with explicit abstention diagnostics."""

from __future__ import annotations

import math

import numpy as np

from ..models import (
    AxisScale,
    CalibrationLabel,
    ExtrapolationLimits,
    LeaveOneOutDiagnostic,
    OcrOutput,
    OcrToken,
    ParsedNumber,
    RoleInferenceResult,
    YCalibrationResult,
)
from ..normalization import parse_numeric_token

# Fewer labels fit a line in log space by chance; a narrower range looks linear either way.
_MIN_LOG_LABELS = 3
_MIN_LOG_RATIO = 5.0
# Below this share of numbers a label row is text with some digits in it, such as "Q1".
_MIN_NUMERIC_LABEL_SHARE = 0.8

_LineFit = tuple[int, float, np.ndarray]


def _fit(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def could_be_log(values: np.ndarray) -> bool:
    """Whether labels are enough to tell a log scale, ignoring the non-positive ones."""

    positive = values[values > 0]
    return len(positive) >= _MIN_LOG_LABELS and positive.max() >= _MIN_LOG_RATIO * positive.min()


def _fitted(value: float, scale: AxisScale) -> float:
    """A label value in the space where the axis is a straight line."""

    if scale == "linear":
        return value
    return math.log10(value) if value > 0 else -math.inf


def _labels(token_ids, values, pixel_by_id, scale, slope: float, intercept: float) -> list[CalibrationLabel]:
    result = []
    for token_id, text in token_ids:
        value = values[token_id].value
        pixel = pixel_by_id[token_id]
        residual_value = _fitted(value, scale) - (slope * pixel + intercept)
        residual_pixels = residual_value / abs(slope) if slope else math.inf
        result.append(
            CalibrationLabel(
                token_id=token_id,
                text=text,
                value=value,
                pixel_y=pixel,
                residual_value=residual_value,
                residual_pixels=residual_pixels,
            )
        )
    return result


def _best_line(
    pixels: np.ndarray, fitted: np.ndarray, threshold_pixels: float, decreasing: bool
) -> _LineFit | None:
    """The line through two labels that most others agree with, as (inliers, residual, mask)."""

    usable = np.flatnonzero(np.isfinite(fitted))
    models: list[_LineFit] = []
    for position, first in enumerate(usable):
        for second in usable[position + 1 :]:
            if pixels[first] == pixels[second] or fitted[first] == fitted[second]:
                continue
            slope = float((fitted[second] - fitted[first]) / (pixels[second] - pixels[first]))
            if decreasing and slope >= 0:
                continue
            intercept = float(fitted[first] - slope * pixels[first])
            residual_pixels = np.abs(fitted - (slope * pixels + intercept)) / abs(slope)
            inliers = residual_pixels <= threshold_pixels
            models.append((int(np.sum(inliers)), float(np.mean(residual_pixels[inliers])), inliers))
    return max(models, key=lambda model: (model[0], -model[1])) if models else None


def _prefers_log(linear: _LineFit | None, log: _LineFit | None) -> bool:
    """Whether log space explains the labels clearly better; a tie stays linear."""

    if log is None:
        return False
    if linear is None or log[0] > linear[0]:
        return True
    return log[0] == linear[0] and log[1] < 0.5 * linear[1]


def calibrate_y_axis(
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    image_height: int,
) -> YCalibrationResult:
    """Fit the value scale along pixel_y from the selected y-label column."""

    selected = next(
        (
            candidate
            for candidate in roles.y_candidates
            if candidate.candidate_id == roles.selected_y_candidate_id
        ),
        None,
    )
    if selected is None:
        return YCalibrationResult(failure_reason=roles.abstention_reason or "no selected y-label column")

    token_by_id = {token.token_id: token for token in ocr.tokens}
    tokens = [token_by_id[token_id] for token_id in selected.token_ids if token_id in selected.parsed_values]
    return _calibrate(
        tokens,
        selected.parsed_values,
        lambda token: token.box.center_y,
        [token.box.height for token in tokens],
        image_height,
        axis_name="y",
        decreasing=True,
    )


def calibrate_label_axis(
    ocr: OcrOutput,
    roles: RoleInferenceResult,
    image_width: int,
) -> YCalibrationResult:
    """Fit the scale along pixel_x from the selected label band, when its labels are numbers.

    Unlike a value column this may run either way. The range is that of all the labels:
    unevenly spaced years on equal-width bars fit no scale, or leave some off it, but
    are still where the axis starts and ends.
    """

    selected = next(
        (
            candidate
            for candidate in roles.x_candidates
            if candidate.candidate_id == roles.selected_x_candidate_id
        ),
        None,
    )
    if selected is None:
        return YCalibrationResult(
            value_axis="x", failure_reason=roles.x_abstention_reason or "no selected x-label band"
        )

    token_by_id = {token.token_id: token for token in ocr.tokens}
    band = [token_by_id[token_id] for token_id in selected.token_ids]
    parsed = {
        token.token_id: number
        for token in band
        if (number := parse_numeric_token(token.normalized_text, cautious_corrections=True)) is not None
    }
    if len(parsed) < 2 or len(parsed) < _MIN_NUMERIC_LABEL_SHARE * len(band):
        return YCalibrationResult(value_axis="x", failure_reason="x labels are not numeric")

    tokens = [token for token in band if token.token_id in parsed]
    calibration = _calibrate(
        tokens,
        parsed,
        lambda token: token.box.center_x,
        [token.text_height or min(token.box.width, token.box.height) for token in tokens],
        image_width,
        axis_name="x",
        decreasing=False,
    )
    values = [number.value for number in parsed.values()]
    return calibration.model_copy(
        update={
            "value_axis": "x",
            "visible_labeled_range": (min(values), max(values)),
        }
    )


def _calibrate(
    tokens: list[OcrToken],
    parsed_values: dict[str, ParsedNumber],
    pixel_of,
    line_heights: list[float],
    image_extent: int,
    *,
    axis_name: str,
    decreasing: bool,
) -> YCalibrationResult:
    """Fit one axis from its numeric labels, whichever of a linear or log scale explains them."""

    if len(tokens) < 2:
        return YCalibrationResult(failure_reason=f"at least two numeric {axis_name} labels are required")
    ids = [token.token_id for token in tokens]
    xs = np.asarray([pixel_of(token) for token in tokens], dtype=float)
    values = np.asarray([parsed_values[token_id].value for token_id in ids], dtype=float)
    if len(set(xs.tolist())) < 2 or len(set(values.tolist())) < 2:
        return YCalibrationResult(
            failure_reason=f"{axis_name} labels do not contain two distinct positions and values"
        )

    threshold_pixels = max(2.0, float(np.median(line_heights)) * 0.75, image_extent * 0.015)
    linear = _best_line(xs, values, threshold_pixels, decreasing)
    log_fitted = np.asarray([_fitted(value, "log") for value in values.tolist()])
    log = _best_line(xs, log_fitted, threshold_pixels, decreasing) if could_be_log(values) else None
    scale: AxisScale = "log" if _prefers_log(linear, log) else "linear"
    best = log if scale == "log" else linear
    if best is None:
        return YCalibrationResult(
            inlier_threshold_pixels=threshold_pixels,
            failure_reason=f"all {axis_name}-label pairs imply a non-negative slope",
        )
    fitted = log_fitted if scale == "log" else values
    inlier_mask = best[2]
    minimum_inliers = 2 if len(ids) <= 3 else math.ceil(len(ids) * 0.67)
    if int(np.sum(inlier_mask)) < minimum_inliers:
        return YCalibrationResult(
            inlier_threshold_pixels=threshold_pixels,
            failure_reason="numeric labels disagree materially with a linear scale",
        )
    if len(ids) == 3 and int(np.sum(inlier_mask)) == 2:
        inlier_confidence = [
            token.confidence for token, keep in zip(tokens, inlier_mask, strict=True) if keep
        ]
        outlier_confidence = next(
            token.confidence for token, keep in zip(tokens, inlier_mask, strict=True) if not keep
        )
        if outlier_confidence >= min(inlier_confidence) - 0.10:
            return YCalibrationResult(
                inlier_threshold_pixels=threshold_pixels,
                failure_reason="three high-confidence labels do not agree on a linear scale",
            )

    slope, intercept = _fit(xs[inlier_mask], fitted[inlier_mask])
    if decreasing and slope >= 0:
        return YCalibrationResult(
            inlier_threshold_pixels=threshold_pixels,
            failure_reason="fitted calibration has a non-negative slope",
        )
    residual_values = fitted - (slope * xs + intercept)
    residual_pixels = residual_values / abs(slope)
    inlier_ids = [
        (token.token_id, token.original_text) for token, keep in zip(tokens, inlier_mask, strict=True) if keep
    ]
    outlier_ids = [
        (token.token_id, token.original_text)
        for token, keep in zip(tokens, inlier_mask, strict=True)
        if not keep
    ]
    pixel_by_id = dict(zip(ids, xs.tolist(), strict=True))

    leave_one_out = []
    for index, token_id in enumerate(ids):
        keep = (np.arange(len(ids)) != index) & np.isfinite(fitted)
        if int(np.sum(keep)) < 2 or len(set(xs[keep].tolist())) < 2:
            leave_one_out.append(LeaveOneOutDiagnostic(token_id=token_id, fit_available=False))
            continue
        loo_slope, loo_intercept = _fit(xs[keep], fitted[keep])
        predicted = loo_slope * xs[index] + loo_intercept
        residual = fitted[index] - predicted
        leave_one_out.append(
            LeaveOneOutDiagnostic(
                token_id=token_id,
                fit_available=True,
                predicted_value=float(predicted),
                residual_value=float(residual),
                residual_pixels=float(residual / abs(loo_slope)) if loo_slope else None,
            )
        )

    inlier_xs = xs[inlier_mask]
    inlier_values = values[inlier_mask]
    pixel_span = float(np.ptp(inlier_xs))
    pixel_min = max(0.0, float(np.min(inlier_xs) - 0.25 * pixel_span))
    pixel_max = min(float(image_extent), float(np.max(inlier_xs) + 0.25 * pixel_span))
    inlier_residual_pixels = np.abs(residual_pixels[inlier_mask])
    residual_score = math.exp(-float(np.mean(inlier_residual_pixels)) / max(threshold_pixels, 1.0))
    ordered_values = inlier_values[np.argsort(inlier_xs)]
    steps = np.diff(ordered_values)
    monotonicity = (
        float(max(np.mean(steps < 0), 0.0 if decreasing else np.mean(steps > 0))) if steps.size else 0.0
    )
    confidence = (
        0.25 * min(1.0, len(inlier_ids) / 5.0)
        + 0.30 * min(1.0, pixel_span / max(image_extent * 0.35, 1.0))
        + 0.25 * monotonicity
        + 0.20 * residual_score
    )
    calibration = YCalibrationResult(
        succeeded=True,
        scale=scale,
        slope=slope,
        intercept=intercept,
        inliers=_labels(inlier_ids, parsed_values, pixel_by_id, scale, slope, intercept),
        outliers=_labels(outlier_ids, parsed_values, pixel_by_id, scale, slope, intercept),
        visible_labeled_range=(float(np.min(inlier_values)), float(np.max(inlier_values))),
        pixel_span=pixel_span,
        inlier_threshold_pixels=threshold_pixels,
        residual_value_mae=float(np.mean(np.abs(residual_values[inlier_mask]))),
        residual_pixel_mae=float(np.mean(inlier_residual_pixels)),
        residual_pixel_max=float(np.max(inlier_residual_pixels)),
        leave_one_out=leave_one_out,
        confidence=max(0.0, min(1.0, confidence)),
    )
    value_at_min, value_at_max = calibration.value_at(pixel_min), calibration.value_at(pixel_max)
    assert value_at_min is not None and value_at_max is not None
    return calibration.model_copy(
        update={
            "extrapolation_limits": ExtrapolationLimits(
                pixel_y_min=pixel_min,
                pixel_y_max=pixel_max,
                value_at_pixel_y_min=value_at_min,
                value_at_pixel_y_max=value_at_max,
            )
        }
    )
