"""Composition of OCR normalization evidence, role inference, and calibration."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from .computer_vision.bars import detect_bars
from .computer_vision.calibration import calibrate_y_axis
from .computer_vision.roles import infer_axis_roles
from .models import (
    AxisCandidate,
    CalibrationLabel,
    ChartType,
    ElementEvidence,
    ExtrapolationLimits,
    OcrBox,
    OcrCvStageResult,
    OcrOutput,
    RoleInferenceResult,
    ValueAxis,
    YCalibrationResult,
)

# Orientation selection for bar charts: keep the upright frame unless the rotated one
# is clearly better. Tuned on Benetech extracted charts.
_ROTATION_MARGIN = 0.05
_RESCUE_CONFIDENCE = 0.8


def _serialize_elements(initial_elements: Sequence) -> list[ElementEvidence]:
    evidence = []
    for index, element in enumerate(initial_elements):
        box = element.bbox if hasattr(element, "bbox") else element
        evidence.append(
            ElementEvidence(
                element_id=f"bar-{index}",
                kind="bar",
                box=OcrBox(
                    left=float(box.x),
                    top=float(box.y),
                    right=float(box.right),
                    bottom=float(box.bottom),
                ),
            )
        )
    return evidence


# A horizontal-bar chart is analysed in a rotated frame where its value axis is a
# vertical column with values growing upwards: X' = H - y, Y' = W - x.


def _rotate_box(box: OcrBox, width: int, height: int) -> OcrBox:
    return OcrBox(
        left=height - box.bottom, top=width - box.right, right=height - box.top, bottom=width - box.left
    )


def _unrotate_box(box: OcrBox, width: int, height: int) -> OcrBox:
    return OcrBox(
        left=width - box.bottom, top=height - box.right, right=width - box.top, bottom=height - box.left
    )


def _rotate_image(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.swapaxes(image[::-1, ::-1], 0, 1))


def _rotate_ocr(ocr: OcrOutput, width: int, height: int) -> OcrOutput:
    tokens = [token.model_copy(update={"box": _rotate_box(token.box, width, height)}) for token in ocr.tokens]
    return ocr.model_copy(update={"tokens": tokens})


def _unrotate_roles(roles: RoleInferenceResult, width: int, height: int) -> RoleInferenceResult:
    def unrotate(candidates: list[AxisCandidate]) -> list[AxisCandidate]:
        return [
            candidate.model_copy(update={"bounds": _unrotate_box(candidate.bounds, width, height)})
            for candidate in candidates
        ]

    return roles.model_copy(
        update={"y_candidates": unrotate(roles.y_candidates), "x_candidates": unrotate(roles.x_candidates)}
    )


def _unrotate_calibration(calibration: YCalibrationResult, width: int) -> YCalibrationResult:
    """Express a rotated-frame fit, value = s * Y' + c with Y' = W - x, along the image x axis."""

    if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
        return calibration.model_copy(update={"value_axis": "x"})
    slope, intercept = calibration.slope, calibration.intercept

    def unrotate(labels: list[CalibrationLabel]) -> list[CalibrationLabel]:
        return [label.model_copy(update={"pixel_y": width - label.pixel_y}) for label in labels]

    limits = calibration.extrapolation_limits
    if limits is not None:
        limits = ExtrapolationLimits(
            pixel_y_min=width - limits.pixel_y_max,
            pixel_y_max=width - limits.pixel_y_min,
            value_at_pixel_y_min=limits.value_at_pixel_y_max,
            value_at_pixel_y_max=limits.value_at_pixel_y_min,
        )
    return calibration.model_copy(
        update={
            "value_axis": "x",
            "slope": -slope,
            "intercept": slope * width + intercept,
            "inliers": unrotate(calibration.inliers),
            "outliers": unrotate(calibration.outliers),
            "extrapolation_limits": limits,
        }
    )


def _is_yearlike(roles: RoleInferenceResult) -> bool:
    """A selected value column of three or more years is a time axis, not a value scale."""

    selected = next(
        (
            candidate
            for candidate in roles.y_candidates
            if candidate.candidate_id == roles.selected_y_candidate_id
        ),
        None,
    )
    if selected is None:
        return False
    values = [parsed.value for parsed in selected.parsed_values.values()]
    return len(values) >= 3 and all(value.is_integer() and 1800 <= value <= 2100 for value in values)


def _prefer_rotated(
    upright: tuple[RoleInferenceResult, YCalibrationResult],
    rotated: tuple[RoleInferenceResult, YCalibrationResult],
) -> bool:
    (upright_roles, upright_calibration), (rotated_roles, rotated_calibration) = upright, rotated
    if not rotated_calibration.succeeded:
        return False
    if not upright_calibration.succeeded and rotated_roles.confidence < _RESCUE_CONFIDENCE:
        return False
    upright_years, rotated_years = _is_yearlike(upright_roles), _is_yearlike(rotated_roles)
    if rotated_years and not upright_years:
        return False
    if upright_years and not rotated_years:
        return True
    return (
        not upright_calibration.succeeded
        or rotated_roles.confidence > upright_roles.confidence + _ROTATION_MARGIN
    )


def analyze_ocr_cv(
    image: np.ndarray,
    ocr: OcrOutput,
    chart_type: ChartType,
    initial_elements: Sequence = (),
) -> OcrCvStageResult:
    """Build chart-neutral axis and calibration evidence without invoking a VLM.

    Bar charts are also analysed rotated by a quarter turn, so a horizontal value
    axis can be found; the better-supported orientation is kept and reported in
    ``value_axis``. Line charts are always analysed upright.
    """

    height, width = image.shape[:2]
    started = time.perf_counter()
    role_started = time.perf_counter()
    roles = infer_axis_roles(ocr, (width, height), initial_elements)
    role_ms = (time.perf_counter() - role_started) * 1000.0
    calibration_started = time.perf_counter()
    calibration = calibrate_y_axis(ocr, roles, height)
    calibration_ms = (time.perf_counter() - calibration_started) * 1000.0
    value_axis: ValueAxis = "y"
    timings = {"role_inference": role_ms, "calibration": calibration_ms}

    if chart_type == "bar_chart":
        orientation_started = time.perf_counter()
        rotated_image = _rotate_image(image)
        rotated_ocr = _rotate_ocr(ocr, width, height)
        rotated_roles = infer_axis_roles(rotated_ocr, (height, width), detect_bars(rotated_image))
        rotated_calibration = calibrate_y_axis(rotated_ocr, rotated_roles, width)
        if _prefer_rotated((roles, calibration), (rotated_roles, rotated_calibration)):
            roles = _unrotate_roles(rotated_roles, width, height)
            calibration = _unrotate_calibration(rotated_calibration, width)
            value_axis = "x"
        timings["orientation"] = (time.perf_counter() - orientation_started) * 1000.0

    timings["total_without_ocr"] = (time.perf_counter() - started) * 1000.0
    return OcrCvStageResult(
        chart_type=chart_type,
        image_width=width,
        image_height=height,
        ocr=ocr,
        initial_elements=_serialize_elements(initial_elements),
        roles=roles,
        calibration=calibration,
        value_axis=value_axis,
        stage_runtime_ms=timings,
    )
