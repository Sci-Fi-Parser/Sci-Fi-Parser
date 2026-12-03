"""Composition of OCR normalization evidence, role inference, and calibration."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from .computer_vision.bar_plot_region import bars_from_rotated_frame, detect_plot_region_for_bars
from .computer_vision.bars import detect_bars
from .computer_vision.calibration import calibrate_label_axis, calibrate_y_axis
from .computer_vision.chart_series import read_chart_series
from .computer_vision.labelled_bars import read_labelled_bars
from .computer_vision.line_series import trace_line_series
from .computer_vision.pie import read_pie
from .computer_vision.plot_region import detect_plot_region
from .computer_vision.range_bars import read_range_bars
from .computer_vision.risk import (
    CHART_MODEL_FILE,
    SERIES_MODEL_FILE,
    load_risk_model,
    score_axis_risk,
    score_chart_risk,
    score_series_risk,
)
from .computer_vision.roles import infer_axis_roles
from .computer_vision.series_points import read_line_series
from .computer_vision.stacked_bars import read_stacked_bars
from .computer_vision.ticks import align_to_tick_marks, infer_missing_ticks
from .computer_vision.value_bars import read_value_bars
from .models import (
    AxisCandidate,
    CalibrationLabel,
    ChartType,
    ElementEvidence,
    ExtrapolationLimits,
    LineSeries,
    OcrBox,
    OcrCvStageResult,
    OcrOutput,
    PlotRegion,
    RoleInferenceResult,
    ValueAxis,
    YCalibrationResult,
)

# Orientation selection for bar charts: keep the upright frame unless the rotated one
# is clearly better. Tuned on Benetech extracted charts.
_ROTATION_MARGIN = 0.05
_RESCUE_CONFIDENCE = 0.8
_FULL_SCALE_LABELS = 4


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


def _unrotate_calibration(
    calibration: YCalibrationResult, extent: int, axis: ValueAxis
) -> YCalibrationResult:
    """Express a rotated-frame fit along an image axis.

    Both rotated axes run against the image: value = s * Y' + c with Y' = W - x, and
    likewise X' = H - y, so ``extent`` is the image's size along ``axis``.
    """

    if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
        return calibration.model_copy(update={"value_axis": axis})
    slope, intercept = calibration.slope, calibration.intercept

    def unrotate(labels: list[CalibrationLabel]) -> list[CalibrationLabel]:
        return [label.model_copy(update={"pixel_y": extent - label.pixel_y}) for label in labels]

    limits = calibration.extrapolation_limits
    if limits is not None:
        limits = ExtrapolationLimits(
            pixel_y_min=extent - limits.pixel_y_max,
            pixel_y_max=extent - limits.pixel_y_min,
            value_at_pixel_y_min=limits.value_at_pixel_y_max,
            value_at_pixel_y_max=limits.value_at_pixel_y_min,
        )
    return calibration.model_copy(
        update={
            "value_axis": axis,
            "slope": -slope,
            "intercept": slope * extent + intercept,
            "inliers": unrotate(calibration.inliers),
            "outliers": unrotate(calibration.outliers),
            "extrapolation_limits": limits,
        }
    )


def _selected_values(roles: RoleInferenceResult) -> list[float]:
    selected = next(
        (
            candidate
            for candidate in roles.y_candidates
            if candidate.candidate_id == roles.selected_y_candidate_id
        ),
        None,
    )
    return [] if selected is None else [parsed.value for parsed in selected.parsed_values.values()]


def _is_yearlike(roles: RoleInferenceResult) -> bool:
    """A selected value column of three or more years is a time axis, not a value scale."""

    values = _selected_values(roles)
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
    # Two labels always fit a line; a full scale on the other axis is far stronger evidence.
    if (
        len(_selected_values(upright_roles)) == 2
        and len(_selected_values(rotated_roles)) >= _FULL_SCALE_LABELS
    ):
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
    hints: Sequence[str] = (),
) -> OcrCvStageResult:
    """Build chart-neutral axis and calibration evidence without invoking a VLM.

    ``hints`` is any text found around the chart in its document (a caption, the lines
    before and after it, a table beside it). It is optional and never required: a pie with
    no labels of its own takes them from it, and it is handed on with the evidence for the
    model. A pie chart has no axes: its entries are read and nothing else. Bar charts are also
    analysed rotated by a quarter turn, so a horizontal value
    axis can be found; the better-supported orientation is kept and reported in
    ``value_axis``. Line charts are always analysed upright. Both bar and line charts
    end with a predicted plot region, each from its own detector.
    """

    height, width = image.shape[:2]
    started = time.perf_counter()
    if chart_type == "pie_chart":
        pie = read_pie(image, ocr, hints)
        reason = "a pie chart has no axes"
        return OcrCvStageResult(
            chart_type=chart_type,
            image_width=width,
            image_height=height,
            ocr=ocr,
            roles=RoleInferenceResult(confidence=0.0, abstention_reason=reason),
            calibration=YCalibrationResult(failure_reason=reason),
            pie=pie,
            hints=list(hints),
            stage_runtime_ms={"total_without_ocr": (time.perf_counter() - started) * 1000.0},
            unsupported_scope=["pies that print no shares"],
        )
    role_started = time.perf_counter()
    roles = infer_axis_roles(ocr, (width, height), initial_elements)
    role_ms = (time.perf_counter() - role_started) * 1000.0
    calibration_started = time.perf_counter()
    calibration = align_to_tick_marks(image, ocr, calibrate_y_axis(ocr, roles, height))
    label_calibration = calibrate_label_axis(ocr, roles, width)
    calibration_ms = (time.perf_counter() - calibration_started) * 1000.0
    value_axis: ValueAxis = "y"
    timings = {"role_inference": role_ms, "calibration": calibration_ms}

    if chart_type == "bar_chart":
        orientation_started = time.perf_counter()
        rotated_image = _rotate_image(image)
        rotated_ocr = _rotate_ocr(ocr, width, height)
        rotated_bars = detect_bars(rotated_image)
        rotated_roles = infer_axis_roles(rotated_ocr, (height, width), rotated_bars)
        rotated_calibration = align_to_tick_marks(
            rotated_image, rotated_ocr, calibrate_y_axis(rotated_ocr, rotated_roles, width)
        )
        if _prefer_rotated((roles, calibration), (rotated_roles, rotated_calibration)):
            filled_ocr, rotated_roles, rotated_calibration = infer_missing_ticks(
                rotated_image, rotated_ocr, rotated_roles, rotated_calibration
            )
            inferred = [
                token.model_copy(update={"box": _unrotate_box(token.box, width, height)})
                for token in filled_ocr.tokens[len(ocr.tokens) :]
            ]
            ocr = ocr.model_copy(update={"tokens": [*ocr.tokens, *inferred]})
            roles = _unrotate_roles(rotated_roles, width, height)
            calibration = _unrotate_calibration(rotated_calibration, width, "x")
            label_calibration = _unrotate_calibration(
                calibrate_label_axis(rotated_ocr, rotated_roles, height), height, "y"
            )
            value_axis = "x"
        timings["orientation"] = (time.perf_counter() - orientation_started) * 1000.0

    if value_axis == "y":
        ocr, roles, calibration = infer_missing_ticks(image, ocr, roles, calibration)
    plot_region: PlotRegion | None = None
    series_trace = None
    line_series = None
    all_series: list[LineSeries] = []
    if chart_type == "bar_chart":
        plot_started = time.perf_counter()
        region_bars = (
            list(initial_elements)
            if value_axis == "y"
            else bars_from_rotated_frame(rotated_bars, height, width)
        )
        plot_region = detect_plot_region_for_bars(
            image,
            ocr,
            region_bars,
            "horizontal" if value_axis == "x" else "vertical",
        )
        timings["plot_region"] = (time.perf_counter() - plot_started) * 1000.0
    if chart_type == "line_chart":
        plot_started = time.perf_counter()
        plot_region = detect_plot_region(image, ocr, roles)
        series_trace = trace_line_series(image, plot_region, ocr) if plot_region is not None else None
        if series_trace is not None and plot_region is not None:
            line_series = read_line_series(
                image, ocr, roles, calibration, label_calibration, plot_region, series_trace
            )
        timings["plot_region"] = (time.perf_counter() - plot_started) * 1000.0
        multi_started = time.perf_counter()
        if plot_region is not None:
            # the scale comes back shifted when the chart prints its series' end values
            all_series, calibration = read_chart_series(
                image, ocr, roles, calibration, label_calibration, plot_region
            )
        timings["multi_series"] = (time.perf_counter() - multi_started) * 1000.0
    timings["total_without_ocr"] = (time.perf_counter() - started) * 1000.0
    stage = OcrCvStageResult(
        chart_type=chart_type,
        image_width=width,
        image_height=height,
        ocr=ocr,
        initial_elements=_serialize_elements(initial_elements),
        roles=roles,
        calibration=calibration,
        label_calibration=label_calibration,
        value_axis=value_axis,
        plot_region=plot_region,
        series_trace=series_trace,
        line_series=line_series,
        series=all_series,
        hints=list(hints),
        stage_runtime_ms=timings,
    )
    if chart_type == "bar_chart":
        stage.labelled_bars = read_labelled_bars(image, ocr)
    if chart_type == "bar_chart" and plot_region is not None:
        stacked_started = time.perf_counter()
        stacked = read_stacked_bars(
            image,
            ocr,
            roles,
            plot_region,
            "horizontal" if value_axis == "x" else "vertical",
            calibration,
        )
        stage.stage_runtime_ms["stacked_bars"] = (time.perf_counter() - stacked_started) * 1000.0
        if stacked.kind == "stacked":
            stage.stacked_bars = stacked
            if stacked.verified:
                # the columns were traced, tiled and named; the VLM need not cover them
                stage.unsupported_scope = [
                    scope for scope in stage.unsupported_scope if scope != "stacked bars"
                ]
    # upright bars are read off the axis unless they were read, and checked, as stacked bands
    stacked_checked = stage.stacked_bars is not None and stage.stacked_bars.verified
    if chart_type == "bar_chart" and value_axis == "y" and not stacked_checked:
        bars_started = time.perf_counter()
        stage.value_bars = read_value_bars(image, ocr, roles, calibration)
        if stage.value_bars is None:  # bars off the baseline are not upright bars' to read
            stage.range_bars = read_range_bars(image, ocr, roles, calibration)
        stage.stage_runtime_ms["value_bars"] = (time.perf_counter() - bars_started) * 1000.0
    if series_trace is not None:
        # the series was traced, so the VLM no longer needs to cover it alone
        stage.unsupported_scope = [
            scope for scope in stage.unsupported_scope if scope != "line-series extraction"
        ]
    model = load_risk_model()
    if model is not None:
        stage.axis_risk = score_axis_risk(stage, model)
    series_model = load_risk_model(SERIES_MODEL_FILE)
    if series_model is not None and line_series is not None and line_series.points:
        line_series.risk = score_series_risk(stage, series_model)
    chart_model = load_risk_model(CHART_MODEL_FILE)
    # a pie has no roles, so no axis or chart signals; it keeps its own pie.verified check
    if chart_model is not None and chart_type != "pie_chart":
        stage.chart_risk = score_chart_risk(stage, chart_model)
    return stage
