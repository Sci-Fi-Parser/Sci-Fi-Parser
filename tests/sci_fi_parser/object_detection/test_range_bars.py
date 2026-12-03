"""Tests for the floating (range) bar reader.

Charts are drawn with numpy; OCR tokens, roles and the y calibration are given directly. The
drawn spans and markers are the truth.
"""

from __future__ import annotations

import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.range_bars import read_range_bars
from sci_fi_parser.object_detection.detection_pipeline import cv_result
from sci_fi_parser.object_detection.models import (
    CalibrationLabel,
    OcrCvStageResult,
    RangeBar,
    RangeBars,
    RoleAssignment,
    RoleInferenceResult,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# plot: y pixel 300 is value 0, pixel 60 is value 40 (6 px per unit)
BOTTOM, TOP, PER_UNIT = 300, 60, 6.0
FILL, MARK = (60, 60, 60), (0, 0, 0)


def _row(value: float) -> int:
    return int(round(BOTTOM - value * PER_UNIT))


def _calibration() -> YCalibrationResult:
    return YCalibrationResult(
        succeeded=True,
        slope=-1 / PER_UNIT,
        intercept=BOTTOM / PER_UNIT,
        inliers=[
            CalibrationLabel(
                token_id=f"ocr-{k}",
                text=str(v),
                value=float(v),
                pixel_y=BOTTOM - v * PER_UNIT,
                residual_value=0.0,
                residual_pixels=0.0,
            )
            for k, v in enumerate((0, 10, 20, 30, 40))
        ],
        visible_labeled_range=(0.0, 40.0),
    )


def _chart(spans, marks=None, legend=True, fade=False):
    """A 520x360 white chart: one bar per (low, high) span, a marker band inside each."""

    image = np.full((360, 520, 3), 255, np.uint8)
    image[TOP:BOTTOM, 60] = 0  # y spine
    texts, boxes, roles = [], [], []
    for v in (0, 10, 20, 30, 40):
        row = BOTTOM - v * PER_UNIT
        texts.append(str(v))
        boxes.append([30.0, row - 7, 55.0, row + 7])
        roles.append("y_tick")
    centres = [100 + 45 * k for k in range(len(spans))]
    for k, ((low, high), centre) in enumerate(zip(spans, centres, strict=True)):
        image[_row(high) : _row(low), centre - 10 : centre + 10] = FILL
        if fade:  # the bar fades to white over its lower part
            span = _row(low) - _row(high)
            for i in range(span // 2):
                shade = int(60 + 195 * i / (span // 2))
                image[_row(low) - 1 - i, centre - 10 : centre + 10] = min(255, 255 - shade + 60)
        if marks:
            image[_row(marks[k]) - 1 : _row(marks[k]) + 2, centre - 6 : centre + 6] = MARK
        texts.append(f"Q{k % 4 + 1} {2020 + k // 4}")
        boxes.append([centre - 16.0, 310.0, centre + 16.0, 324.0])
        roles.append("x_label")
    if legend:
        image[72:82, 330:350] = FILL  # the range's swatch
        texts.append("Range (Low to High)")
        boxes.append([356.0, 70.0, 470.0, 84.0])
        roles.append("other")
        image[96:98, 330:350] = MARK  # the marker line's sample
        texts.append("Closing Level")
        boxes.append([356.0, 90.0, 440.0, 104.0])
        roles.append("other")
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    assignments = [
        RoleAssignment(token_id=token.token_id, role=role, confidence=1.0, reason="test")
        for token, role in zip(ocr.tokens, roles, strict=True)
    ]
    return image, ocr, RoleInferenceResult(assignments=assignments, confidence=1.0)


SPANS = [(12.0, 20.0), (15.0, 24.0), (18.0, 22.0), (10.0, 16.0), (14.0, 30.0)]
MARKS = [16.0, 20.0, 19.0, 13.0, 25.0]


def test_floating_bars_are_read_as_low_high_and_marker():
    image, ocr, roles = _chart(SPANS, MARKS)

    bars = read_range_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [(b.low, b.high) for b in bars.bars] == pytest.approx(SPANS, abs=0.3)
    assert [b.mark for b in bars.bars] == pytest.approx(MARKS, abs=0.3)
    assert [b.label for b in bars.bars] == ["Q1 2020", "Q2 2020", "Q3 2020", "Q4 2020", "Q1 2021"]
    assert (bars.range_name, bars.mark_name) == ("Range (Low to High)", "Closing Level")


def test_bars_on_the_baseline_are_left_to_the_upright_reader():
    image, ocr, roles = _chart([(0.0, v) for v in (20.0, 24.0, 22.0, 16.0, 30.0)])

    assert read_range_bars(image, ocr, roles, _calibration()) is None


def test_bars_fading_out_toward_their_base_do_not_float():
    image, ocr, roles = _chart([(0.0, v) for v in (20.0, 24.0, 22.0, 16.0, 30.0)], fade=True)

    assert read_range_bars(image, ocr, roles, _calibration()) is None


def test_range_bars_become_low_high_and_marker_series():
    stage = OcrCvStageResult(
        chart_type="bar_chart",
        image_width=300,
        image_height=200,
        ocr=normalize_ocr_output([], [], []),
        roles=RoleInferenceResult(assignments=[], confidence=1.0),
        calibration=YCalibrationResult(succeeded=True, slope=-1.0, intercept=100.0),
    )
    stage.range_bars = RangeBars(
        bars=[RangeBar(label="Oct-11", low=1.8, high=2.4, mark=2.1, pixel_x=10.0)],
        range_name="Range (Min to Max)",
        mark_name="Average for the Month",
    )

    series = cv_result(stage)["chart_data"]["series"]

    assert [s["name"] for s in series] == [
        "Range (Min to Max) (low)",
        "Range (Min to Max) (high)",
        "Average for the Month",
    ]
    assert [s["points"][0]["y"] for s in series] == [1.8, 2.4, 2.1]
