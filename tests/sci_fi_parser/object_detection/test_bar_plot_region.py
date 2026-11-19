"""Tests for bar-chart plot-region detection and its plot-bb scoring.

The synthetic charts are drawn with cv2: upright bars on a white page, with the frame,
spines, gridlines, bars, and tick marks as ink, while the OCR tokens are supplied
directly as :class:`~sci_fi_parser.object_detection.models.OcrOutput` boxes. The
drawn rectangle the synthetic chart was constructed from is the ground truth, and the
detected region must match it to IoU >= 0.90, contain every bar, and sit inside the
tick-label bands.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.benchmark.axes import Chart, Tick, _plot_scores
from sci_fi_parser.object_detection.computer_vision.bar_plot_region import (
    bars_from_rotated_frame,
    detect_plot_region_for_bars,
)
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.models import OcrBox, PlotRegion
from sci_fi_parser.object_detection.normalization import normalize_ocr_output


def _tokens(texts: list[str], boxes: list[tuple[float, float, float, float]]):
    return normalize_ocr_output(texts, [0.99] * len(texts), [list(box) for box in boxes])


def _iou(box: OcrBox, truth: tuple[float, float, float, float]) -> float:
    left, top, right, bottom = truth
    intersection = max(0.0, min(box.right, right) - max(box.left, left)) * max(
        0.0, min(box.bottom, bottom) - max(box.top, top)
    )
    union = (box.right - box.left) * (box.bottom - box.top) + (right - left) * (bottom - top) - intersection
    return intersection / union if union else 0.0


def _vertical_chart(*, frame: bool = True) -> tuple[np.ndarray, object, tuple[float, float, float, float]]:
    """A 512x320 chart whose plot area is (70, 60)-(450, 250), four bars, six value ticks.

    Value-tick tokens sit left of the plot, category labels below it, ticks drawn as
    short marks beside the left spine.
    """

    image = np.full((320, 512, 3), 255, np.uint8)
    left, top, right, bottom = 70.0, 60.0, 450.0, 250.0
    centres = [117.5, 212.5, 307.5, 402.5]
    heights = [180.0, 90.0, 140.0, 45.0]
    for centre, height in zip(centres, heights, strict=True):
        y = int(bottom - height)
        cv2.rectangle(image, (int(centre) - 15, y), (int(centre) + 15, int(bottom)), (0, 0, 0), -1)
    if frame:
        image[int(top) : int(bottom) + 1, int(left)] = 0
        image[int(top) : int(bottom) + 1, int(right)] = 0
        image[int(top), int(left) : int(right) + 1] = 0
        image[int(bottom), int(left) : int(right) + 1] = 0
    rows = [60.0, 107.5, 155.0, 202.5, 250.0]
    for row in rows:
        image[int(row) - 1 : int(row) + 2, int(left) - 4 : int(left)] = 90
    texts = ["40", "30", "20", "10", "0"]
    boxes = [(30.0, row - 7.0, 55.0, row + 7.0) for row in rows[:5]]
    texts += ["A", "B", "C", "D"]
    boxes += [(centre - 10.0, 258.0, centre + 10.0, 272.0) for centre in centres]
    return image, _tokens(texts, boxes), (left, top, right, bottom)


def _assert_region(
    region: PlotRegion | None,
    truth: tuple[float, float, float, float],
    bars: list,
) -> None:
    assert region is not None
    assert _iou(region.box, truth) >= 0.9
    for bar in bars:
        box = getattr(bar, "bbox", bar)
        assert region.box.left <= box.x + 0.5
        assert region.box.top <= box.y + 0.5
        assert region.box.right >= box.x + box.width - 0.5
        assert region.box.bottom >= box.y + box.height - 0.5


def test_vertical_bars_region_matches_the_drawn_plot(tmp_path: Path):
    image, ocr, truth = _vertical_chart()
    bars = detect_bars(image)
    assert bars
    region = detect_plot_region_for_bars(image, ocr, bars, "vertical")
    _assert_region(region, truth, bars)
    # the value ticks and the category labels stay outside the plot area
    assert region.box.left > 55.0  # tick tokens end at x=55
    assert region.box.bottom < 258.0  # label tokens start at y=258


def test_vertical_bars_without_spines_use_tick_and_label_anchors(tmp_path: Path):
    image, ocr, truth = _vertical_chart(frame=False)
    bars = detect_bars(image)
    assert bars
    region = detect_plot_region_for_bars(image, ocr, bars, "vertical")
    _assert_region(region, truth, bars)
    assert region.edge_sources.get("top") == "tick"
    assert region.edge_sources.get("left") == "labels"


def test_horizontal_bars_region_matches_the_drawn_plot():
    """A horizontal chart: labels left, values below, bars growing to the right."""

    image = np.full((320, 512, 3), 255, np.uint8)
    left, top, right, bottom = 80.0, 40.0, 480.0, 260.0
    value_columns = [80.0, 188.0, 296.0, 404.0, 480.0]
    rows = [62.0, 106.0, 150.0, 194.0, 238.0]  # category slots
    lengths = [360.0, 120.0, 220.0, 60.0, 260.0]
    for row, length in zip(rows, lengths, strict=True):
        cv2.rectangle(image, (int(left), int(row) - 15), (int(left + length), int(row) + 15), (0, 0, 0), -1)
    # gridlines at every value tick, thin vertical rails
    for column in value_columns:
        image[int(top) : int(bottom) + 1, int(column)] = 120
    # the category axis itself
    image[int(top) : int(bottom) + 1, int(left)] = 0
    texts = ["AA", "BB", "CC", "DD", "EE"]
    boxes = [(40.0, row - 7.0, 70.0, row + 7.0) for row in rows]
    texts += ["0", "20", "40", "60", "80"]
    boxes += [(column - 12.0, 268.0, column + 12.0, 282.0) for column in value_columns]
    ocr = _tokens(texts, boxes)
    # production detects a horizontal chart's bars in the rotated frame
    rotated = np.ascontiguousarray(np.swapaxes(image[::-1, ::-1], 0, 1))
    rotated_bars = detect_bars(rotated)
    assert rotated_bars
    bars = bars_from_rotated_frame(rotated_bars, 320, 512)
    region = detect_plot_region_for_bars(image, ocr, bars, "horizontal")
    _assert_region(region, (left, top, right, bottom), bars)
    # labels and value ticks stay outside
    assert region.box.left >= 70.0
    assert region.box.bottom < 268.0


def test_empty_page_and_wordless_ocr_abstain():
    image = np.full((320, 512, 3), 255, np.uint8)
    ocr = normalize_ocr_output([], [], [])
    assert detect_plot_region_for_bars(image, ocr, [], "vertical") is None


def test_unrotated_bars_wrap_back_to_the_image_frame():
    """bars_from_rotated_frame is an exact inverse of the quarter turn."""

    image = np.full((320, 512, 3), 255, np.uint8)
    cv2.rectangle(image, (100, 50), (300, 110), (0, 0, 0), -1)
    rotated = np.ascontiguousarray(np.swapaxes(image[::-1, ::-1], 0, 1))
    rotated_bars = detect_bars(rotated)
    bars = bars_from_rotated_frame(rotated_bars, 320, 512)
    assert len(bars) == 1
    box = bars[0]
    assert box.x == pytest.approx(100, abs=3)
    assert box.y == pytest.approx(50, abs=3)
    assert box.width == pytest.approx(200, abs=3)
    assert box.height == pytest.approx(60, abs=3)


def _chart(plot_box: tuple[float, float, float, float] | None, chart_type: str, path: Path) -> Chart:
    return Chart(
        stem=path.stem,
        chart_type=chart_type,
        image_path=path,
        labels=[],
        values=[Tick(text="A", polygon=np.zeros((4, 2), np.float32), point=(0.0, 0.0))],
        value_axis="y",
        text=[],
        plot_box=plot_box,
    )


def _result(region: PlotRegion | None):
    class Result:
        plot_region = region

    return Result()


def test_plot_scores_accepts_bar_charts(tmp_path: Path):
    chart = _chart((10.0, 20.0, 30.0, 40.0), "vertical_bar", tmp_path / "vb.jpg")
    region = PlotRegion(
        box=OcrBox(left=10.0, top=20.0, right=30.0, bottom=40.0),
        edge_sources={"left": "rail", "top": "tick", "right": "rail", "bottom": "rail"},
        confidence=1.0,
    )
    scores = _plot_scores(chart, _result(region))
    assert scores["plot_iou"] == pytest.approx(1.0)
    assert scores["plot_abstain"] is False
    assert scores["plot_edge_sources"]["top"] == "tick"
    assert scores["plot_confidence"] == pytest.approx(1.0)


def test_plot_scores_counts_missing_bars_region_as_an_abstain(tmp_path: Path):
    chart = _chart((10.0, 20.0, 30.0, 40.0), "horizontal_bar", tmp_path / "hb.jpg")
    scores = _plot_scores(chart, _result(None))
    assert scores["plot_iou"] == 0.0
    assert scores["plot_abstain"] is True


def test_plot_scores_ignores_types_without_a_plot_box(tmp_path: Path):
    assert _plot_scores(_chart(None, "vertical_bar", tmp_path / "none.jpg"), _result(None)) == {}
