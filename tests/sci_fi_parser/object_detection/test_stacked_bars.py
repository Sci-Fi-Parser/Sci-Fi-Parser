"""Tests for the stacked-bar reader: kind detection, tracing, legend, self-check.

The synthetic charts are drawn with cv2 in the allocation-chart shape of the
fund corpus: columns (or rows) of contiguous colour bands, a value axis with
printed ticks, category labels beside it, and a legend of colour swatches;
OCR tokens are supplied directly as
:class:`~sci_fi_parser.object_detection.models.OcrOutput` boxes. The drawn
band values are the ground truth: the reader must recover them from the
calibrated axis, name the series from the legend, keep one code path for the
horizontal variant (the reading must come out the same), and only claim
``verified`` when its self-checks really pass.
"""

from __future__ import annotations

import numpy as np

from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.computer_vision.stacked_bars import read_stacked_bars
from sci_fi_parser.object_detection.models import OcrBox, PlotRegion, YCalibrationResult
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# palette in BGR, and the series values per category the charts below draw
COLOURS = {"A": (60, 60, 240), "B": (70, 200, 40), "C": (240, 70, 50)}
VALUES = {"A": [12.0, 15.0, 9.0, 11.0], "B": [8.0, 6.0, 10.0, 7.0], "C": [20.0, 19.0, 21.0, 22.0]}
LABELS = ["FY24", "FY25", "FY26", "FY27"]


def _stacked_chart(
    *,
    legend: bool = True,
    totals: bool = False,
    noise: bool = False,
    bands_gap_at: int | None = None,
    wrong_total_at: int | None = None,
) -> tuple[np.ndarray, object]:
    """A 640x400 vertical stacked chart: four categories, three series, 0..50 axis.

    The plot box is (80, 60)-(560, 330): 270 px for 50 units of value, ticks at
    every ten. Columns are 40 px wide at the category centres, stacked A, B, C
    from the baseline. ``bands_gap_at`` cuts a white hole into one column's
    band tiling; ``wrong_total_at`` prints a false total above one column.
    """

    image = np.full((400, 640, 3), 255, np.uint8)
    left, top, right, bottom = 80.0, 60.0, 560.0, 330.0
    per_unit = (bottom - top) / 50.0
    centres = [160.0, 280.0, 400.0, 520.0]
    for index, centre in enumerate(centres):
        y = bottom
        for name in ("A", "B", "C"):
            height = int(VALUES[name][index] * per_unit)
            y_top = int(y) - height
            image[y_top : int(y), int(centre) - 20 : int(centre) + 20] = COLOURS[name]
            if bands_gap_at is not None and index == bands_gap_at and name == "C":
                # a hole at the B/C boundary: a row out of each side
                image[int(y) - 1 : int(y) + 3, int(centre) - 20 : int(centre) + 20] = 255
            y -= height
    # spines and tick gridlines
    image[int(top) : int(bottom) + 1, int(left)] = 0
    image[int(bottom), int(left) : int(right) + 1] = 0
    for value in (10, 20, 30, 40, 50):
        row = int(bottom - value * per_unit)
        image[row, int(left) + 1 : int(right)] = 205
        image[row, int(left) - 4 : int(left)] = 0
    texts: list[str] = []
    boxes: list[list[float]] = []
    for value in (0, 10, 20, 30, 40, 50):
        row = bottom - value * per_unit
        texts.append(str(value))
        boxes.append([36.0, row - 8.0, 72.0, row + 8.0])
    for index, centre in enumerate(centres):
        texts.append(LABELS[index])
        boxes.append([centre - 22.0, 342.0, centre + 22.0, 361.0])
    if legend:
        x = 90.0
        for name in ("A", "B", "C"):
            image[378:396, int(x) : int(x) + 16] = COLOURS[name]
            texts.append(f"Series {name}")
            boxes.append([x + 24.0, 378.0, x + 120.0, 396.0])
            x += 150.0
    if totals:
        for index, centre in enumerate(centres):
            top_row = bottom - sum(VALUES[name][index] for name in ("A", "B", "C")) * per_unit
            printed = 40.0 if wrong_total_at != index else 45.0
            texts.append(f"{printed:.0f}%")
            boxes.append([centre - 26.0, top_row - 22.0, centre + 26.0, top_row - 5.0])
    if noise:
        generator = np.random.default_rng(7)
        noise_map = generator.integers(-14, 15, size=image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise_map, 0, 255).astype(np.uint8)
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return image, ocr


def _read(image: np.ndarray, ocr: object):
    stage = analyze_ocr_cv(image, ocr, "bar_chart", detect_bars(image))
    return stage, stage.stacked_bars


def _values_by_label(stacked) -> dict[str, list[float | None]]:
    return {column.label: [band.value for band in column.bands] for column in stacked.columns}


def test_vertical_stacked_chart_is_fully_read_and_verified():
    image, ocr = _stacked_chart()
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert stacked.kind == "stacked" and stacked.vertical
    assert stacked.confidence >= 0.7
    assert stacked.axis_source == "calibrated"
    # every band's value is recovered from the drawn lengths and the calibrated axis
    read = _values_by_label(stacked)
    for index, label in enumerate(LABELS):
        expected = [VALUES[name][index] for name in ("A", "B", "C")]
        got = read[label]
        assert all(value is not None for value in got)
        assert all(abs(a - b) <= 0.6 for a, b in zip(expected, got, strict=True)), (label, got)
    # the last band's cumulative is the column's total; shares sum to one
    for column in stacked.columns:
        assert column.total is not None
        assert column.tiled
        assert abs(column.total - 40.0) <= 0.6
        assert abs(sum(band.share for band in column.bands) - 1.0) <= 0.02
    assert stacked.verified


def test_series_are_named_from_the_legend_swatches():
    image, ocr = _stacked_chart()
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    names = {series.name for series in stacked.series}
    assert names == {"Series A", "Series B", "Series C"}
    assert [(series.index, series.colour) for series in stacked.series][0] == (
        0,
        (60, 60, 240),
    ), "the series order starts at the baseline"
    order = [(series.index, series.name) for series in stacked.series]
    assert order == [(0, "Series A"), (1, "Series B"), (2, "Series C")]


def test_without_a_legend_the_series_go_unnamed_but_the_reading_stands():
    image, ocr = _stacked_chart(legend=False)
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert all(series.name is None for series in stacked.series)
    assert stacked.verified
    read = _values_by_label(stacked)
    for index, label in enumerate(LABELS):
        expected = [VALUES[name][index] for name in ("A", "B", "C")]
        assert all(abs(a - b) <= 0.6 for a, b in zip(expected, read[label], strict=True))


def _horizontal_stacked_chart() -> tuple[np.ndarray, object]:
    """A 640x400 horizontal stacked chart: four categories in rows, values growing right.

    The same drawing as ``_stacked_chart`` turned on its side -- rows instead of
    columns -- so the one code path reads it through the quarter turn.
    """

    image = np.full((400, 640, 3), 255, np.uint8)
    left, right = 150.0, 560.0
    per_unit = (right - left) / 50.0
    rows = [90.0, 150.0, 210.0, 270.0]
    for index, centre in enumerate(rows):
        x = left
        for name in ("A", "B", "C"):
            length = int(VALUES[name][index] * per_unit)
            image[int(centre) - 16 : int(centre) + 16, int(x) : int(x) + length] = COLOURS[name]
            x += length
    image[100:340, int(left)] = 0  # the value axis, vertical in the image
    image[100:340, 560] = 0
    image[100, int(left) : :] = 0
    image[340, int(left) : :] = 0
    texts: list[str] = []
    boxes: list[list[float]] = []
    for value in (0, 10, 20, 30, 40, 50):
        column = left + value * per_unit
        texts.append(str(value))
        boxes.append([column - 18.0, 350.0, column + 18.0, 370.0])
    for index, centre in enumerate(rows):
        texts.append(LABELS[index])
        boxes.append([60.0, centre - 10.0, 140.0, centre + 10.0])
    image[100:340, int(left) - 4 : int(left)] = 205  # faint gutters: nothing like a spine
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return image, ocr


def test_horizontal_stacked_chart_reads_the_same_through_the_quarter_turn():
    image, ocr = _horizontal_stacked_chart()
    stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert stacked.kind == "stacked" and not stacked.vertical
    read = _values_by_label(stacked)
    for index, label in enumerate(LABELS):
        expected = [VALUES[name][index] for name in ("A", "B", "C")]
        got = read[label]
        assert all(value is not None for value in got)
        assert all(abs(a - b) <= 0.8 for a, b in zip(expected, got, strict=True)), (label, got)
        assert stacked.columns[index].tiled
    assert stacked.verified


def test_printed_totals_are_matched_and_back_the_reading():
    image, ocr = _stacked_chart(totals=True)
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert all(column.printed_total == 40.0 for column in stacked.columns)
    assert stacked.agreement == 1.0 and stacked.verified


def test_a_false_printed_total_fails_the_self_check():
    image, ocr = _stacked_chart(totals=True, wrong_total_at=2)
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert stacked.columns[2].printed_total == 45.0
    assert stacked.agreement < 1.0
    assert not stacked.verified


def test_a_hole_between_bands_breaks_the_column_but_not_the_kind():
    image, ocr = _stacked_chart(bands_gap_at=1)
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert stacked.kind == "stacked"
    assert not stacked.columns[1].tiled
    assert not stacked.verified


def test_noise_does_not_change_the_reading():
    image, ocr = _stacked_chart(noise=True)
    _stage, stacked = _read(image, ocr)
    assert stacked is not None
    assert stacked.kind == "stacked"
    read = _values_by_label(stacked)
    for index, label in enumerate(LABELS):
        expected = [VALUES[name][index] for name in ("A", "B", "C")]
        assert all(abs((value or 99) - b) <= 1.0 for value, b in zip(read[label], expected, strict=True))


def _plain_chart() -> tuple[np.ndarray, object]:
    """Single-colour columns, the plain kind: the detector must not call them stacked."""

    image = np.full((400, 640, 3), 255, np.uint8)
    left, top, right, bottom = 80.0, 60.0, 560.0, 330.0
    per_unit = (bottom - top) / 50.0
    centres = [160.0, 280.0, 400.0, 520.0]
    heights = [40, 25, 31, 18]
    for centre, value in zip(centres, heights, strict=True):
        height = int(value * per_unit)
        image[int(bottom) - height : int(bottom), int(centre) - 20 : int(centre) + 20] = (60, 60, 240)
    image[int(top) : int(bottom) + 1, int(left)] = 0
    image[int(bottom), int(left) : int(right) + 1] = 0
    texts: list[str] = []
    boxes: list[list[float]] = []
    for value in (0, 10, 20, 30, 40, 50):
        row = bottom - value * per_unit
        texts.append(str(value))
        boxes.append([36.0, row - 8.0, 72.0, row + 8.0])
    for index, centre in enumerate(centres):
        texts.append(LABELS[index])
        boxes.append([centre - 22.0, 342.0, centre + 22.0, 361.0])
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return image, ocr


def test_plain_columns_are_not_called_stacked():
    image, ocr = _plain_chart()
    stage, stacked = _read(image, ocr)
    assert stacked is None  # the stage only carries charts the kind detector calls stacked
    # and the detector itself says plain, hands high
    region = stage.plot_region
    assert region is not None
    verdict = read_stacked_bars(image, ocr, stage.roles, region, "vertical", stage.calibration)
    assert verdict.kind == "plain"
    assert verdict.confidence >= 0.5


def _grouped_chart() -> tuple[np.ndarray, object]:
    """Clustered pairs per category, the grouped kind: two side-by-side colours."""

    image = np.full((400, 640, 3), 255, np.uint8)
    left, top, right, bottom = 80.0, 60.0, 560.0, 330.0
    per_unit = (bottom - top) / 50.0
    pairs = [(140.0, (40.0, 30.0)), (260.0, (22.0, 41.0)), (380.0, (35.0, 24.0)), (500.0, (18.0, 33.0))]
    for centre, (first, second) in pairs:
        image[int(bottom) - int(first * per_unit) : int(bottom), int(centre) : int(centre) + 22] = (
            60,
            60,
            240,
        )
        image[int(bottom) - int(second * per_unit) : int(bottom), int(centre) + 26 : int(centre) + 48] = (
            70,
            200,
            40,
        )
    image[int(top) : int(bottom) + 1, int(left)] = 0
    image[int(bottom), int(left) : int(right) + 1] = 0
    texts: list[str] = []
    boxes: list[list[float]] = []
    for value in (0, 10, 20, 30, 40, 50):
        row = bottom - value * per_unit
        texts.append(str(value))
        boxes.append([36.0, row - 8.0, 72.0, row + 8.0])
    for index, (centre, _) in enumerate(pairs):
        texts.append(LABELS[index])
        boxes.append([centre - 40.0, 342.0, centre + 40.0, 361.0])
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return image, ocr


def test_clustered_pairs_are_called_grouped_and_left_to_their_own_reader():
    image, ocr = _grouped_chart()
    stage, stacked = _read(image, ocr)
    assert stacked is None
    region = stage.plot_region
    assert region is not None
    verdict = read_stacked_bars(image, ocr, stage.roles, region, "vertical", stage.calibration)
    assert verdict.kind == "grouped"
    assert verdict.confidence >= 0.6


def test_an_unscaled_chart_with_printed_totals_is_read_off_those():
    """No calibration at all: the printed column totals are the axis (``axis_source`` printed)."""

    image, ocr = _stacked_chart(totals=True)
    # the plot box the chart was drawn with stands in for the region detector's verdict
    region = PlotRegion(box=OcrBox(left=80.0, top=60.0, right=560.0, bottom=330.0), confidence=1.0)
    stage = analyze_ocr_cv(image, ocr, "bar_chart", detect_bars(image))
    verdict = read_stacked_bars(image, ocr, stage.roles, region, "vertical", YCalibrationResult())
    assert verdict.kind == "stacked"
    assert verdict.axis_source == "printed"
    for column, label in zip(verdict.columns, LABELS, strict=True):
        assert column.label == label
        assert column.printed_total == 40.0
        for band, name in zip(column.bands, ("A", "B", "C"), strict=True):
            assert band.value is not None
            assert abs(band.value - VALUES[name][LABELS.index(label)]) <= 1.0


def test_without_bars_there_is_no_stacked_reading():
    blank = np.full((400, 640, 3), 255, np.uint8)
    ocr = normalize_ocr_output(["Nothing here"], [0.99], [[10.0, 10.0, 200.0, 30.0]])
    stage = analyze_ocr_cv(blank, ocr, "bar_chart", detect_bars(blank))
    assert stage.stacked_bars is None
    assert "stacked bars" in stage.unsupported_scope
