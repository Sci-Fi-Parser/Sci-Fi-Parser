"""Axis recognition benchmark on the real ("extracted") Benetech charts; no VLM is involved.

Benetech annotates every tick label with its text and polygon, so each axis can be
scored against what is printed on the chart. A predicted token belongs to the tick
whose polygon contains its centre. Tick values count as read when they parse to the
same number, and a parenthesized negative ("(2,000)") also counts as its annotated
absolute text ("2,000"): on the extracted charts the annotation of a negative tick
has dropped the parentheses, and its scale is only consistent with the negative
reading (measured on the dev split: the zero tick anchors the fit; series values
themselves stay positive). Labels match ignoring case, spacing and punctuation.
Many truth labels have typos ("Gutemala"), so ``tolerant`` scores also accept about
one edit in six characters. ``oracle`` mode feeds the annotated text to the
analysis, so role errors can be told apart from OCR errors.

Line charts also score the points read off the traced series (``series_*``) against
the annotated ``data-series``, matched by x label. The annotated line points lie about
0.8 px above the centre of the drawn line, relative to the gridlines. That holds on
Benetech's generated charts, whose values are exact, so it is a convention of the
dataset and not a tracing error. Scoring therefore re-reads each point
``TRUTH_LINE_OFFSET_PX`` higher; the ``_raw`` metrics skip this. The correction lives
only here, never in the product code.

Benetech also annotates the plotting area (``plot-bb``), so line charts score the
detected plot box by IoU against it, with per-edge errors and sources in each record.

Charts are split by a hash of their name. Tune on ``dev`` and report on ``test``;
looking at individual ``test`` failures turns it into a second dev set.

Paddle's raw output is cached per image and pass, so re-runs only cost the analysis
and any new OCR pass. Delete the cache after changing the OCR model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from sci_fi_parser.benchmark import rec_reread
from sci_fi_parser.benchmark.rec_reread import pipeline_cropper
from sci_fi_parser.object_detection import ocr as ocr_module
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.computer_vision.risk import axis_risk_features, series_risk_features
from sci_fi_parser.object_detection.models import ChartType, OcrOutput
from sci_fi_parser.object_detection.normalization import normalize_ocr_output, parse_numeric_token

Split = Literal["dev", "test", "all"]
OcrMode = Literal["detected", "oracle", "oracle-det"]

CHART_TYPES: dict[str, ChartType] = {
    "vertical_bar": "bar_chart",
    "horizontal_bar": "bar_chart",
    "line": "line_chart",
}
# A token centre may fall just outside a tight annotated polygon.
POLYGON_MARGIN = 2.0
CALIBRATION_SUCCESS_MAE = 0.01  # mean tick value error as a fraction of the tick span
# A row of ticks is numeric, and so has a range, when nearly all its labels are numbers.
MIN_NUMERIC_SHARE = 0.8
# Annotated line points sit this many pixels above the drawn line's centre (see above).
TRUTH_LINE_OFFSET_PX = 0.8
# A read point is on its tick when its x is within this many pixels of the annotated tick.
TICK_X_TOLERANCE_PX = 2.0
_PADDLE_FIELDS = ("rec_texts", "rec_scores", "rec_boxes", "rec_polys", "text_word", "text_word_boxes")


@dataclass(slots=True)
class Tick:
    text: str
    polygon: np.ndarray
    point: tuple[float, float]


@dataclass(slots=True)
class Chart:
    stem: str
    chart_type: str
    image_path: Path
    labels: list[Tick]
    values: list[Tick]
    value_axis: str
    text: list[dict[str, Any]]
    # The annotated plotting area (x0, y0, x1, y1), when the record carries ``plot-bb``.
    plot_box: tuple[float, float, float, float] | None
    # The series polyline in pixels and its values, for line charts.
    line_points: list[tuple[float, float]] = field(default_factory=list)
    series: list[dict[str, Any]] = field(default_factory=list)


def chart_split(stem: str) -> Split:
    return "dev" if int(hashlib.sha1(stem.encode()).hexdigest(), 16) % 2 == 0 else "test"


def _ticks(axis: dict, text_by_id: dict[int, dict]) -> list[Tick]:
    ticks = []
    for tick in axis["ticks"]:
        text = text_by_id[tick["id"]]
        polygon = text["polygon"]
        ticks.append(
            Tick(
                text=text["text"],
                polygon=np.array(
                    [[polygon[f"x{i}"], polygon[f"y{i}"]] for i in range(4)],
                    dtype=np.float32,
                ),
                point=(float(tick["tick_pt"]["x"]), float(tick["tick_pt"]["y"])),
            )
        )
    return ticks


def _numeric_ticks(ticks: list[Tick]) -> list[tuple[Tick, float]]:
    return [(tick, parsed.value) for tick in ticks if (parsed := parse_numeric_token(tick.text)) is not None]


def _truth_range(ticks: list[Tick]) -> tuple[float, float] | None:
    numeric = [value for _, value in _numeric_ticks(ticks)]
    if len(numeric) < 2 or len(numeric) < MIN_NUMERIC_SHARE * len(ticks):
        return None
    return min(numeric), max(numeric)


def truth_scale(ticks: list[Tick], axis: int) -> str | None:
    """Tell a log axis from annotated tick positions: it is a straight line only in log space."""

    numeric = _numeric_ticks(ticks)
    pixels = np.array([tick.point[axis] for tick, _ in numeric], dtype=float)
    values = np.array([value for _, value in numeric], dtype=float)
    if len(numeric) < 3 or not np.ptp(pixels) or not np.ptp(values):
        return None
    if (values <= 0).any():
        return "linear"

    def error(fitted: np.ndarray) -> float:
        residuals = fitted - np.polyval(np.polyfit(pixels, fitted, 1), pixels)
        return float(np.sqrt(np.mean(residuals**2)) / np.ptp(fitted))

    linear, log = error(values), error(np.log10(values))
    return "log" if linear > 0.02 and log < linear / 2 else "linear"


def _range_matches(predicted: tuple[float, float] | None, truth: tuple[float, float] | None) -> bool:
    return predicted is not None and truth is not None and bool(np.allclose(predicted, truth))


def _numeric_share(ticks: list[Tick]) -> float:
    return float(np.mean([parse_numeric_token(tick.text) is not None for tick in ticks])) if ticks else 0.0


def _load_chart(annotation_path: Path, record: dict, data: Path) -> Chart:
    text_by_id = {text["id"]: text for text in record["text"]}
    first, second = (_ticks(record["axes"][key], text_by_id) for key in ("x-axis", "y-axis"))
    # On horizontal bars values-type is swapped, so tell the axes apart by their text.
    labels, values = first, second
    if record["chart-type"] == "horizontal_bar" and _numeric_share(first) > _numeric_share(second):
        labels, values = second, first
    points = np.array([tick.point for tick in values] or [(0.0, 0.0)])
    box = record.get("plot-bb")
    plot_box = None
    if box is not None:
        plot_box = (box["x0"], box["y0"], box["x0"] + box["width"], box["y0"] + box["height"])
    return Chart(
        stem=annotation_path.stem,
        chart_type=record["chart-type"],
        image_path=data / "images" / f"{annotation_path.stem}.jpg",
        labels=labels,
        values=values,
        value_axis="x" if np.ptp(points[:, 0]) > np.ptp(points[:, 1]) else "y",
        text=record["text"],
        plot_box=plot_box,
        line_points=[
            (point["x"], point["y"])
            for line in record.get("visual-elements", {}).get("lines", [])
            for point in line
        ],
        series=record.get("data-series", []),
    )


def load_charts(data: Path, split: Split, *, exclude: set[str] | None = None) -> list[Chart]:
    charts = []
    for annotation_path in sorted((data / "annotations").glob("*.json")):
        if split != "all" and chart_split(annotation_path.stem) != split:
            continue
        if exclude is not None and annotation_path.stem in exclude:
            continue
        # Most of the dataset is generated; reading only the prefix would miss the fields.
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        if record["source"] == "extracted" and record["chart-type"] in CHART_TYPES:
            charts.append(_load_chart(annotation_path, record, data))
    return charts


def load_exclude_file(path: Path) -> set[str]:
    """Chart stems to exclude: a JSON list of stems, or an object with a ``stems`` list."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    stems = payload["stems"] if isinstance(payload, dict) else payload
    return {str(stem) for stem in stems}


class _CachedPaddle:
    """Stands in for ``PaddleOCR``; keeps its fields on disk, keyed by input pixels and settings."""

    def __init__(self, cache: Path, threads: int, **settings):
        self.cache, self.threads, self.settings = cache, threads, settings
        self.engine: Any = None
        self.salt = repr(sorted(settings.items())).encode()

    def predict(self, image: np.ndarray) -> list[dict]:
        digest = hashlib.sha1(self.salt + repr(image.shape).encode() + image.tobytes()).hexdigest()
        path = self.cache / digest[:2] / f"{digest}.pkl"
        if path.exists():
            cached: list[dict] = pickle.loads(path.read_bytes())
            return cached
        if self.engine is None:
            self.engine = _REAL_PADDLE(cpu_threads=self.threads, **self.settings)
        result = [{key: res.get(key) for key in _PADDLE_FIELDS} for res in self.engine.predict(image)]
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}")
        temporary.write_bytes(pickle.dumps(result))
        temporary.replace(path)
        return result


_REAL_PADDLE = ocr_module.PaddleOCR
_engine: ocr_module.Ocr | None = None
# The recogniser of a real engine built with the production settings, and the crop
# routine the installed paddleocr/paddlex pipeline uses for its own det quads; both are
# only needed by the oracle-det mode and by the padded re-read, and are created in the
# worker processes.
_rec_model: Any = None
_cropper: Any = None
_rec_reread = False


def _production_rec_model(threads: int, settings: dict) -> Any:
    """The recogniser of a real PaddleOCR engine built with the production settings."""

    engine = _REAL_PADDLE(cpu_threads=threads, **settings)
    return engine.paddlex_pipeline.text_rec_model


def _init_worker(
    cache: Path,
    threads: int,
    det_model_dir: str | Path | None = None,
    det_unclip_ratio: float | None = None,
    rec_model_dir: str | Path | None = None,
    rec_reread: bool = False,
) -> None:
    global _engine, _rec_model, _cropper, _rec_reread
    ocr_module.PaddleOCR = lambda **settings: _CachedPaddle(cache, threads, **settings)
    _engine = ocr_module.Ocr(
        det_model_dir=det_model_dir,
        det_unclip_ratio=det_unclip_ratio,
        rec_model_dir=rec_model_dir,
    )
    _rec_model = _production_rec_model(threads, dict(_engine.ocr.settings))
    _cropper = pipeline_cropper()
    _rec_reread = rec_reread


def _chart_polygons(chart: Chart) -> list[np.ndarray]:
    """Every annotated text polygon of the chart (all roles), as 4x2 float arrays."""

    return [
        np.array([[text["polygon"][f"{axis}{i}"] for axis in "xy"] for i in range(4)], dtype=np.float32)
        for text in chart.text
    ]


def _axis_aligned_boxes(polygons: list[np.ndarray]) -> list[list[float]]:
    return [[*polygon.min(axis=0).tolist(), *polygon.max(axis=0).tolist()] for polygon in polygons]


def _oracle_ocr(chart: Chart) -> OcrOutput:
    """Annotated text as if OCR had read it perfectly, with axis-aligned boxes."""

    polygons = _chart_polygons(chart)
    boxes = _axis_aligned_boxes(polygons)
    output = normalize_ocr_output([text["text"] for text in chart.text], [1.0] * len(boxes), boxes)
    for token, polygon in zip(output.tokens, polygons, strict=True):
        token.text_height = min(float(side) for side in cv2.minAreaRect(polygon)[1])
    return output


def _oracle_det_ocr(
    chart: Chart, image: np.ndarray, *, rec_model: Any, cropper: Any
) -> tuple[OcrOutput, list[dict]]:
    """Annotated polygons as boxes, each re-read by the production recogniser on its crop.

    Boxes and text heights are exactly ``_oracle_ocr``'s; the text and confidence come
    from the production recogniser applied to the crop of each polygon, made with the
    crop routine the installed paddleocr/paddlex pipeline uses for its own detections.
    This measures what a perfect detector would yield. Returns the OCR output and, per
    annotated text, what the recogniser read (for the tick-label sanity check).
    """

    polygons = _chart_polygons(chart)
    boxes = _axis_aligned_boxes(polygons)
    crops = cropper(image, polygons)
    recognitions = list(rec_model(crops, return_word_box=True))
    labels, confidences, per_text = [], [], []
    for recognition, text in zip(recognitions, chart.text, strict=True):
        recognised = recognition["rec_text"]
        if isinstance(recognised, (list, tuple)):  # return_word_box=True: (text, words)
            recognised = recognised[0]
        label, score = str(recognised), float(recognition["rec_score"])
        labels.append(label)
        confidences.append(score)
        per_text.append(
            {
                "id": text["id"],
                "role": text.get("role"),
                "annotated": text["text"],
                "recognised": label,
                "score": score,
            }
        )
    output = normalize_ocr_output(labels, confidences, boxes)
    for token, polygon in zip(output.tokens, polygons, strict=True):
        token.text_height = min(float(side) for side in cv2.minAreaRect(polygon)[1])
    return output, per_text


def _edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, 1):
        current = [row]
        for column, right in enumerate(second, 1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (left != right)))
        previous = current
    return previous[-1]


def _label_key(text: str) -> str:
    # Truth often drops accents that are printed on the chart ("Índia"), so ignore them.
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(character.casefold() for character in decomposed if character.isalnum())


def label_matches(pred: str, true: str, *, tolerant: bool) -> bool:
    pred_key, true_key = _label_key(pred), _label_key(true)
    pred_number = parse_numeric_token(pred, cautious_corrections=True)
    true_number = parse_numeric_token(true, cautious_corrections=True)
    if pred_key == true_key or (pred_number and true_number and pred_number.value == true_number.value):
        return True
    if not tolerant or true_key.isdigit():
        return False
    return _edit_distance(pred_key, true_key) <= len(true_key) // 6


def value_matches(pred: str, true: str) -> bool:
    true_number = parse_numeric_token(true, cautious_corrections=True)
    pred_number = parse_numeric_token(pred, cautious_corrections=True)
    if true_number is None or pred_number is None:
        return _label_key(pred) == _label_key(true)
    if bool(np.isclose(pred_number.value, true_number.value, rtol=1e-6, atol=1e-9)):
        return True
    # Extracted annotations record a parenthesized negative tick ("(2,000)") as its
    # absolute text ("2,000"); their scale is only consistent with the negative reading,
    # so a prediction that read the parentheses counts as right (see the module docstring).
    return bool(
        pred_number.value < 0 and np.isclose(pred_number.value, -true_number.value, rtol=1e-6, atol=1e-9)
    )


def _reading_order(tokens: list) -> list:
    """Sort tokens into lines from the top, left to right within a line."""

    lines: list[list] = []
    for token in sorted(tokens, key=lambda item: item.box.center_y):
        if lines and abs(token.box.center_y - lines[-1][-1].box.center_y) < token.box.height / 2:
            lines[-1].append(token)
        else:
            lines.append([token])
    return [token for line in lines for token in sorted(line, key=lambda item: item.box.left)]


def _assign(tokens: list, ticks: list[Tick]) -> tuple[list[list], list]:
    """Tokens per tick, by the polygon deepest around each token centre, and unmatched tokens."""

    assigned: list[list] = [[] for _ in ticks]
    extra = []
    for token in tokens:
        centre = (float(token.box.center_x), float(token.box.center_y))
        distances = [cv2.pointPolygonTest(tick.polygon, centre, True) for tick in ticks]
        if distances and max(distances) >= -POLYGON_MARGIN:
            assigned[int(np.argmax(distances))].append(token)
        else:
            extra.append(token)
    return assigned, extra


# A mean tick error as a share of the tick span; a negative prediction within this of the
# annotated absolute text is the annotation's dropped parentheses (see the module docstring).
_SIGN_FOLD_TOLERANCE = 0.05


def _calibration_error(calibration, ticks: list[Tick], axis: int, multiplier: float = 1.0) -> float | None:
    """Mean tick error as a share of the tick span, in the space the axis is straight in."""

    if not calibration.succeeded:
        return None
    pairs = _numeric_ticks(ticks)
    values = np.array([value for _, value in pairs], dtype=float)
    if len(pairs) < 2 or not np.ptp(values):
        return None
    predicted = np.array([calibration.value_at(tick.point[axis]) / multiplier for tick, _ in pairs])
    # The annotations of parenthesized negative axes are only self-consistent with the
    # negative reading (see the module docstring); compare accordingly.
    predicted = np.where(
        (predicted < 0) & (np.abs(predicted + values) <= _SIGN_FOLD_TOLERANCE * np.ptp(values)),
        values,
        predicted,
    )
    if calibration.scale == "log" and (values > 0).all():
        predicted, values = np.log10(predicted), np.log10(values)
    return float(np.mean(np.abs(predicted - values)) / np.ptp(values))


def _axis_multiplier(result) -> float:
    selected = next(
        (
            candidate
            for candidate in result.roles.y_candidates
            if candidate.candidate_id == result.roles.selected_y_candidate_id
        ),
        None,
    )
    return selected.score_components.get("axis_multiplier", 1.0) if selected else 1.0


def _box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union else 0.0


# Chart types whose predicted plot box is scored against the annotated plot-bb.
_PLOT_TYPES = ("line", "vertical_bar", "horizontal_bar")


def _plot_scores(chart: Chart, result) -> dict[str, Any]:
    """Score the predicted plot box against the annotated one (line and bar charts)."""

    if chart.plot_box is None or chart.chart_type not in _PLOT_TYPES:
        return {}
    region = result.plot_region
    if region is None:
        return {"plot_iou": 0.0, "plot_abstain": True, "plot_edge_errors": {}, "plot_edge_sources": {}}
    box = region.box
    prediction = (box.left, box.top, box.right, box.bottom)
    errors = {
        "left": prediction[0] - chart.plot_box[0],
        "top": prediction[1] - chart.plot_box[1],
        "right": prediction[2] - chart.plot_box[2],
        "bottom": prediction[3] - chart.plot_box[3],
    }
    return {
        "plot_iou": _box_iou(prediction, chart.plot_box),
        "plot_abstain": False,
        "plot_edge_errors": errors,
        "plot_edge_sources": region.edge_sources,
        "plot_confidence": region.confidence,
    }


def _line_scores(chart: Chart, result) -> dict[str, Any]:
    """Score the traced series against its annotated polyline and values (line charts).

    Every annotated series point sits on an x-tick, so its value is the calibration
    read at the traced height of that tick's column, paired with the data-series
    entry whose x matches the tick's text.
    """

    if chart.chart_type != "line" or not chart.line_points:
        return {}
    trace = result.series_trace
    series_by_key = {_series_key(str(point["x"])): float(point["y"]) for point in chart.series}
    values = [float(point["y"]) for point in chart.series]
    span = (max(values) - min(values)) if values else 0.0
    if trace is None:
        return {
            "line_found": False,
            "line_recall": 0.0,
            "line_points_truth": len(chart.line_points),
            "line_points_found": 0,
            "line_y_errors": [],
            "line_value_errors": [],
        }
    y_errors, value_errors, found = [], [], 0
    for x, true_pixel_y in chart.line_points:
        pixel_y = trace.y_at(x)
        if pixel_y is None:
            continue
        found += 1
        y_errors.append(abs(pixel_y - true_pixel_y))
        nearest = min(chart.labels, key=lambda tick: abs(tick.point[0] - x), default=None)
        if nearest is None or abs(nearest.point[0] - x) > 2.0:
            continue
        true_y = series_by_key.get(_series_key(nearest.text))
        predicted = result.calibration.value_at(pixel_y)
        if true_y is not None and predicted is not None and span:
            value_errors.append(abs(predicted - true_y) / span)
    return {
        "line_found": True,
        "line_recall": found / len(chart.line_points),
        "line_points_truth": len(chart.line_points),
        "line_points_found": found,
        "line_y_errors": y_errors,
        "line_value_errors": value_errors,
    }


def _series_key(text: str) -> str:
    return "".join(
        character for character in unicodedata.normalize("NFKD", text) if character.isalnum()
    ).casefold()


def _series_scores(chart: Chart, result) -> dict[str, Any]:
    """Score the read series points against the annotated data series, matched by x label.

    Errors are shares of the truth's value range. ``*_raw`` reads the point as it is;
    the other values re-read it ``TRUTH_LINE_OFFSET_PX`` higher. Pixel biases are the
    signed value error over the axis's value per pixel (linear axes only).
    """

    if chart.chart_type != "line" or not chart.series:
        return {}
    truth = {_series_key(str(point["x"])): float(point["y"]) for point in chart.series}
    span = max(truth.values()) - min(truth.values())
    series = result.line_series
    points = {_series_key(point.x): point for point in series.points} if series else {}
    ticks = {_series_key(tick.text): tick.point[0] for tick in chart.labels}
    calibration = result.calibration
    linear = calibration.scale == "linear" and bool(calibration.slope)
    errors: dict[str, list[float]] = {"": [], "_raw": []}
    biases: dict[str, list[float]] = {"": [], "_raw": []}
    tick_ok = 0
    matched = [key for key in truth if key in points]
    for key in matched:
        point = points[key]
        shifted = calibration.value_at(point.pixel_y - TRUTH_LINE_OFFSET_PX)
        for suffix, value in (("", shifted), ("_raw", point.value)):
            if span and value is not None:
                errors[suffix].append(abs(value - truth[key]) / span)
            if linear and value is not None:
                biases[suffix].append((value - truth[key]) / abs(calibration.slope))
        tick_ok += key in ticks and abs(point.pixel_x - ticks[key]) <= TICK_X_TOLERANCE_PX
    exact_x = len(matched) == len(chart.series) == len(points)
    risk = series.risk if series else None
    return {
        # a truth with a repeated x label cannot be matched by label, so it stays unmatched
        "series_truth": len(chart.series),
        "series_pred": len(points),
        "series_matched": len(matched),
        "series_tick_ok": tick_ok,
        "series_errors": errors[""],
        "series_errors_raw": errors["_raw"],
        "series_bias_px": biases[""],
        "series_bias_px_raw": biases["_raw"],
        "series_max_error": max(errors[""]) if errors[""] else None,
        "series_max_error_raw": max(errors["_raw"]) if errors["_raw"] else None,
        # the gate's label and its answer; a chart without points has no cv_result, so goes to an LLM
        "series_exact_x": exact_x,
        "series_ok_5": exact_x and bool(errors[""]) and max(errors[""]) <= 0.05,
        "series_risk_features": series_risk_features(result) if points else None,
        "series_needs_llm": risk.needs_llm if risk else True,
    }


def _bar_scores(chart: Chart, result) -> dict[str, Any]:
    """Score upright bars read off the y axis against the annotated data series, by x label.

    The same ``series_*`` fields as a line chart, so the summary treats both alike. Errors
    are shares of the truth's range taken from 0, since bars stand on the baseline; there is
    no pixel offset to compensate, so the compensated and raw errors are the same.
    """

    if chart.chart_type != "vertical_bar" or not chart.series:
        return {}
    truth: dict[str, float] = {}
    for point in chart.series:
        truth.setdefault(_series_key(str(point["x"])), float(point["y"]))
    # a few annotations carry a NaN value: that bar is matched by label but has no error
    finite = [value for value in truth.values() if math.isfinite(value)]
    if not finite:
        return {}
    span = max(finite) - min(min(finite), 0.0)
    bars = result.value_bars.bars if result.value_bars else []
    predicted: dict[str, Any] = {}
    for bar in bars:
        predicted.setdefault(_series_key(bar.label), bar)
    ticks = {_series_key(tick.text): tick.point[0] for tick in chart.labels}
    matched = [key for key in truth if key in predicted]
    errors = [
        abs(predicted[key].value - truth[key]) / span for key in matched if span and math.isfinite(truth[key])
    ]
    exact_x = len(matched) == len(chart.series) == len(bars)
    return {
        "series_truth": len(chart.series),
        "series_pred": len(bars),
        "series_matched": len(matched),
        "series_tick_ok": sum(
            key in ticks and abs(predicted[key].pixel_x - ticks[key]) <= TICK_X_TOLERANCE_PX
            for key in matched
        ),
        "series_errors": errors,
        "series_errors_raw": errors,
        "series_bias_px": [],
        "series_bias_px_raw": [],
        "series_max_error": max(errors) if errors else None,
        "series_max_error_raw": max(errors) if errors else None,
        "series_exact_x": exact_x,
        "series_ok_5": exact_x and bool(errors) and max(errors) <= 0.05,
        "series_risk_features": None,
        "series_needs_llm": True,
    }


def score_chart(chart: Chart, result) -> dict[str, Any]:
    """Compare one chart's selected axis tokens with its annotated ticks."""

    roles = {assignment.token_id: assignment.role for assignment in result.roles.assignments}
    tokens_by_role: dict[str, list] = defaultdict(list)
    for token in result.ocr.tokens:
        tokens_by_role[roles[token.token_id]].append(token)

    assigned_values, extra_values = _assign(tokens_by_role["y_tick"], chart.values)
    wrong_values, value_hits = [], 0
    for tick, tokens in zip(chart.values, assigned_values, strict=True):
        texts = [token.normalized_text for token in tokens]
        if len(texts) == 1 and value_matches(texts[0], tick.text):
            value_hits += 1
        else:
            wrong_values.append((tick.text, texts))
    assigned_labels, extra_labels = _assign(tokens_by_role["x_label"], chart.labels)
    wrong_labels, label_hits, tolerant_hits = [], 0, 0
    for tick, tokens in zip(chart.labels, assigned_labels, strict=True):
        text = " ".join(token.normalized_text for token in _reading_order(tokens))
        strict = label_matches(text, tick.text, tolerant=False)
        tolerant = label_matches(text, tick.text, tolerant=True)
        label_hits += strict
        tolerant_hits += tolerant
        if not tolerant:
            wrong_labels.append((tick.text, text))

    value_clean = not wrong_values and not extra_values
    labels_clean = label_hits == len(chart.labels) and not extra_labels
    labels_tolerant = tolerant_hits == len(chart.labels) and not extra_labels
    value_axis, label_axis = (0, 1) if chart.value_axis == "x" else (1, 0)
    multiplier = _axis_multiplier(result)
    error = _calibration_error(result.calibration, chart.values, value_axis, multiplier)
    value_range = _truth_range(chart.values)
    if value_range is not None:
        value_range = (value_range[0] * multiplier, value_range[1] * multiplier)
    label_range = _truth_range(chart.labels)
    return {
        "stem": chart.stem,
        "chart_type": chart.chart_type,
        "orientation_ok": result.value_axis == chart.value_axis,
        "value_axis": result.value_axis,
        "value_hits": value_hits,
        "value_truth": len(chart.values),
        "value_pred": len(tokens_by_role["y_tick"]),
        "label_hits": label_hits,
        "tolerant_hits": tolerant_hits,
        "label_truth": len(chart.labels),
        "label_pred": sum(len(tokens) > 0 for tokens in assigned_labels) + len(extra_labels),
        "value_clean": value_clean,
        "labels_clean": labels_clean,
        "labels_tolerant": labels_tolerant,
        "both_clean": value_clean and labels_clean,
        "both_tolerant": value_clean and labels_tolerant,
        "calibration_fit": result.calibration.succeeded,
        "calibration_error": error,
        "risk_features": axis_risk_features(result),
        "flagged": bool(result.axis_risk and result.axis_risk.needs_review),
        "value_range_truth": value_range,
        "value_range_ok": _range_matches(result.calibration.visible_labeled_range, value_range),
        "label_range_truth": label_range,
        "label_range_ok": _range_matches(result.label_calibration.visible_labeled_range, label_range),
        "label_calibration_error": _calibration_error(result.label_calibration, chart.labels, label_axis),
        "value_scale_truth": truth_scale(chart.values, value_axis),
        "value_scale": result.calibration.scale if result.calibration.succeeded else None,
        "label_scale_truth": truth_scale(chart.labels, label_axis),
        "label_scale": result.label_calibration.scale if result.label_calibration.succeeded else None,
        "failures": {
            "wrong_values": wrong_values,
            "extra_values": [token.normalized_text for token in extra_values],
            "wrong_labels": wrong_labels,
            "extra_labels": [token.normalized_text for token in extra_labels],
            "calibration": result.calibration.failure_reason,
        },
        **_plot_scores(chart, result),
        **_line_scores(chart, result),
        **_series_scores(chart, result),
        **_bar_scores(chart, result),
    }


def _run_chart(chart: Chart, mode: OcrMode) -> dict[str, Any]:
    image = cv2.imread(str(chart.image_path))
    if image is None:
        raise ValueError(f"could not read image: {chart.image_path}")
    started = time.perf_counter()
    per_text = None
    if mode == "oracle":
        ocr = _oracle_ocr(chart)
    elif mode == "oracle-det":
        assert _rec_model is not None and _cropper is not None
        ocr, per_text = _oracle_det_ocr(chart, image, rec_model=_rec_model, cropper=_cropper)
    else:
        assert _engine is not None
        _engine.read_image(image)
        ocr = _engine.run_ocr()
        if _rec_reread:
            assert _rec_model is not None and _cropper is not None
            ocr, _ = rec_reread.reread_tokens(ocr, image, rec_model=_rec_model, cropper=_cropper)
    ocr_ms = None if mode == "oracle" else (time.perf_counter() - started) * 1000.0
    chart_type = CHART_TYPES[chart.chart_type]
    bars = detect_bars(image) if chart_type == "bar_chart" else []
    record = score_chart(chart, analyze_ocr_cv(image, ocr, chart_type, bars))
    record["ocr_ms"] = ocr_ms
    if per_text is not None:
        record["oracle_det_texts"] = per_text
    return record


def rec_sanity(records: list[dict]) -> dict[str, Any]:
    """Exact-match share of the recogniser on annotated tick-label crops (oracle-det runs)."""

    tick_texts = [
        text
        for record in records
        for text in record.get("oracle_det_texts", [])
        if text.get("role") == "tick_label"
    ]
    exact = sum(label_matches(text["recognised"], text["annotated"], tolerant=False) for text in tick_texts)
    return {
        "tick_label_total": len(tick_texts),
        "tick_label_exact": exact,
        "tick_label_exact_share": (exact / len(tick_texts)) if tick_texts else None,
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _series_summary(records: list[dict]) -> dict[str, float | int | None]:
    def ok(key: str, share: float) -> float | None:
        # a chart is ok when every truth point is matched, none is extra, and all are close
        return _ratio(
            sum(
                record["series_matched"] == record["series_truth"] == record["series_pred"]
                and record[key] is not None
                and record[key] <= share
                for record in records
            ),
            len(records),
        )

    def pooled(key: str) -> list[float]:
        return [value for record in records for value in record[key]]

    errors, errors_raw = pooled("series_errors"), pooled("series_errors_raw")
    matched = sum(record["series_matched"] for record in records)
    accepted = [record for record in records if not record["series_needs_llm"]]
    return {
        "series_charts": len(records),
        "series_recall": _ratio(matched, sum(record["series_truth"] for record in records)),
        "series_precision": _ratio(matched, sum(record["series_pred"] for record in records)),
        "series_exact_x": _ratio(
            sum(
                record["series_matched"] == record["series_truth"] == record["series_pred"]
                for record in records
            ),
            len(records),
        ),
        "series_err": float(np.median(errors)) if errors else None,
        "series_err_p90": float(np.percentile(errors, 90)) if errors else None,
        "series_ok_2": ok("series_max_error", 0.02),
        "series_ok_5": ok("series_max_error", 0.05),
        "series_bias_px": float(np.median(pooled("series_bias_px"))) if pooled("series_bias_px") else None,
        "series_err_raw": float(np.median(errors_raw)) if errors_raw else None,
        "series_ok_2_raw": ok("series_max_error_raw", 0.02),
        "series_ok_5_raw": ok("series_max_error_raw", 0.05),
        "series_bias_px_raw": (
            float(np.median(pooled("series_bias_px_raw"))) if pooled("series_bias_px_raw") else None
        ),
        "tick_x_ok": _ratio(sum(record["series_tick_ok"] for record in records), matched),
        # the gate: charts it accepts without an LLM, and how many of those are right
        "gate_accepted": _ratio(len(accepted), len(records)),
        "gate_ok_5": _ratio(sum(record["series_ok_5"] for record in accepted), len(accepted)),
        "gate_exact_x": _ratio(sum(record["series_exact_x"] for record in accepted), len(accepted)),
    }


def summarize(records: list[dict]) -> dict[str, float | int | None]:
    def total(key: str) -> int:
        return sum(record[key] for record in records)

    numeric_labels = [record for record in records if record["label_range_truth"]]
    scales = [
        (record[f"{axis}_scale_truth"], record[f"{axis}_scale"])
        for record in records
        for axis in ("value", "label")
    ]
    true_logs = sum(truth == "log" for truth, _ in scales)
    found_logs = sum(predicted == "log" for _, predicted in scales)
    correct_logs = sum(truth == predicted == "log" for truth, predicted in scales)
    # Plot-region scoring: line and bar charts get a predicted plot box.
    plot_ious = [record["plot_iou"] for record in records if "plot_iou" in record]
    # Line-series scoring: trace recall, traced height, and mapped values.
    line_records = [record for record in records if "line_found" in record]
    line_y_errors = [error for record in line_records for error in record["line_y_errors"]]
    line_value_errors = [error for record in line_records for error in record["line_value_errors"]]
    series_records = [record for record in records if "series_truth" in record]
    series = _series_summary(series_records)
    return {
        "charts": len(records),
        "orientation": _ratio(total("orientation_ok"), len(records)),
        "value_precision": _ratio(total("value_hits"), total("value_pred")),
        "value_recall": _ratio(total("value_hits"), total("value_truth")),
        "label_precision": _ratio(total("tolerant_hits"), total("label_pred")),
        "label_recall": _ratio(total("tolerant_hits"), total("label_truth")),
        "label_recall_strict": _ratio(total("label_hits"), total("label_truth")),
        "value_axis_clean": _ratio(total("value_clean"), len(records)),
        "label_axis_clean": _ratio(total("labels_tolerant"), len(records)),
        "both_clean": _ratio(total("both_tolerant"), len(records)),
        "both_clean_strict": _ratio(total("both_clean"), len(records)),
        "calibration_fit": _ratio(total("calibration_fit"), len(records)),
        "calibration_ok": _ratio(
            sum(
                record["calibration_error"] is not None
                and record["calibration_error"] < CALIBRATION_SUCCESS_MAE
                for record in records
            ),
            len(records),
        ),
        "value_range_ok": _ratio(total("value_range_ok"), len(records)),
        "numeric_label_axes": len(numeric_labels),
        "label_range_ok": _ratio(
            sum(record["label_range_ok"] for record in numeric_labels), len(numeric_labels)
        ),
        "label_scale_ok": _ratio(
            sum(
                record["label_calibration_error"] is not None
                and record["label_calibration_error"] < CALIBRATION_SUCCESS_MAE
                for record in numeric_labels
            ),
            len(numeric_labels),
        ),
        "review_share": _ratio(total("flagged"), len(records)),
        "review_caught": _ratio(
            sum(record["flagged"] and not record["both_tolerant"] for record in records),
            sum(not record["both_tolerant"] for record in records),
        ),
        "clean_unreviewed": _ratio(
            sum(not record["flagged"] and record["both_tolerant"] for record in records),
            sum(not record["flagged"] for record in records),
        ),
        "log_axes": true_logs,
        "log_recall": _ratio(correct_logs, true_logs),
        "log_precision": _ratio(correct_logs, found_logs),
        "plot_charts": len(plot_ious),
        "plot_iou": float(np.mean(plot_ious)) if plot_ious else None,
        "plot_iou_median": float(np.median(plot_ious)) if plot_ious else None,
        "plot_ok": _ratio(sum(iou >= 0.9 for iou in plot_ious), len(plot_ious)),
        "plot_exact": _ratio(sum(iou >= 0.95 for iou in plot_ious), len(plot_ious)),
        "plot_abstain": _ratio(
            sum(record.get("plot_abstain", False) for record in records if "plot_iou" in record),
            len(plot_ious),
        ),
        "line_charts": len(line_records),
        "line_found": _ratio(sum(record["line_found"] for record in line_records), len(line_records)),
        "line_recall": _ratio(
            sum(record["line_points_found"] for record in line_records),
            sum(record["line_points_truth"] for record in line_records),
        ),
        "line_y_ok": _ratio(sum(error <= 5.0 for error in line_y_errors), len(line_y_errors)),
        "line_value_err": float(np.median(line_value_errors)) if line_value_errors else None,
        "line_value_ok": _ratio(sum(error <= 0.02 for error in line_value_errors), len(line_value_errors)),
        "ocr_ms_median": (
            float(np.median([record["ocr_ms"] for record in records if record.get("ocr_ms") is not None]))
            if any(record.get("ocr_ms") is not None for record in records)
            else None
        ),
        **series,
    }


COUNTS = ("charts", "numeric_label_axes", "log_axes", "plot_charts", "line_charts", "series_charts")


# Medians in other units than a share.
PIXELS = ("series_bias_px", "series_bias_px_raw")
MILLISECONDS = ("ocr_ms_median",)


def format_table(summaries: dict[str, dict]) -> str:
    columns = list(summaries)
    rows = [f"{'':22}" + "".join(f"{column:>16}" for column in columns)]
    for metric in next(iter(summaries.values())):
        cells = []
        for column in columns:
            value = summaries[column][metric]
            if value is None:
                cells.append("-")
            elif metric in COUNTS:
                cells.append(str(value))
            elif metric in MILLISECONDS:
                cells.append(f"{value:.1f} ms")
            else:
                cells.append(f"{value:+.2f} px" if metric in PIXELS else f"{value:.1%}")
        rows.append(f"{metric:22}" + "".join(f"{cell:>16}" for cell in cells))
    return "\n".join(rows)


def run_benchmark(
    data: Path,
    out: Path,
    *,
    split: Split = "dev",
    mode: OcrMode = "detected",
    jobs: int = 6,
    threads: int = 4,
    det_model_dir: str | Path | None = None,
    det_unclip_ratio: float | None = None,
    rec_model_dir: str | Path | None = None,
    rec_reread: bool = False,
    exclude: set[str] | None = None,
) -> dict[str, Any]:
    """Score axis recognition and write per-chart ``results.json`` to ``out``."""

    charts = load_charts(data, split, exclude=exclude)
    if not charts:
        raise ValueError(f"no extracted Benetech charts under {data}")
    cache = out / "paddle_cache"
    with ProcessPoolExecutor(
        jobs,
        initializer=_init_worker,
        initargs=(cache, threads, det_model_dir, det_unclip_ratio, rec_model_dir, rec_reread),
    ) as pool:
        records = list(pool.map(_run_chart, charts, [mode] * len(charts), chunksize=4))
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["chart_type"]].append(record)
    summaries = {name: summarize(group) for name, group in sorted(groups.items())}
    summaries["all"] = summarize(records)
    payload: dict[str, Any] = {
        "split": split,
        "mode": mode,
        "det_model_dir": str(det_model_dir) if det_model_dir is not None else None,
        "det_unclip_ratio": det_unclip_ratio,
        "rec_model_dir": str(rec_model_dir) if rec_model_dir is not None else None,
        "rec_reread": rec_reread,
        "summary": summaries,
        "charts": records,
    }
    if mode == "oracle-det":
        payload["rec_sanity"] = rec_sanity(records)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"results_{split}_{mode}.json"
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return payload


def polygon_text_angle(polygon: np.ndarray) -> float:
    """Angle of the polygon's longer side in degrees, in [0, 180)."""

    sides = (polygon[1] - polygon[0], polygon[2] - polygon[1])
    lengths = [float(np.linalg.norm(side)) for side in sides]
    along = sides[int(np.argmax(lengths))]
    return float(np.degrees(np.arctan2(along[1], along[0])) % 180.0)


def rotated_text_samples(
    charts: list[Chart], *, per_angle: int = 10, tolerance: float = 6.0, min_aspect: float = 1.5
) -> list[tuple[Chart, dict]]:
    """Annotated texts whose polygon runs at about 45° or 90° to the horizontal.

    The 90° class requires an elongated polygon (long side at least ``min_aspect`` times
    the short one), so a merely tall glyph box does not count as vertical text.
    """

    found: dict[str, list[tuple[Chart, dict]]] = {"45": [], "90": []}
    for chart in charts:
        for text in chart.text:
            polygon = np.array(
                [[text["polygon"][f"{axis}{i}"] for axis in "xy"] for i in range(4)], dtype=np.float32
            )
            sides = cv2.minAreaRect(polygon)[1]
            if min(sides) <= 0:
                continue
            aspect = max(sides) / min(sides)
            tilt = min((angle := polygon_text_angle(polygon)), 180.0 - angle)  # acute angle to horizontal
            if abs(tilt - 45.0) <= tolerance:
                found["45"].append((chart, text))
            elif abs(tilt - 90.0) <= tolerance and aspect >= min_aspect:
                found["90"].append((chart, text))
    return found["45"][:per_angle] + found["90"][:per_angle]


def render_rotated_crops(
    data: Path,
    out: Path,
    *,
    split: Split = "dev",
    per_angle: int = 10,
    rec_model: Any = None,
    cropper: Any = None,
) -> dict[str, Any]:
    """Crop rotated annotated polygons with the pipeline's crop routine and recognise them.

    Writes one PNG per crop and a ``report.json`` under ``out``. Used to confirm that the
    crops read upright and to record Benetech's polygon point order on rotated samples.
    """

    if rec_model is None:
        rec_model = ocr_module.Ocr().ocr.paddlex_pipeline.text_rec_model
    if cropper is None:
        cropper = pipeline_cropper()
    charts = load_charts(data, split)
    samples = rotated_text_samples(charts, per_angle=per_angle)
    out.mkdir(parents=True, exist_ok=True)
    images: dict[str, np.ndarray] = {}
    entries = []
    for chart, text in samples:
        if chart.stem not in images:
            image = cv2.imread(str(chart.image_path))
            if image is None:
                raise ValueError(f"could not read image: {chart.image_path}")
            images[chart.stem] = image
        image = images[chart.stem]
        polygon = np.array(
            [[text["polygon"][f"{axis}{i}"] for axis in "xy"] for i in range(4)], dtype=np.float32
        )
        angle = polygon_text_angle(polygon)
        crop = cropper(image, [polygon])[0]
        recognition = next(iter(rec_model([crop], return_word_box=True)))
        recognised = recognition["rec_text"]
        if isinstance(recognised, (list, tuple)):
            recognised = recognised[0]
        recognised = str(recognised)
        name = f"{chart.stem}_{text['id']}_{angle:.0f}deg.png"
        cv2.imwrite(str(out / name), crop)
        entries.append(
            {
                "file": name,
                "chart": chart.stem,
                "text_id": text["id"],
                "role": text.get("role"),
                "annotated": text["text"],
                "recognised": recognised,
                "score": float(recognition["rec_score"]),
                "exact": label_matches(recognised, text["text"], tolerant=False),
                "tolerant": label_matches(recognised, text["text"], tolerant=True),
                "polygon_angle": angle,
                "points": polygon.tolist(),
                "crop_shape": list(crop.shape),
            }
        )
    report = {
        "count": len(entries),
        "exact_share": (sum(entry["exact"] for entry in entries) / len(entries) if entries else None),
        "tolerant_share": (sum(entry["tolerant"] for entry in entries) / len(entries) if entries else None),
        "entries": entries,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="bench-axes", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("train_data/benetech_raw/train"))
    parser.add_argument("-o", "--out", type=Path, default=Path("reports/axes"))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--ocr-mode", choices=("detected", "oracle", "oracle-det"), default="detected")
    parser.add_argument("--jobs", type=int, default=6, help="worker processes")
    parser.add_argument("--threads", type=int, default=4, help="Paddle CPU threads per worker")
    parser.add_argument(
        "--det-model-dir",
        type=Path,
        default=None,
        help="exported text detection model to use instead of the stock one",
    )
    parser.add_argument(
        "--det-unclip-ratio",
        type=float,
        default=None,
        help="DB post-processing unclip ratio (margin around each detected polygon)",
    )
    parser.add_argument(
        "--rec-model-dir",
        type=Path,
        default=None,
        help="exported text recognition model to use instead of the stock one",
    )
    parser.add_argument(
        "--rec-reread",
        action="store_true",
        help="re-read every token from a neighbour-limited padded crop and keep the more "
        "confident read (see benchmark/rec_reread.py)",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        default=None,
        help="JSON file of chart stems to leave out (selection set S-B)",
    )
    args = parser.parse_args()
    payload = run_benchmark(
        args.data,
        args.out,
        split=args.split,
        mode=args.ocr_mode,
        jobs=args.jobs,
        threads=args.threads,
        det_model_dir=args.det_model_dir,
        det_unclip_ratio=args.det_unclip_ratio,
        rec_model_dir=args.rec_model_dir,
        rec_reread=args.rec_reread,
        exclude=load_exclude_file(args.exclude) if args.exclude is not None else None,
    )
    print(format_table(payload["summary"]))


if __name__ == "__main__":
    main()
