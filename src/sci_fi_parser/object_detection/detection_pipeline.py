"""Detection pipeline helpers for OCR and chart element extraction.

This module coordinates computer vision and OCR for images contained in an
`ImageSet`. It exposes a small set of utilities used by higher-level
processing: extracting OCR and CV results from images, matching detected
bars with OCR bounding boxes, formatting results for storage, and running
the whole pipeline over an `ImageSet` in batches.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import cv2

from sci_fi_parser.image_io import read_bgr
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.bars import detect_bars
from sci_fi_parser.object_detection.computer_vision.panels import crop_ocr, split_panels
from sci_fi_parser.object_detection.computer_vision.risk import series_doubts, series_view
from sci_fi_parser.object_detection.computer_vision.table_gate import TableGateDecision, detect_table_page
from sci_fi_parser.object_detection.models import (
    ChartRisk,
    ChartType,
    LineSeries,
    OcrCvStageResult,
    OcrOutput,
    SeriesPoint,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output, parse_numeric_token
from sci_fi_parser.object_detection.ocr import Ocr
from sci_fi_parser.schema import ImageSet

SUPPORTED_CHARTS: tuple[ChartType, ...] = ("bar_chart", "line_chart", "pie_chart")
_TITLE_MIN_CONFIDENCE = 0.98
# A printed end value and the measured one agree within this share of the axis span.
_VERIFIED_SHARE = 0.015
# Line and bar charts always print numbers (axis ticks or values); with none in the OCR
# the image is almost surely a signature or logo the classifier mistook for a chart.
# On 303 cached SEC-filing line and bar charts, 4 had no digit: 3 logos or banners and
# one unlabelled sparkline. Pies are exempt: their labels can sit outside the image.
_NEEDS_DIGITS: tuple[ChartType, ...] = ("bar_chart", "line_chart")
_NON_CHART_LABELS = ("signature", "logo")
# Hints go to the model up to this many characters in all.
_HINT_CHARACTERS = 1500


@dataclass
class OcrExtractionResult:
    """Container for OCR and CV extraction results for a single image.

    Attributes:
        image_name: The filename of the processed image.
        chart_type: Normalized classifier chart type.
        element_candidates: Raw chart-family-specific element proposals.
        ocr_result: Canonical typed OCR output.
        element_ocr_matches: Tuples linking bar candidates to OCR boxes that
            overlap it.
    """

    image_name: str
    chart_type: ChartType
    element_candidates: object
    ocr_result: OcrOutput
    element_ocr_matches: object
    stage_result: OcrCvStageResult | None = None
    # Whole-chart doubt, copied from the stage (which scored it) for callers that read
    # only this container; None before a chart risk model has been trained.
    chart_risk: ChartRisk | None = None
    # Table-page gate decision (chart-classed images only): when it says is_table,
    # the row was routed away from chart reading (stage_result is None) because the
    # image is most likely a table misfiled into a chart class. Always present for
    # supported chart classes; None for anything else.
    table_gate: TableGateDecision | None = None
    # True when a line or bar chart's OCR holds no digit: no CV was run (stage_result
    # is None) because the image is most likely a signature or logo.
    non_chart: bool = False
    # A page holding several charts: one (left, top, right, bottom) box and stage result per
    # chart panel, each read in its own crop; stage_result is then None.
    panel_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    panel_stages: list[OcrCvStageResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a JSON-safe stage payload for ImageSet storage."""

        payload = asdict(self)
        payload["ocr_result"] = self.ocr_result.model_dump(mode="json")
        payload["stage_result"] = self.stage_result.model_dump(mode="json") if self.stage_result else None
        payload["chart_risk"] = self.chart_risk.model_dump(mode="json") if self.chart_risk else None
        payload["table_gate"] = self.table_gate.to_dict() if self.table_gate else None
        payload["panel_stages"] = [stage.model_dump(mode="json") for stage in self.panel_stages]
        if self.panel_stages:
            payload["cv_result"] = panels_cv_result(self.panel_stages, self.panel_boxes)
        else:
            payload["cv_result"] = cv_result(self.stage_result) if self.stage_result else None
        return payload


def extract_ocr_data(
    paths: list[tuple[str, Path, ChartType]], ocr: Ocr, hints: Mapping[str, Sequence[str]] | None = None
) -> list[OcrExtractionResult]:
    """Run CV and OCR on a list of images.

    Args:
        paths: Tuples of image ID, path, and normalized chart type.
        ocr: Reusable OCR instance.
        hints: Optional text found around each chart in its document, by image ID.

    Returns:
        A list of `OcrExtractionResult` instances, in the same order as
        `paths`, containing chart-family-specific candidates, OCR output, and
        any applicable element/OCR associations.
    """
    results = []

    for image in paths:
        image_id, image_path, chart_type = image
        image_array = cv2.imread(str(image_path))
        if image_array is None:  # GIF and other formats OpenCV cannot read
            image_array = read_bgr(image_path)
        if image_array is None:
            raise ValueError(f"could not read image: {image_path}")

        ocr.read_image(image_array)
        ocr_result = ocr.run_ocr()

        # Chart-classed images pass the table gate first: performance tables misfiled
        # into a chart class are routed away from chart reading (their OCR tokens are
        # exactly what a future table reader needs), instead of failing as charts.
        table_gate = None
        if chart_type in SUPPORTED_CHARTS:
            table_gate = detect_table_page(image_array, tokens=ocr_result.tokens)
        if table_gate is not None and table_gate.is_table:
            results.append(
                OcrExtractionResult(
                    image_name=image_path.name,
                    chart_type=chart_type,
                    element_candidates=[],
                    ocr_result=ocr_result,
                    element_ocr_matches=[],
                    stage_result=None,
                    chart_risk=None,
                    table_gate=table_gate,
                )
            )
            continue

        if chart_type in _NEEDS_DIGITS and not any(
            any(ch.isdigit() for ch in token.original_text) for token in ocr_result.tokens
        ):
            results.append(
                OcrExtractionResult(
                    image_name=image_path.name,
                    chart_type=chart_type,
                    element_candidates=[],
                    ocr_result=ocr_result,
                    element_ocr_matches=[],
                    non_chart=True,
                )
            )
            continue

        panels = split_panels(image_array, ocr_result) if chart_type in _NEEDS_DIGITS else []
        if panels:
            # a page of several charts: each panel is read on its own, in its own crop
            stages = []
            for left, top, right, bottom in panels:
                crop = image_array[top:bottom, left:right]
                panel_ocr = crop_ocr(ocr_result, (left, top, right, bottom))
                elements = detect_bars(crop) if chart_type == "bar_chart" else []
                stages.append(
                    analyze_ocr_cv(crop, panel_ocr, chart_type, elements, (hints or {}).get(image_id, ()))
                )
            results.append(
                OcrExtractionResult(
                    image_name=image_path.name,
                    chart_type=chart_type,
                    element_candidates=[],
                    ocr_result=ocr_result,
                    element_ocr_matches=[],
                    table_gate=table_gate,
                    panel_boxes=panels,
                    panel_stages=stages,
                )
            )
            continue

        element_candidates = detect_bars(image_array) if chart_type == "bar_chart" else []

        element_ocr_matches = match_bars_and_ocr(element_candidates, ocr_result)
        stage_result = analyze_ocr_cv(
            image_array, ocr_result, chart_type, element_candidates, (hints or {}).get(image_id, ())
        )

        results.append(
            OcrExtractionResult(
                image_name=image_path.name,
                chart_type=chart_type,
                element_candidates=element_candidates,
                ocr_result=ocr_result,
                element_ocr_matches=element_ocr_matches,
                stage_result=stage_result,
                chart_risk=stage_result.chart_risk,
                table_gate=table_gate,
            )
        )

    return results


def match_bars_and_ocr(bars: list, ocr_result: OcrOutput | dict) -> list:
    """Associate detected bars with OCR bounding boxes.

    The function iterates over detected `bars` and finds OCR bboxes from
    `ocr_json` that spatially overlap each bar horizontally. OCR results
    with confidence lower than 0.90 are ignored.

    Args:
        bars: A list of bar candidate objects, each expected to have a
            `bbox` attribute with `x` and `right` attributes.
        ocr_result: Canonical OCR output. Legacy parallel arrays are normalized
            before matching for compatibility with persisted inputs.

    Returns:
        A list of tuples `(bar, matching_bboxes)` where `matching_bboxes`
        is a list of OCR bboxes that overlap the bar horizontally.
    """
    if isinstance(ocr_result, dict):
        ocr_result = normalize_ocr_output(
            ocr_result.get("labels", [""] * len(ocr_result.get("bbox", []))),
            ocr_result.get("confidence", []),
            ocr_result.get("bbox", []),
        )

    linked = []
    for bar in bars:
        left = bar.bbox.x
        right = bar.bbox.right
        matching_ocr = []
        for token in ocr_result.tokens:
            if token.confidence < 0.90:
                continue
            bbox = token.box
            if (bbox.left <= left and bbox.right >= right) or (bbox.left >= left and bbox.right <= right):
                matching_ocr.append(bbox.model_dump(mode="json"))
        linked.append((bar, matching_ocr))

    return linked


def _axis_summary(calibration: YCalibrationResult, role: str) -> dict:
    """One axis's scale and labelled range; a range with no fit has no pixel scale."""

    return {
        "role": role,
        "scale": calibration.scale if calibration.succeeded else None,
        "range": calibration.visible_labeled_range,
        "slope": calibration.slope,
        "intercept": calibration.intercept,
    }


def _round_value(point: SeriesPoint, calibration: YCalibrationResult) -> float:
    """Round to a tenth of one pixel's worth of value, so no measured digit is lost."""

    step = abs(calibration.value_at(point.pixel_y + 1.0) - point.value) / 10.0  # type: ignore[operator]
    return round(point.value, max(0, math.ceil(-math.log10(step)))) if step > 0 else point.value


def _proposed_points(stage: OcrCvStageResult) -> dict | None:
    """One (x, value) pair per label column the traced series reaches.

    Every data point of a single-series line chart sits on one of its label ticks
    (measured on the Benetech annotations), so the trace read at each label's column,
    mapped through the value calibration, is the series' proposed data. Labels the
    trace does not reach get no proposal: the drawn line is absent there, and a wrapped
    label's tokens are joined per column.
    """

    trace = stage.series_trace
    if trace is None or stage.line_series is None:
        return None
    points = [
        {
            "x": point.x,
            "value": _round_value(point, stage.calibration),
            "source": "traced line at the label's column",
        }
        for point in stage.line_series.points
    ]
    box = stage.plot_region.box if stage.plot_region is not None else None
    return {
        "plot_box": box.model_dump(mode="json") if box else None,
        "traced_columns": [trace.x_start, trace.x_end],
        "trace_confidence": round(trace.confidence, 3),
        "proposed_points": points,
        "guidance": (
            "The series was traced from the drawn line inside the plot box. Each proposed "
            "value is the trace at its label tick's column, mapped through the value-axis "
            "scale; labels without a proposal have no traced line at their column. Prefer "
            "clearly printed data labels where present, otherwise use these values. Only "
            "single-series line charts are traced."
        ),
    }


def _series_name(stage: OcrCvStageResult) -> str:
    """The y-axis title: the tallest other text left of the value ticks and alongside the plot.

    Rotated titles are often misread ("Freqncy"). On dev a title read with confidence of
    at least 0.98 matched the annotated one in 15 of 16 charts, below that in 3 of 63, so
    a doubtful read gives no name.
    """

    roles = {assignment.token_id: assignment.role for assignment in stage.roles.assignments}
    ticks = [token.box.left for token in stage.ocr.tokens if roles[token.token_id] == "y_tick"]
    box = stage.plot_region.box if stage.plot_region else None
    if box is None:
        return "series"
    edge = min(ticks, default=box.left)
    titles = [
        token
        for token in stage.ocr.tokens
        if roles[token.token_id] == "other"
        and token.box.right <= edge
        and box.top <= token.box.center_y <= box.bottom
    ]
    title = max(titles, key=lambda token: token.box.height, default=None)
    if title is None or title.confidence < _TITLE_MIN_CONFIDENCE:
        return "series"
    return title.original_text.strip()


def _texts(stage: OcrCvStageResult, role: str) -> list[str]:
    """Printed text of the tokens with a role, top to bottom."""

    roles = {assignment.token_id: assignment.role for assignment in stage.roles.assignments}
    ordered = sorted(stage.ocr.tokens, key=lambda token: (token.box.center_y, token.box.left))
    return [token.original_text for token in ordered if roles[token.token_id] == role]


def series_verified(stage: OcrCvStageResult) -> bool:
    """Whether a multi-series chart checks itself: every line named, every end value agreed.

    A chart that prints each line's end value says what the tracer should have measured
    there. When every series has a legend name and its measured end is within
    ``_VERIFIED_SHARE`` of the axis span of the printed one, lines, scale and names fit
    together, which they do not by accident. A printed end value left without a line
    means a line was missed, and the chart is not verified.
    """

    span = stage.calibration.visible_labeled_range
    if not stage.series or span is None or span[1] <= span[0]:
        return False
    return all(
        one.name
        and one.points
        and one.end_label is not None
        and not one.diagnostics.get("end_labels_unpaired")
        and abs(one.diagnostics.get("end_measured", float("inf")) - one.end_label)
        <= _VERIFIED_SHARE * (span[1] - span[0])
        for one in stage.series
    )


def cv_result(stage: OcrCvStageResult) -> dict:
    """The CV stage's own answer for a line chart, and whether an LLM should still look at it.

    Each answer also names its ``reader`` ("pie", "value_bars", "range_bars", "labelled_bars",
    "multi_series" or "line_series") and says whether it is ``verified``: checked against
    independent evidence on the chart (printed values matching the drawing, or several series
    checking out together). Readings off the axis alone are not verified, however good.

    ``chart_data`` validates as ``ChartData`` and carries the measured values at full
    precision; it is ``None`` when no point was read. A chart with one series needs the
    series risk model to be let off the LLM; one with several needs to verify itself
    (``series_verified``), and has no probability. A pie's values are its printed shares,
    one series named "share", let off when the shares check against the drawing. A bar
    chart that prints a percentage beside every bar is read the same way, as one series
    named "value", let off when the bars are as long as their values say. Upright bars
    read off the y axis (when the printed values do not verify) are one series named by the
    y title; nothing checks them yet, so they still ask for an LLM.
    """

    if stage.pie is not None:
        points = [{"x": one.label, "y": one.value} for one in stage.pie.slices]
        return {
            "chart_data": {
                "chart_type": "pie",
                "log_scale": False,
                "series": [{"name": "share", "points": points}],
            }
            if points
            else None,
            "needs_llm": not stage.pie.verified,
            "probability": None,
            "reader": "pie",
            "verified": stage.pie.verified,
        }
    # a verified reading of the printed values wins, unless the axis reading found more bars (a
    # few printed values paired with slanted labels can pass the check by chance)
    labelled = stage.labelled_bars
    if stage.value_bars is not None and not (
        labelled
        and labelled.verified
        and len(labelled.bars) >= sum(bar.drawn for bar in stage.value_bars.bars)
    ):
        names = stage.value_bars.series_names
        series = []
        for index in sorted({bar.series for bar in stage.value_bars.bars}):
            name = names[index] if index < len(names) and names[index] else None
            series.append(
                {
                    "name": name or (_series_name(stage) if len(names) <= 1 else f"series {index + 1}"),
                    "points": [
                        {
                            "x": bar.label if bar.label or bar.position is None else bar.position,
                            "y": bar.value,
                        }
                        for bar in stage.value_bars.bars
                        if bar.series == index
                    ],
                }
            )
        return {
            "chart_data": {
                "chart_type": "grouped_bar" if len(series) > 1 else "vertical_bar",
                "log_scale": stage.calibration.scale == "log",
                "series": series,
            },
            "needs_llm": True,
            "probability": None,
            "reader": "value_bars",
            "verified": False,
        }
    if stage.range_bars is not None and not (labelled and labelled.verified):
        ranges = stage.range_bars
        name = ranges.range_name or "range"

        def at(bar):
            return bar.label if bar.label or bar.position is None else bar.position

        series = [
            {"name": f"{name} (low)", "points": [{"x": at(bar), "y": bar.low} for bar in ranges.bars]},
            {"name": f"{name} (high)", "points": [{"x": at(bar), "y": bar.high} for bar in ranges.bars]},
        ]
        marked = [bar for bar in ranges.bars if bar.mark is not None]
        if marked:
            series.append(
                {
                    "name": ranges.mark_name or "marker",
                    "points": [{"x": at(bar), "y": bar.mark} for bar in marked],
                }
            )
        return {
            "chart_data": {"chart_type": "vertical_bar", "log_scale": False, "series": series},
            "needs_llm": True,
            "probability": None,
            "reader": "range_bars",
            "verified": False,
        }
    if stage.labelled_bars is not None:
        points = [{"x": bar.label, "y": bar.value} for bar in stage.labelled_bars.bars]
        return {
            "chart_data": {
                "chart_type": "vertical_bar" if stage.labelled_bars.vertical else "horizontal_bar",
                "log_scale": False,
                "series": [{"name": "value", "points": points}],
            },
            "needs_llm": not stage.labelled_bars.verified,
            "probability": None,
            "reader": "labelled_bars",
            "verified": stage.labelled_bars.verified,
        }
    if stage.series:
        return {
            "chart_data": {
                "chart_type": "line",
                "log_scale": stage.calibration.scale == "log",
                "series": [
                    {
                        "name": one.name or f"series {index}",
                        "points": [{"x": point.x, "y": point.value} for point in one.points],
                    }
                    for index, one in enumerate(stage.series, start=1)
                ],
            },
            "needs_llm": not series_verified(stage),
            "probability": None,
            "reader": "multi_series",
            "verified": series_verified(stage),
        }
    series = stage.line_series
    risk = series.risk if series else None
    chart_data = None
    if series is not None and series.points:
        chart_data = {
            "chart_type": "line",
            "log_scale": stage.calibration.scale == "log",
            "series": [
                {
                    "name": _series_name(stage),
                    "points": [{"x": point.x, "y": point.value} for point in series.points],
                }
            ],
        }
    return {
        "chart_data": chart_data,
        "needs_llm": risk.needs_llm if risk else True,
        "probability": risk.probability if risk else None,
        "reader": "line_series" if chart_data else "none",
        "verified": False,
    }


def panels_cv_result(
    stages: Sequence[OcrCvStageResult], boxes: Sequence[tuple[int, int, int, int]] = ()
) -> dict:
    """``cv_result`` for a page of several charts: ``panels`` holds each panel's chart data in
    reading order; ``chart_data`` is the first panel that was read, for callers that take one
    chart per image. An LLM is wanted if any panel wants one. ``panel_boxes`` holds each panel's
    (left, top, right, bottom) in the image."""

    results = [cv_result(stage) for stage in stages]
    charts = [result["chart_data"] for result in results]
    first = next((k for k, chart in enumerate(charts) if chart), None)
    return {
        "chart_data": charts[first] if first is not None else None,
        "panels": charts,
        "panel_boxes": [list(box) for box in boxes],
        "needs_llm": any(result["needs_llm"] for result in results),
        "probability": None,
        "reader": results[first]["reader"] if first is not None else "none",
        "verified": results[first]["verified"] if first is not None else False,
        "panel_readers": [result["reader"] for result in results],
        "panel_verified": [result["verified"] for result in results],
    }


def _chart_risk_fields(stage: OcrCvStageResult) -> dict:
    """The chart-level doubt as JSON fields, and what to do about it.

    Emitted only when a chart risk model scored the chart, so an installation without the
    weights keeps its old output; the pie path never scores one.
    """

    if stage.chart_risk is None:
        return {}
    fields: dict = {"chart_risk": stage.chart_risk.model_dump(mode="json")}
    if stage.chart_risk.needs_review:
        fields["chart_guidance"] = (
            "This chart's reading may be partly wrong: check the axes, labels and series"
            " against the image before trusting the data"
        )
    return fields


def _series_context(stage: OcrCvStageResult) -> dict:
    """Compact evidence for a line chart with a measured series: axes, text, points and doubts."""

    assert stage.line_series is not None
    view = series_view(stage)
    calibration = stage.calibration
    risk = stage.line_series.risk
    return {
        "chart_type": stage.chart_type,
        "image_size": [stage.image_width, stage.image_height],
        "y_axis": {
            "scale": calibration.scale if calibration.succeeded else None,
            "range": calibration.visible_labeled_range,
            "tick_labels": _texts(stage, "y_tick")[::-1],
        },
        "x_axis": {
            "labels": view["labels"],
            "numeric": all(parse_numeric_token(label) is not None for label in view["labels"]),
        },
        "other_text": _texts(stage, "other"),
        **_chart_risk_fields(stage),
        **({"text_around_chart": _hint_text(stage)} if stage.hints else {}),
        "measured_series": {
            "points": [[point.x, _round_value(point, calibration)] for point in stage.line_series.points],
            "labels_without_point": view["missing"],
            "needs_review": risk.needs_llm if risk else True,
            "doubts": series_doubts(stage),
        },
    }


def _hint_text(stage: OcrCvStageResult) -> list[str]:
    """The caller's hints, cut to what a prompt can carry."""

    kept, room = [], _HINT_CHARACTERS
    for hint in stage.hints:
        if room <= 0:
            break
        kept.append(hint[:room])
        room -= len(kept[-1])
    return kept


def _drawn(one: LineSeries) -> str:
    """How a series is drawn, in words a model can match against the image."""

    blue, green, red = one.colour or (0, 0, 0)
    pattern = "solid" if (one.duty or 1.0) > 0.9 else "dashed" if (one.duty or 1.0) > 0.6 else "dotted"
    return f"{pattern} #{red:02x}{green:02x}{blue:02x}"


def _multi_series_context(stage: OcrCvStageResult) -> dict:
    """Compact evidence for a line chart with several measured series."""

    calibration = stage.calibration
    return {
        "chart_type": stage.chart_type,
        "image_size": [stage.image_width, stage.image_height],
        "y_axis": {
            "scale": calibration.scale if calibration.succeeded else None,
            "range": calibration.visible_labeled_range,
            "tick_labels": _texts(stage, "y_tick")[::-1],
        },
        "x_axis": {"labels": _texts(stage, "x_label")},
        "other_text": _texts(stage, "other"),
        **_chart_risk_fields(stage),
        **({"text_around_chart": _hint_text(stage)} if stage.hints else {}),
        "measured_series": [
            {
                "name": one.name,
                "drawn": _drawn(one),
                "points": [[point.x, _round_value(point, calibration)] for point in one.points],
                "printed_end_value": one.end_label,
            }
            for one in stage.series
        ],
        "needs_review": not series_verified(stage),
    }


def _pie_context(stage: OcrCvStageResult) -> dict:
    """Compact evidence for a pie chart: the entries read, and what the drawing says of them."""

    assert stage.pie is not None
    pie = stage.pie
    return {
        "chart_type": stage.chart_type,
        "image_size": [stage.image_width, stage.image_height],
        "text": [token.original_text for token in stage.ocr.tokens],
        **({"text_around_chart": _hint_text(stage)} if stage.hints else {}),
        "measured_series": {
            "points": [[one.label, one.value] for one in pie.slices],
            "printed_total": round(pie.total, 2),
            "drawn_shares": pie.drawn_shares,
            "shares_measured_not_printed": [one.label for one in pie.slices if not one.printed],
            "shares_without_a_drawn_slice": [
                one.label for one in pie.slices if pie.agreement is not None and one.measured is None
            ],
            "labels_from_text_around_chart": pie.from_hints,
            "needs_review": not pie.verified,
        },
    }


def format_ocr_output(result: OcrExtractionResult) -> str:
    """Create structured OCR/CV evidence for the VLM without claiming final data."""

    if result.stage_result is None:
        return ""
    stage = result.stage_result
    if stage.pie is not None:
        return json.dumps(_pie_context(stage), ensure_ascii=False, separators=(",", ":"))
    if stage.series:
        return json.dumps(_multi_series_context(stage), ensure_ascii=False, separators=(",", ":"))
    if (
        stage.chart_type == "line_chart"
        and stage.line_series is not None
        and stage.line_series.points
        and stage.series_trace is not None
        and stage.plot_region is not None
    ):
        return json.dumps(_series_context(stage), ensure_ascii=False, separators=(",", ":"))
    assignments = {assignment.token_id: assignment for assignment in stage.roles.assignments}
    tokens = [
        {
            "token_id": token.token_id,
            "text": token.original_text,
            "normalized_text": token.normalized_text,
            "confidence": round(token.confidence, 3),
            "bbox": token.box.model_dump(mode="json"),
            "parsed_number": token.parsed_number.model_dump(mode="json") if token.parsed_number else None,
            "role": assignments[token.token_id].role,
            "role_confidence": round(assignments[token.token_id].confidence, 3),
            "role_reason": assignments[token.token_id].reason,
        }
        for token in stage.ocr.tokens
    ]
    selected_y = next(
        (
            candidate
            for candidate in stage.roles.y_candidates
            if candidate.candidate_id == stage.roles.selected_y_candidate_id
        ),
        None,
    )
    selected_x = next(
        (
            candidate
            for candidate in stage.roles.x_candidates
            if candidate.candidate_id == stage.roles.selected_x_candidate_id
        ),
        None,
    )
    fit = f"slope * pixel_{stage.value_axis} + intercept"
    context = {
        "scope": "OCR/CV evidence only; VLM remains responsible for final ChartData",
        "coordinate_system": "pixel coordinates with origin at the image's top-left",
        "chart_type": stage.chart_type,
        "image_size": {"width": stage.image_width, "height": stage.image_height},
        "ocr_tokens": tokens,
        "initial_elements": [element.model_dump(mode="json") for element in stage.initial_elements],
        "axis_roles": {
            "confidence": round(stage.roles.confidence, 3),
            "abstention": stage.roles.abstention_reason,
            "x_abstention": stage.roles.x_abstention_reason,
            "y_abstention": stage.roles.y_abstention_reason,
            "winner_runner_up_margin": stage.roles.winner_runner_up_margin,
            "selected_x_candidate": selected_x.model_dump(mode="json") if selected_x else None,
            "selected_y_candidate": selected_y.model_dump(mode="json") if selected_y else None,
        },
        "value_axis": stage.value_axis,
        "axes": {
            calibration.value_axis: _axis_summary(calibration, role)
            for calibration, role in ((stage.calibration, "value"), (stage.label_calibration, "label"))
        },
        "y_calibration": stage.calibration.model_dump(mode="json"),
        "axis_risk": stage.axis_risk.model_dump(mode="json") if stage.axis_risk else None,
        "axis_guidance": (
            "These axis readings are likely wrong: read the axes from the image and prefer it"
            if stage.axis_risk and stage.axis_risk.needs_review
            else None
        ),
        **_chart_risk_fields(stage),
        "series_evidence": _proposed_points(stage),
        "measured_series": (
            {
                "points": [[bar.label, bar.value] for bar in stage.labelled_bars.bars],
                "source": "the percentage printed beside each bar, paired with the label on its row",
                "needs_review": not stage.labelled_bars.verified,
            }
            if stage.labelled_bars is not None
            else None
        ),
        "calibration_guidance": (
            f"When calibration succeeded, value = {fit} on a linear axis and "
            f"value = 10^({fit}) on a log axis, where equal distances are equal ratios, so set "
            "log_scale when the value axis is log"
            + (
                " (horizontal value axis; pixel_y fields hold x coordinates, y_tick roles are value ticks)"
                if stage.value_axis == "x"
                else ""
            )
            + ". Extracted values should normally remain near the visible or extrapolated range, but "
            "clearly printed data labels are stronger evidence."
        ),
        "unsupported_scope": stage.unsupported_scope,
        **({"text_around_chart": _hint_text(stage)} if stage.hints else {}),
    }
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def start_ocr(image_set: ImageSet, ocr: Ocr, hints: Mapping[str, Sequence[str]] | None = None) -> None:
    """Run OCR + CV pipeline over an `ImageSet` and persist results.

    The function processes images in `image_set` by chart type defined in
    `SUPPORTED_CHARTS`. For each image it runs applicable chart-family CV and
    OCR, formats a compact result string, and saves both
    the compact string and the raw extraction as a dictionary using
    `ImageSet`'s storage methods.

    Args:
        image_set: An `ImageSet` instance.
        ocr: Reusable OCR instance.
        hints: Optional text found around each chart in its document (a caption, the
            lines before and after it, a table beside it), by image ID. Nothing depends
            on it; where given, it supplies the labels of a pie that carries none and
            goes to the model with the rest of the evidence.

    Side effects:
        Updates the provided `image_set` by adding OCR/CV results for
        processed images. A line or bar chart whose OCR holds no digit is
        relabelled "signature" or "logo" and gets no CV.
    """
    chart_ids = image_set.filter_by_type(list(SUPPORTED_CHARTS))
    image_paths = [
        (
            image_id,
            image_set.get_image_path(image_id),
            cast(ChartType, image_set.get_classification_result(image_id)),
        )
        for image_id in chart_ids
    ]
    results = extract_ocr_data(image_paths, ocr, hints)
    for image_id, result in zip(chart_ids, results, strict=True):
        if result.non_chart:
            # Relabel so later stages skip it: whichever of signature or logo the
            # classifier preferred.
            scores = image_set.get_classification_raw(image_id) or {}
            label = max(_NON_CHART_LABELS, key=lambda name: scores.get(name, 0.0))
            image_set.add_classification_result(image_id, label)
        image_set.add_ocrcv_result(image_id, format_ocr_output(result))
        image_set.add_ocrcv_raw(image_id, result.to_dict())
