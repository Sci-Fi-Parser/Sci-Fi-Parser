"""Pipeline step that extracts chart data from an `ImageSet` with a VLM."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import cv2
from pydantic import ValidationError

from sci_fi_parser.image_io import read_bgr
from sci_fi_parser.schema import ImageSet
from sci_fi_parser.vlm.vlm import ChatCompletionsVLM
from sci_fi_parser.vlm.vlm_schema import ChartData

_SUPPORTED_CHARTS = ["bar_chart", "line_chart", "pie_chart"]
# In fallback mode a line chart whose every series has at most this many points counts
# as unread: CV found only a stub of the line (or an x axis it could not label).
_FALLBACK_MAX_LINE_POINTS = 4


def _needs_review(image_set: ImageSet, image_id: str) -> bool:
    raw = image_set.get_ocrcv_raw(image_id) or {}
    risk = (raw.get("stage_result") or {}).get("axis_risk") or {}
    return bool(risk.get("needs_review"))


def _cv_result(
    image_set: ImageSet, image_id: str
) -> tuple[ChartData | None, bool, float | None, list, list] | None:
    """The CV stage's (chart data, needs_llm, probability, panels, panel boxes), or None if absent
    or malformed.

    ``panels`` is the chart data of each chart on a page of several (``None`` for one not
    read), or [] for a single chart; ``panel boxes`` their (left, top, right, bottom). On a page
    of panels none of which was read, chart data is None.
    """
    cv = (image_set.get_ocrcv_raw(image_id) or {}).get("cv_result")
    if not isinstance(cv, dict) or not isinstance(cv.get("needs_llm"), bool):
        return None
    try:
        panels = [ChartData.model_validate(panel) if panel else None for panel in cv.get("panels") or []]
        boxes = [tuple(box) for box in cv.get("panel_boxes") or []]
        if panels and len(boxes) != len(panels):
            boxes = []
        chart_data = cv.get("chart_data")
        chart_data = ChartData.model_validate(chart_data) if chart_data or not panels else None
    except (ValidationError, TypeError):
        return None
    return chart_data, cv["needs_llm"], cv.get("probability"), panels, boxes


def _cv_failed(chart_class: str, chart_data: ChartData | None) -> bool:
    """True when the CV reading is missing or empty, or a line chart with only a few points per series."""
    if chart_data is None:
        return True
    counts = [len(series.points) for series in chart_data.series]
    if not any(counts):
        return True
    return chart_class == "line_chart" and max(counts) <= _FALLBACK_MAX_LINE_POINTS


def _evidence(image_set: ImageSet, image_id: str) -> dict:
    """The CV stage's account of its reading: which reader made it and whether it was checked
    against independent evidence on the chart, per panel on a page of several."""
    cv = (image_set.get_ocrcv_raw(image_id) or {}).get("cv_result") or {}
    keys = ("reader", "verified", "panel_readers", "panel_verified")
    return {key: cv[key] for key in keys if key in cv}


def _store_cv(image_set: ImageSet, image_id: str, cv: tuple, **raw) -> None:
    if cv[0] is None:
        return  # a page of panels none of which was read: nothing to store
    result = cv[0].model_dump(exclude_none=True)
    if cv[3]:
        result["panels"] = [panel.model_dump(exclude_none=True) if panel else None for panel in cv[3]]
    image_set.add_vlm_result(image_id, result)
    image_set.add_vlm_result_raw(
        image_id, {"source": "cv", "probability": cv[2], **_evidence(image_set, image_id), **raw}
    )


def _unverified(image_set: ImageSet, image_id: str) -> bool:
    """True unless the CV stage checked its reading of the chart against evidence on it."""
    cv = (image_set.get_ocrcv_raw(image_id) or {}).get("cv_result") or {}
    return cv.get("verified") is not True


def _read_failed_panels(
    image_set: ImageSet,
    image_id: str,
    cv: tuple,
    chart_class: str,
    client: ChatCompletionsVLM,
    unverified_only: bool = False,
) -> None:
    """Fallback for a page of several charts: each panel CV failed on is cropped and read alone;
    with `unverified_only`, also each panel CV read but did not verify.

    The page's OCR text is not sent, as it covers the other panels too. A panel whose request
    fails keeps its CV reading (or stays unread).
    """
    panels, boxes = list(cv[3]), cv[4]
    raw_cv = (image_set.get_ocrcv_raw(image_id) or {}).get("cv_result") or {}
    verified = list(raw_cv.get("panel_verified") or [])
    if len(verified) != len(panels):
        verified = [False] * len(panels)
    image = read_bgr(image_set.get_image_path(image_id))
    asked, errors = [], []
    with tempfile.TemporaryDirectory() as folder:
        for index, (panel, (left, top, right, bottom)) in enumerate(zip(panels, boxes, strict=True)):
            if panel is not None and not _cv_failed(chart_class, panel):
                if not unverified_only or verified[index] is True:
                    continue
            crop = Path(folder) / f"panel_{index}.png"
            cv2.imwrite(str(crop), image[top:bottom, left:right])
            try:
                parsed, _ = client.extract(crop)
                panels[index] = ChartData.model_validate(parsed)
                asked.append(index)
            except Exception as exc:
                logging.warning("VLM extraction failed for image_id=%s panel %d: %s", image_id, index, exc)
                errors.append(f"panel {index}: {exc}")
    first = next((panel for panel in panels if panel is not None), None)
    sources = [
        "vlm" if k in asked else ("cv" if panel is not None else "none") for k, panel in enumerate(panels)
    ]
    raw = {"vlm_panels": asked, "panel_sources": sources}
    if errors:
        raw["vlm_error"] = "; ".join(errors)
    _store_cv(image_set, image_id, (first, cv[1], cv[2], panels, boxes), **raw)


def start_vlm(
    image_set: ImageSet,
    vlm: ChatCompletionsVLM,
    review_vlm: ChatCompletionsVLM | None = None,
    skip_confident: bool = False,
    fallback_only: bool = False,
    unverified_only: bool = False,
) -> None:
    """Runs VLM chart extraction over every supported image in an `ImageSet`.

    For each image classified as a supported chart type, extracts chart data
    with the OCR result appended to the prompt, and stores the parsed and raw
    results back into `image_set`. Images whose extraction fails are logged
    and skipped. When the OCR/CV stage stored a valid `cv_result`, the model is
    asked to repair that measurement instead, or, with `skip_confident`, not
    asked at all if the stage says it needs no LLM.

    Args:
        image_set: Images with classification and OCR results; receives the
            VLM results.
        vlm: Client used for every chart by default.
        review_vlm: Optional stronger client for charts whose axes the OCR/CV
            stage flagged as likely wrong; only those charts pay for it.
        skip_confident: Store the CV result as is, without a request, for charts
            whose `cv_result` has `needs_llm` false.
        fallback_only: Ask the model only when CV failed: no `cv_result`, no points,
            or a line chart with at most `_FALLBACK_MAX_LINE_POINTS` points in every
            series. The model then reads the chart from scratch, with the OCR/CV
            evidence appended. Every other chart keeps its CV result as is. On a
            page of several charts each failed panel is cropped and read alone.
        unverified_only: Like `fallback_only`, but the model also reads every chart (or
            panel) whose CV reading was not verified against evidence on the chart; only
            verified CV readings are kept without a request.

    Whenever a request fails and a CV result exists, the CV result is stored instead.
    """
    image_ids = image_set.filter_by_type(_SUPPORTED_CHARTS)
    for image_id in image_ids:
        if image_set.get_classification_result(image_id) not in _SUPPORTED_CHARTS:
            continue
        ocr_result = image_set.get_ocrcv_result(image_id)
        image_path = image_set.get_image_path(image_id)
        cv = _cv_result(image_set, image_id)
        chart_class = image_set.get_classification_result(image_id)
        if fallback_only or unverified_only:
            if cv and cv[3] and cv[4]:
                client = review_vlm if review_vlm and _needs_review(image_set, image_id) else vlm
                _read_failed_panels(image_set, image_id, cv, chart_class, client, unverified_only)
                continue
            if cv and not _cv_failed(chart_class, cv[0]):
                if not unverified_only or not _unverified(image_set, image_id):
                    _store_cv(image_set, image_id, cv)
                    continue
        elif cv and skip_confident and not cv[1]:
            _store_cv(image_set, image_id, cv)
            continue
        try:
            client = review_vlm if review_vlm and _needs_review(image_set, image_id) else vlm
            if cv and not (fallback_only or unverified_only):
                parsed_data, raw_data = client.extract(image_path, ocr_result, repair=True)
            else:
                parsed_data, raw_data = client.extract(image_path, ocr_result)
        except Exception as exc:
            logging.warning("VLM extraction failed for image_id=%s: %s", image_id, exc)
            if cv:
                _store_cv(image_set, image_id, cv, vlm_error=str(exc))
            continue
        image_set.add_vlm_result(image_id, parsed_data)
        # the model's reading: what CV made of the chart is kept beside it
        cv_evidence = {f"cv_{key}": value for key, value in _evidence(image_set, image_id).items()}
        image_set.add_vlm_result_raw(image_id, {**raw_data, "source": "vlm", **cv_evidence})
