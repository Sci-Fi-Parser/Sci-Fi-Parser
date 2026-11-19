"""Pipeline step that extracts chart data from an `ImageSet` with a VLM."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from sci_fi_parser.schema import ImageSet
from sci_fi_parser.vlm.vlm import ChatCompletionsVLM
from sci_fi_parser.vlm.vlm_schema import ChartData

_SUPPORTED_CHARTS = ["bar_chart", "line_chart", "pie_chart"]


def _needs_review(image_set: ImageSet, image_id: str) -> bool:
    raw = image_set.get_ocrcv_raw(image_id) or {}
    risk = (raw.get("stage_result") or {}).get("axis_risk") or {}
    return bool(risk.get("needs_review"))


def _cv_result(image_set: ImageSet, image_id: str) -> tuple[ChartData, bool, float | None] | None:
    """The CV stage's (chart data, needs_llm, probability), or None if absent or malformed."""
    cv = (image_set.get_ocrcv_raw(image_id) or {}).get("cv_result")
    if not isinstance(cv, dict) or not isinstance(cv.get("needs_llm"), bool):
        return None
    try:
        chart_data = ChartData.model_validate(cv.get("chart_data"))
    except ValidationError:
        return None
    return chart_data, cv["needs_llm"], cv.get("probability")


def start_vlm(
    image_set: ImageSet,
    vlm: ChatCompletionsVLM,
    review_vlm: ChatCompletionsVLM | None = None,
    skip_confident: bool = False,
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
    """
    image_ids = image_set.filter_by_type(_SUPPORTED_CHARTS)
    for image_id in image_ids:
        if image_set.get_classification_result(image_id) not in _SUPPORTED_CHARTS:
            continue
        ocr_result = image_set.get_ocrcv_result(image_id)
        image_path = image_set.get_image_path(image_id)
        cv = _cv_result(image_set, image_id)
        if cv and skip_confident and not cv[1]:
            image_set.add_vlm_result(image_id, cv[0].model_dump())
            image_set.add_vlm_result_raw(image_id, {"source": "cv", "probability": cv[2]})
            continue
        try:
            client = review_vlm if review_vlm and _needs_review(image_set, image_id) else vlm
            if cv:
                parsed_data, raw_data = client.extract(image_path, ocr_result, repair=True)
            else:
                parsed_data, raw_data = client.extract(image_path, ocr_result)
        except Exception as exc:
            logging.warning("VLM extraction failed for image_id=%s: %s", image_id, exc)
            continue
        image_set.add_vlm_result(image_id, parsed_data)
        image_set.add_vlm_result_raw(image_id, raw_data)
