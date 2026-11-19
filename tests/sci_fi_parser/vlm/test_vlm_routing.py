from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sci_fi_parser.schema import ImageSet
from sci_fi_parser.vlm.vlm_pipeline import start_vlm


def _image_set(needs_review, tmp_path):
    image_set = MagicMock(spec=ImageSet)
    image_set.filter_by_type.return_value = ["chart"]
    image_set.get_classification_result.return_value = "bar_chart"
    image_set.get_ocrcv_result.return_value = "evidence"
    image_set.get_image_path.return_value = Path(tmp_path / "chart.png")
    image_set.get_ocrcv_raw.return_value = {
        "stage_result": {"axis_risk": {"probability": 0.9, "needs_review": needs_review}}
    }
    return image_set


def _client():
    client = MagicMock()
    client.extract.return_value = ({"series": []}, {})
    return client


@pytest.mark.parametrize(("needs_review", "reviewer_calls"), [(True, 1), (False, 0)])
def test_only_flagged_charts_go_to_the_review_model(needs_review, reviewer_calls, tmp_path):
    vlm, reviewer = _client(), _client()

    start_vlm(_image_set(needs_review, tmp_path), vlm, reviewer)

    assert reviewer.extract.call_count == reviewer_calls
    assert vlm.extract.call_count == 1 - reviewer_calls


def test_flagged_charts_use_the_normal_model_without_a_reviewer(tmp_path):
    vlm = _client()

    start_vlm(_image_set(True, tmp_path), vlm)

    assert vlm.extract.call_count == 1


def test_charts_without_ocr_evidence_use_the_normal_model(tmp_path):
    vlm, reviewer = _client(), _client()
    image_set = _image_set(True, tmp_path)
    image_set.get_ocrcv_raw.return_value = {}

    start_vlm(image_set, vlm, reviewer)

    assert vlm.extract.call_count == 1
    assert reviewer.extract.call_count == 0


_CHART = {
    "chart_type": "line",
    "log_scale": False,
    "series": [{"name": "s", "points": [{"x": "2001", "y": 1.5}]}],
}


def _cv_set(tmp_path, cv_result):
    image_set = _image_set(False, tmp_path)
    image_set.get_ocrcv_raw.return_value["cv_result"] = cv_result
    return image_set


def _stored(image_set):
    return image_set.add_vlm_result.call_args.args[1], image_set.add_vlm_result_raw.call_args.args[1]


def test_confident_cv_result_is_stored_without_a_request(tmp_path):
    vlm = _client()
    image_set = _cv_set(tmp_path, {"chart_data": _CHART, "needs_llm": False, "probability": 0.05})

    start_vlm(image_set, vlm, skip_confident=True)

    assert vlm.extract.call_count == 0
    assert _stored(image_set) == (_CHART, {"source": "cv", "probability": 0.05})


def test_confident_cv_result_is_repaired_when_skipping_is_off(tmp_path):
    vlm = _client()

    start_vlm(_cv_set(tmp_path, {"chart_data": _CHART, "needs_llm": False}), vlm)

    vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence", repair=True)


def test_unconfident_cv_result_is_repaired_even_when_skipping(tmp_path):
    vlm = _client()

    start_vlm(_cv_set(tmp_path, {"chart_data": _CHART, "needs_llm": True}), vlm, skip_confident=True)

    vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence", repair=True)


def test_repair_goes_to_the_review_model_when_flagged(tmp_path):
    vlm, reviewer = _client(), _client()
    image_set = _cv_set(tmp_path, {"chart_data": _CHART, "needs_llm": True})
    image_set.get_ocrcv_raw.return_value["stage_result"] = {"axis_risk": {"needs_review": True}}

    start_vlm(image_set, vlm, reviewer)

    assert reviewer.extract.call_args.kwargs == {"repair": True}
    assert vlm.extract.call_count == 0


@pytest.mark.parametrize(
    "cv_result",
    [
        None,
        "text",
        {"chart_data": None, "needs_llm": True},
        {"chart_data": {"chart_type": "line"}, "needs_llm": False},
        {"chart_data": {**_CHART, "chart_type": "radar"}, "needs_llm": False},
        {"chart_data": _CHART},
        {"chart_data": _CHART, "needs_llm": "no"},
    ],
)
def test_absent_or_malformed_cv_result_extracts_as_before(cv_result, tmp_path):
    vlm = _client()

    start_vlm(_cv_set(tmp_path, cv_result), vlm, skip_confident=True)

    vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence")
