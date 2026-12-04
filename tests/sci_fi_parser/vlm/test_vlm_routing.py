from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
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


def _line_set(tmp_path, counts, chart_class="line_chart"):
    chart = {
        "chart_type": "line",
        "log_scale": False,
        "series": [
            {"name": f"s{i}", "points": [{"x": str(j), "y": 1.0} for j in range(n)]}
            for i, n in enumerate(counts)
        ],
    }
    image_set = _cv_set(tmp_path, {"chart_data": chart, "needs_llm": True, "probability": 0.9})
    image_set.get_classification_result.return_value = chart_class
    return image_set, chart


@pytest.mark.parametrize(
    ("counts", "chart_class", "calls"),
    [
        ([], "line_chart", 1),
        ([0, 0, 0], "line_chart", 1),
        ([3, 4], "line_chart", 1),
        ([3, 5], "line_chart", 0),
        ([28, 28], "line_chart", 0),
        ([2], "bar_chart", 0),
        ([0], "bar_chart", 1),
    ],
)
def test_fallback_asks_the_model_only_when_cv_failed(counts, chart_class, calls, tmp_path):
    vlm = _client()
    image_set, chart = _line_set(tmp_path, counts, chart_class)

    start_vlm(image_set, vlm, fallback_only=True)

    assert vlm.extract.call_count == calls
    if calls:
        vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence")
    else:
        assert _stored(image_set) == (chart, {"source": "cv", "probability": 0.9})


def test_fallback_asks_the_model_without_any_cv_result(tmp_path):
    vlm = _client()

    start_vlm(_cv_set(tmp_path, None), vlm, fallback_only=True)

    vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence")


@pytest.mark.parametrize("fallback_only", [True, False])
def test_a_failed_request_keeps_the_cv_result(fallback_only, tmp_path):
    vlm = _client()
    vlm.extract.side_effect = ValueError("no JSON object in reply")
    image_set, chart = _line_set(tmp_path, [2])

    start_vlm(image_set, vlm, fallback_only=fallback_only)

    assert _stored(image_set) == (
        chart,
        {"source": "cv", "probability": 0.9, "vlm_error": "no JSON object in reply"},
    )


def test_a_failed_request_without_cv_stores_nothing(tmp_path):
    vlm = _client()
    vlm.extract.side_effect = ValueError("boom")
    image_set = _cv_set(tmp_path, None)

    start_vlm(image_set, vlm, fallback_only=True)

    image_set.add_vlm_result.assert_not_called()


def test_a_page_of_several_charts_keeps_its_panels_when_stored_from_cv(tmp_path):
    vlm = _client()
    panel = {**_CHART, "series": [{"name": "s", "points": [{"x": str(k), "y": 1.0} for k in range(6)]}]}
    image_set = _cv_set(tmp_path, {"chart_data": panel, "panels": [panel, None], "needs_llm": True})
    image_set.get_classification_result.return_value = "bar_chart"

    start_vlm(image_set, vlm, fallback_only=True)

    vlm.extract.assert_not_called()
    stored, _ = _stored(image_set)
    assert stored["panels"][0] == panel and stored["panels"][1] is None


_BAR = {
    "chart_type": "vertical_bar",
    "log_scale": False,
    "series": [{"name": "s", "points": [{"x": "A", "y": 2.0}]}],
}


def _page_set(tmp_path, panels):
    """A 200 x 100 page of two side-by-side panels, with CV's reading of each."""

    cv2.imwrite(str(tmp_path / "chart.png"), np.full((100, 200, 3), 255, np.uint8))
    boxes = [[0, 0, 100, 100], [110, 10, 200, 90]]
    first = next((panel for panel in panels if panel), None)
    return _cv_set(tmp_path, {"chart_data": first, "panels": panels, "panel_boxes": boxes, "needs_llm": True})


def test_only_the_failed_panel_of_a_page_is_sent_cropped_to_the_fallback(tmp_path):
    vlm = _client()
    sizes = []
    vlm.extract.side_effect = lambda path: sizes.append(cv2.imread(str(path)).shape[:2]) or (_BAR, {})
    image_set = _page_set(tmp_path, [_BAR, None])

    start_vlm(image_set, vlm, fallback_only=True)

    assert sizes == [(80, 90)]
    stored, raw = _stored(image_set)
    assert stored["panels"][0]["series"] == _BAR["series"]
    assert stored["panels"][1]["series"] == _BAR["series"]
    assert raw["vlm_panels"] == [1]


def test_a_failed_panel_request_keeps_the_cv_panels(tmp_path):
    vlm = _client()
    vlm.extract.side_effect = RuntimeError("down")
    image_set = _page_set(tmp_path, [_BAR, None])

    start_vlm(image_set, vlm, fallback_only=True)

    stored, raw = _stored(image_set)
    assert stored["panels"][1] is None
    assert "down" in raw["vlm_error"]


def test_a_page_with_no_panel_read_has_each_panel_read(tmp_path):
    vlm = _client()
    vlm.extract.return_value = (_BAR, {})
    image_set = _page_set(tmp_path, [None, None])

    start_vlm(image_set, vlm, fallback_only=True)

    assert vlm.extract.call_count == 2
    assert [panel is not None for panel in _stored(image_set)[0]["panels"]] == [True, True]


@pytest.mark.parametrize(("verified", "calls"), [(True, 0), (False, 1), (None, 1)])
def test_unverified_only_asks_the_model_for_every_unverified_reading(verified, calls, tmp_path):
    vlm = _client()
    image_set, chart = _line_set(tmp_path, [28, 28])
    if verified is not None:
        image_set.get_ocrcv_raw.return_value["cv_result"]["verified"] = verified

    start_vlm(image_set, vlm, unverified_only=True)

    assert vlm.extract.call_count == calls
    if calls:
        # read from scratch with the evidence, not asked to repair CV's reading
        vlm.extract.assert_called_once_with(Path(tmp_path / "chart.png"), "evidence")
    else:
        assert _stored(image_set)[0] == chart


def test_unverified_only_still_asks_when_cv_failed(tmp_path):
    vlm = _client()
    image_set, _ = _line_set(tmp_path, [3, 4])
    image_set.get_ocrcv_raw.return_value["cv_result"]["verified"] = True

    start_vlm(image_set, vlm, unverified_only=True)

    assert vlm.extract.call_count == 1


def test_unverified_only_sends_the_unverified_panels_of_a_page(tmp_path):
    vlm = _client()
    vlm.extract.return_value = (_BAR, {})
    image_set = _page_set(tmp_path, [_BAR, _BAR])
    image_set.get_ocrcv_raw.return_value["cv_result"]["panel_verified"] = [True, False]

    start_vlm(image_set, vlm, unverified_only=True)

    assert vlm.extract.call_count == 1
    assert _stored(image_set)[1]["vlm_panels"] == [1]
