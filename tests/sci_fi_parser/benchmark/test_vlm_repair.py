"""Tests for the constrained VLM repair harness."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from sci_fi_parser.benchmark.vlm_repair import (
    ADDITIONS_PROMPT,
    ChartContext,
    MergeStats,
    OracleRepairer,
    RepairEvaluation,
    ScriptedRepairer,
    VlmRepairer,
    chart_context_from_stage,
    empty_line_chart,
    evaluate_chart,
    failing_line_records,
    label_allowed,
    merge_repair,
    oracle_additions,
    plausible,
    records_split,
    repair_prompt_payload,
    summarize_repair_evals,
    summarize_value_metrics,
    value_metrics,
)
from sci_fi_parser.object_detection.models import (
    OcrBox,
    OcrCvStageResult,
    OcrToken,
    RoleAssignment,
    YCalibrationResult,
)
from sci_fi_parser.vlm.vlm_config import VLMProfile
from sci_fi_parser.vlm.vlm_schema import ChartData

TRUTH: list[dict[str, Any]] = [
    {"x": "Jan", "y": 1.0},
    {"x": "Feb", "y": 2.0},
    {"x": "Mar", "y": 3.0},
    {"x": "Apr", "y": 4.0},
    {"x": "May", "y": 5.0},
]


def chart_data(series: dict) -> ChartData:
    return ChartData.model_validate({"chart_type": "line", "log_scale": False, "series": [series]})


def point(x: str | float, y: float) -> dict:
    return {"x": x, "y": y}


class FakeClient:
    """Stands in for ``ChatCompletionsVLM``: records the prompt, replies canned ChartData."""

    def __init__(self, reply: dict | None = None, error: Exception | None = None):
        self.reply = reply or {}
        self.error = error
        self.calls: list[tuple[Path, str]] = []

    def extract(self, image_path: Path, prompt_suffix: str = "", repair: bool = False) -> tuple[dict, dict]:
        self.calls.append((image_path, prompt_suffix))
        if self.error is not None:
            raise self.error
        return self.reply, {"raw": True}


def test_merge_copies_every_cv_point_unchanged() -> None:
    cv = chart_data({"name": "visits", "points": [point("Jan", 1.0), point("Feb", 2.0)]})
    before = cv.model_dump(mode="json")
    context = ChartContext()
    merged = merge_repair(cv, empty_line_chart(), context)
    # The model tries a value edit, a rename, and a re-name duplicate; the reading stays.
    attack = chart_data({"name": "V I S I T S", "points": [point("Jan", 999.0), point("Feb", -1.0)]})
    attacked = merge_repair(cv, attack, context)
    assert cv.model_dump(mode="json") == before
    assert [series["points"] for series in merged.merged.model_dump()["series"]] == [
        [{"x": "Jan", "y": 1.0}, {"x": "Feb", "y": 2.0}]
    ]
    assert attacked.merged.model_dump()["series"][0]["name"] == "visits"
    assert attacked.stats.points_kept == 0
    assert attacked.stats.points_dropped_duplicate == 2


def test_merge_name_collision_becomes_point_additions_only() -> None:
    cv = chart_data({"name": "sales", "points": [point("Jan", 1.0)]})
    additions = chart_data({"name": "  Sales! ", "points": [point("Feb", 2.0), point("Jan ", 0.5)]})
    merged = merge_repair(cv, additions, ChartContext(x_labels=["Jan", "Feb"]))
    names = [series.name for series in merged.merged.series]
    assert names == ["sales"]
    assert [p.x for p in merged.merged.series[0].points] == ["Jan", "Feb"]
    assert merged.stats.series_merged_into_existing == 1
    assert merged.stats.series_added_new == 0
    assert merged.stats.points_kept == 1
    assert merged.stats.points_dropped_duplicate == 1


def test_merge_new_series_are_added_beside_the_cv_ones() -> None:
    cv = chart_data({"name": "sales", "points": [point("Jan", 1.0)]})
    additions = ChartData.model_validate(
        {
            "chart_type": "line",
            "log_scale": True,
            "series": [
                {"name": "visits", "points": [point("Jan", 10.0)]},
                {"name": "visits", "points": [point("Feb", 11.0)]},
            ],
        }
    )
    merged = merge_repair(cv, additions, ChartContext(x_labels=["Jan", "Feb"]))
    names = [series.name for series in merged.merged.series]
    # A second reply series with an identical added name gates into the first added one.
    assert names == ["sales", "visits"]
    assert [p.x for p in merged.merged.series[1].points] == ["Jan", "Feb"]
    assert merged.merged.chart_type == "line"
    assert merged.merged.log_scale is False  # the CV reading's flags cannot be changed
    assert merged.stats.series_added_new == 1
    assert merged.stats.series_merged_into_existing == 1


def test_merge_numeric_duplicate_tolerance_is_one_percent_of_x_range() -> None:
    cv = chart_data({"name": "series", "points": [point(10.0, 1.0), point(90.0, 2.0)]})
    context = ChartContext(x_range=(0.0, 100.0))
    additions = chart_data(
        {
            "name": "series",
            "points": [point(10.5, 1.1), point(89.2, 2.2), point(13.0, 1.3), point(9.5, 1.0)],
        }
    )
    merged = merge_repair(cv, additions, context)
    kept = [p.x for p in merged.merged.series[0].points]
    # 1% of the 100-wide range is 1: within 1 of 10 or 90 is a duplicate.
    assert kept == [10.0, 90.0, 13.0]
    assert merged.stats.points_dropped_duplicate == 3  # 10.5, 89.2 and 9.5
    assert merged.stats.points_kept == 1


def test_merge_categorical_duplicates_compare_by_normalised_label() -> None:
    cv = chart_data({"name": "s", "points": [point("Q 1", 1.0), point("May-2023", 2.0)]})
    additions = chart_data(
        {
            "name": "s",
            "points": [point("q1", 1.5), point("May 2023", 2.5), point("Q2", 3.0)],
        }
    )
    merged = merge_repair(cv, additions, ChartContext(x_labels=["Q 1", "May-2023", "Q2"]))
    assert [p.x for p in merged.merged.series[0].points] == ["Q 1", "May-2023", "Q2"]
    assert merged.stats.points_dropped_duplicate == 2


def test_merge_drops_points_outside_the_known_ranges_with_one_percent_margin() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0), point("Feb", 2.0)]})
    context = ChartContext(x_range=(0.0, 100.0), y_range=(0.0, 10.0))
    additions = chart_data(
        {
            "name": "s",
            "points": [
                point(105.0, 5.0),  # x 5% past the range: dropped
                point(101.0, 5.0),  # x within the 1% margin: kept
                point(50.0, 12.0),  # y clearly above the visible range: dropped
                point(50.0, 10.09),  # y within the margin: kept
                point(90.5, 9.5),  # inside every range: kept
                point("Mar", 5.0),  # categorical x: no numeric range applies, kept
            ],
        }
    )
    merged = merge_repair(cv, additions, context)
    kept = [(p.x, p.y) for p in merged.merged.series[0].points]
    assert kept == [
        ("Jan", 1.0),
        ("Feb", 2.0),
        (101.0, 5.0),
        (50.0, 10.09),
        (90.5, 9.5),
        ("Mar", 5.0),
    ]
    assert merged.stats.points_dropped_x_range == 1
    assert merged.stats.points_dropped_y_range == 1
    assert merged.stats.points_kept == 4


def test_merge_keeps_points_when_a_range_is_unknown() -> None:
    cv = empty_line_chart()
    additions = chart_data({"name": "s", "points": [point(50.0, 12345.0), point("Feb", 7.0)]})
    merged = merge_repair(cv, additions, ChartContext())
    assert [(p.x, p.y) for p in merged.merged.series[0].points] == [(50.0, 12345.0), ("Feb", 7.0)]
    assert merged.stats.points_kept == 2


def test_merge_drops_unknown_categorical_labels_and_counts_them() -> None:
    cv = chart_data({"name": "s", "points": [point("2008", 65.4)]})
    context = ChartContext(x_labels=["2008", "2010", "2012"])
    additions = chart_data(
        {
            "name": "s",
            "points": [
                point("2010", 68.3),  # a printed category: kept
                point("Q2", 70.0),  # invented category: dropped and counted
                point("2099", 99.0),  # short label, one edit from nothing: dropped
                point("2012", 71.0),  # kept
            ],
        }
    )
    merged = merge_repair(cv, additions, context)
    assert [p.x for p in merged.merged.series[0].points] == ["2008", "2010", "2012"]
    assert merged.stats.points_dropped_label == 2
    assert merged.stats.points_kept == 2


def test_merge_keeps_near_fuzzy_labels_and_labels_the_cv_measured() -> None:
    cv = chart_data({"name": "s", "points": [point("Gutemala", 1.0)]})  # only the CV saw this label
    context = ChartContext(x_labels=["El Salvador", "Honduras"])  # 2008 is not printed there
    additions = chart_data(
        {
            "name": "s",
            "points": [
                point("Guatemala", 2.0),  # misread of a CV-measured label: near-fuzzy, kept
                point("El Salvadoor", 3.0),  # misread of a printed label: near-fuzzy (11 chars), kept
                point("Nicaragua", 4.0),  # matches nothing, too short to be fuzzy: dropped
            ],
        }
    )
    merged = merge_repair(cv, additions, context)
    assert [p.x for p in merged.merged.series[0].points] == ["Gutemala", "Guatemala", "El Salvadoor"]
    assert merged.stats.points_dropped_label == 1
    assert merged.stats.points_kept == 2


def test_merge_label_guard_applies_only_to_known_categorical_axes() -> None:
    cv = chart_data({"name": "s", "points": [point(1.0, 1.0)]})
    # Numeric axis: range applies, membership does not; a value no label covers is fine.
    merged = merge_repair(
        cv,
        chart_data({"name": "s", "points": [point(2.5, 2.0)]}),
        ChartContext(x_range=(0.0, 10.0), x_labels=["1", "2"]),
    )
    assert merged.stats.points_kept == 1
    assert merged.stats.points_dropped_label == 0
    # Nothing printed and nothing measured: the axis is unknown, so nothing to check.
    merged = merge_repair(
        empty_line_chart(),
        chart_data({"name": "s", "points": [point("anything", 2.0)]}),
        ChartContext(),
    )
    assert merged.stats.points_kept == 1


def test_merge_drops_implausible_values_by_sign_and_magnitude() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 70000.0), point("Feb", 80000.0)]})
    context = ChartContext(
        y_range=(0.0, 50000000.0), x_labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul"]
    )
    additions = chart_data(
        {
            "name": "s",
            "points": [
                point("Mar", 90000.0),  # in line with the series: kept
                point("Apr", 7000000.0),  # 87.5x the measured extent: a magnitude slip
                point("May", 40.0),  # at the thousandth of the series: same slip, downwards
                point("Jun", -100.0),  # all-positive series: sign mismatch
                point("Jul", 700.0),  # below the tenth of the smallest magnitude: dropped
            ],
        }
    )
    merged = merge_repair(cv, additions, context)
    assert [p.x for p in merged.merged.series[0].points] == ["Jan", "Feb", "Mar"]
    assert merged.stats.points_dropped_implausible == 4
    assert merged.stats.points_dropped_y_range == 0  # the slips were inside the axis
    assert merged.stats.points_kept == 1


def test_merge_plausibility_stays_off_for_unmeasured_series() -> None:
    # A genuinely new series has nothing measured to compare with, and series the CV
    # never read cannot have their rescue strangled at birth.
    merged = merge_repair(
        empty_line_chart(),
        chart_data({"name": "new", "points": [point("Jan", 123456.0), point("Feb", -1.0)]}),
        ChartContext(),
    )
    assert merged.stats.points_kept == 2
    assert merged.stats.points_dropped_implausible == 0


def test_plausible_guard_is_exact_at_the_ten_x_bound() -> None:
    assert plausible(900.0, [10.0, 100.0]) is True
    assert plausible(1000.0, [10.0, 100.0]) is True  # inclusive at 10x the largest magnitude
    assert plausible(1001.0, [10.0, 100.0]) is False
    assert plausible(1.0, [10.0, 100.0]) is True  # inclusive at a tenth of the smallest
    assert plausible(0.9, [10.0, 100.0]) is False
    assert plausible(-5.0, [-10.0, -2.0]) is True  # an all-negative series keeps its sign
    assert plausible(5.0, [-10.0, -2.0]) is False
    assert plausible(0.0, [0.0, 10.0]) is True  # measured zeros do not bound the magnitude
    assert plausible(0.0, [0.0, 0.0]) is True  # all-zero series: any y inside the axis
    assert plausible(3.0, [0.0, 0.0]) is True
    assert plausible(-1.0, [0.0, 5.0]) is False  # a strictly positive series rejects negatives


def test_label_allowed_is_tight_for_short_labels() -> None:
    known = {"usa", "uk", "2012", "2013"}
    assert label_allowed("USA", known)
    assert label_allowed("uka", known) is False  # three characters: exact normalized match only
    assert label_allowed("2013", known)
    assert label_allowed("2014", known) is False  # one edit, but four characters: exact only
    assert label_allowed("Gutemala", {"guatemala"})  # known has eight characters: one edit tolerated
    assert label_allowed("frane", {"france"})  # known has six characters: one edit tolerated
    assert label_allowed("frane", {"franc"}) is False  # known has five characters: exact only


def test_merge_drops_unparseable_y_and_records_the_reason() -> None:
    cv = empty_line_chart()
    additions = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    additions.series[0].points[0].y = math.nan
    merged = merge_repair(cv, additions, ChartContext())
    assert merged.stats.points_dropped_invalid == 1
    assert merged.stats.points_kept == 0
    # An added series with nothing left leaves no empty phantom series.
    assert merged.merged.series == []
    assert merged.kept_additions.series == []


def test_merge_kept_additions_list_only_survivors() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    additions = chart_data({"name": "s", "points": [point("Jan", 1.5), point("Feb", 2.0)]})
    merged = merge_repair(cv, additions, ChartContext(x_labels=["Jan", "Feb"]))
    assert merged.kept_additions.model_dump()["series"] == [{"name": "s", "points": [{"x": "Feb", "y": 2.0}]}]


def test_merge_repair_leaves_no_difference_in_stats_total() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    additions = chart_data({"name": "s", "points": [point("Jan", 2.0), point("Feb", 2.0)]})
    merged = merge_repair(cv, additions, ChartContext(y_range=(0.0, 5.0)))
    stats = merged.stats
    assert stats.points_proposed == stats.points_kept + stats.dropped()


def test_additions_prompt_states_the_contract() -> None:
    for phrase in (
        "IMMUTABLE GROUND TRUTH",
        "Never change, move, correct, rename or drop",
        "ONLY ADD",
        "missing",
        "No renames, no edits",
    ):
        assert phrase in ADDITIONS_PROMPT


def test_vlm_repairer_sends_contract_and_cv_evidence_in_the_prompt(tmp_path: Path) -> None:
    reply = {
        "chart_type": "line",
        "log_scale": False,
        "series": [{"name": "s", "points": [point("Mar", 3.0)]}],
    }
    client = FakeClient(reply=reply)
    repairer = VlmRepairer(VLMProfile(), client=client)  # type: ignore[arg-type]
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0), point("Feb", 2.0)]})
    context = ChartContext(y_range=(0.0, 5.0), y_scale="linear", x_labels=["Jan", "Feb", "Mar"])

    image_path = tmp_path / "abc.jpg"
    image_path.write_bytes(b"fake image bytes")
    additions = repairer.repair(image_path, cv, context)

    assert additions == ChartData.model_validate(reply)
    assert len(client.calls) == 1
    called_image, suffix = client.calls[0]
    assert called_image == image_path
    payload = json.loads(suffix)
    assert payload["existing_reading"]["series"] == [{"name": "s", "points": [["Jan", 1.0], ["Feb", 2.0]]}]
    assert payload["cv_evidence"]["y_axis"]["range"] == [0.0, 5.0]
    assert payload["cv_evidence"]["x_labels"] == ["Jan", "Feb", "Mar"]
    assert "cannot be changed" in payload["task"]


def test_vlm_repairer_replaces_the_profile_prompt_without_touching_the_vlm_module() -> None:
    profile = VLMProfile(model="some-model")
    repairer = VlmRepairer(profile)
    assert repairer.model == "some-model"
    assert repairer._profile.prompt == ADDITIONS_PROMPT  # noqa: SLF001
    assert repairer._profile.base_url == profile.base_url  # noqa: SLF001
    assert profile.prompt != ADDITIONS_PROMPT  # the caller's profile is not mutated


def test_scripted_repairer_proposals_are_per_stem(tmp_path: Path) -> None:
    proposals = {
        "one": {"chart_type": "line", "log_scale": False, "series": []},
        "two": None,
    }
    repairer = ScriptedRepairer(proposals)
    assert repairer.repair(tmp_path / "one.jpg", empty_line_chart(), ChartContext()) == empty_line_chart()
    assert repairer.repair(tmp_path / "two.jpg", empty_line_chart(), ChartContext()) == empty_line_chart()
    with pytest.raises(KeyError):
        repairer.repair(tmp_path / "three.jpg", empty_line_chart(), ChartContext())


def test_oracle_additions_propose_only_the_missing_truth_points() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0), point("FEB.", 2.0)]})
    additions = oracle_additions(cv, TRUTH)
    assert [p.x for p in additions.series[0].points] == ["Mar", "Apr", "May"]
    assert additions.series[0].name == "s"  # collides, so repairs the existing series
    complete = chart_data({"name": "s", "points": [point(t["x"], t["y"]) for t in TRUTH]})
    assert oracle_additions(complete, TRUTH) == empty_line_chart()  # nothing missing
    assert oracle_additions(cv, []) == empty_line_chart()


def test_oracle_additions_noise_is_deterministic_and_bounded() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    import random

    first = oracle_additions(cv, TRUTH, value_noise=0.1, rng=random.Random(7))
    again = oracle_additions(cv, TRUTH, value_noise=0.1, rng=random.Random(7))
    assert first == again
    truth_value = {item["x"]: float(item["y"]) for item in TRUTH}
    assert len(truth_value) == 5
    for point_obj in first.series[0].points:
        assert abs(point_obj.y / truth_value[point_obj.x] - 1.0) <= 0.1


def test_value_metrics_match_by_label_and_score_against_the_truth_span() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.2), point("Feb", 2.1), point("X", 99.0)]})
    metrics = value_metrics(cv, TRUTH)
    assert metrics["series_truth"] == 5
    assert metrics["series_pred"] == 3
    assert metrics["series_matched"] == 2
    assert metrics["series_recall"] == pytest.approx(0.4)
    assert metrics["series_exact_x"] is False
    assert metrics["series_ok_5"] is False
    assert metrics["series_max_error"] == pytest.approx(0.2 / 4.0)
    # All five points, each within 5% of the span: the gate criteria.
    good = chart_data({"name": "s", "points": [point(t["x"], t["y"]) for t in TRUTH]})
    assert value_metrics(good, TRUTH)["series_ok_5"] is True
    flat: list[dict[str, Any]] = [{"x": "Jan", "y": 1.0}, {"x": "Feb", "y": 1.0}]
    assert value_metrics(cv, flat)["series_max_error"] is None  # zero truth span: unscored


def test_value_metrics_empty_truth_is_unscoreable() -> None:
    assert value_metrics(chart_data({"name": "s", "points": []}), []) == {}


def test_summarize_value_metrics_pools_like_the_series_summary() -> None:
    metrics: list[dict[str, Any]] = [
        {
            "series_truth": 5,
            "series_pred": 5,
            "series_matched": 5,
            "series_recall": 1.0,
            "series_exact_x": True,
            "series_ok_5": True,
            "series_max_error": 0.01,
        },
        {
            "series_truth": 5,
            "series_pred": 2,
            "series_matched": 2,
            "series_recall": 0.4,
            "series_exact_x": False,
            "series_ok_5": False,
            "series_max_error": None,
        },
        {},
    ]
    summary = summarize_value_metrics(metrics)
    assert summary["charts"] == 3
    assert summary["series_charts"] == 2
    assert summary["series_recall"] == pytest.approx(7 / 10)
    assert summary["series_precision"] == pytest.approx(7 / 7)
    assert summary["series_exact_x"] == pytest.approx(0.5)
    assert summary["series_ok_5"] == pytest.approx(0.5)


def test_failing_line_records_select_gate_failures_only() -> None:
    payload = {
        "split": "dev",
        "charts": [
            {
                "stem": "a",
                "chart_type": "line",
                "series_truth": 4,
                "series_needs_llm": True,
                "series_exact_x": True,
            },
            {
                "stem": "b",
                "chart_type": "line",
                "series_truth": 4,
                "series_needs_llm": False,
                "series_exact_x": False,
            },
            {
                "stem": "c",
                "chart_type": "line",
                "series_truth": 4,
                "series_needs_llm": False,
                "series_exact_x": True,
            },
            {"stem": "d", "chart_type": "vertical_bar", "series_needs_llm": True, "series_exact_x": False},
            {
                "stem": "e",
                "chart_type": "line",
                "series_truth": 3,
                "series_needs_llm": True,
                "series_exact_x": False,
            },
        ],
    }
    assert [record["stem"] for record in failing_line_records(payload)] == ["a", "b", "e"]
    # Only readings that miss or add x labels are repairable by additions alone.
    assert [record["stem"] for record in failing_line_records(payload, selection="exact_x")] == ["b", "e"]
    assert records_split(payload) == "dev"
    assert records_split({}) == "dev"
    assert records_split({"split": "test"}) == "test"


def test_repair_prompt_payload_carries_the_whole_reading_and_context() -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    context = ChartContext(x_range=(0.0, 1.0), evidence={"labels_without_point": ["Feb"]})
    payload = repair_prompt_payload(cv, context)
    assert payload["existing_reading"]["series"][0]["points"] == [["Jan", 1.0]]
    assert payload["cv_evidence"]["x_range"] == [0.0, 1.0]
    assert payload["cv_evidence"]["labels_without_point"] == ["Feb"]


def _stage() -> OcrCvStageResult:
    box = OcrBox(left=0.0, top=0.0, right=10.0, bottom=10.0)
    tokens = [
        OcrToken.model_validate(
            {
                "token_id": "t0",
                "original_text": "Jan",
                "normalized_text": "Jan",
                "confidence": 1.0,
                "box": box,
            }
        ),
        OcrToken.model_validate(
            {"token_id": "t1", "original_text": "5", "normalized_text": "5", "confidence": 1.0, "box": box}
        ),
    ]
    assignments = [
        RoleAssignment.model_validate({"token_id": "t0", "role": "x_label", "confidence": 1.0, "reason": ""}),
        RoleAssignment.model_validate({"token_id": "t1", "role": "y_tick", "confidence": 1.0, "reason": ""}),
    ]
    calibration = YCalibrationResult.model_validate(
        {"succeeded": True, "scale": "linear", "visible_labeled_range": (0.0, 10.0)}
    )
    labels = YCalibrationResult.model_validate(
        {"succeeded": True, "scale": "linear", "visible_labeled_range": (2012.0, 2018.0)}
    )
    return OcrCvStageResult.model_validate(
        {
            "chart_type": "line_chart",
            "image_width": 100,
            "image_height": 200,
            "ocr": {"tokens": [json.loads(token.model_dump_json()) for token in tokens]},
            "roles": {
                "confidence": 1.0,
                "assignments": [json.loads(item.model_dump_json()) for item in assignments],
            },
            "calibration": json.loads(calibration.model_dump_json()),
            "label_calibration": json.loads(labels.model_dump_json()),
            "value_axis": "y",
        }
    )


def test_chart_context_from_stage_extracts_ranges_roles_and_axis_text() -> None:
    context = chart_context_from_stage(_stage())
    assert context.y_range == (0.0, 10.0)
    assert context.x_range == (2012.0, 2018.0)
    assert context.y_scale == "linear"
    assert context.x_labels == ["Jan"]
    assert context.y_ticks == ["5"]
    summary = context.prompt_summary()
    assert summary["y_axis"]["tick_labels"] == ["5"]
    assert summary["chart_type"] == "line_chart"


def test_chart_context_from_stage_without_calibrations_has_no_ranges() -> None:
    context = chart_context_from_stage(
        OcrCvStageResult.model_validate(
            {
                "chart_type": "line_chart",
                "image_width": 100,
                "image_height": 100,
                "ocr": {"tokens": []},
                "roles": {"confidence": 0.0},
                "calibration": {},
            }
        )
    )
    assert context.x_range is None
    assert context.y_range is None
    assert context.y_scale is None


def test_evaluate_chart_scores_before_and_after_with_the_same_metric(tmp_path: Path) -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0), point("Feb", 2.0)]})
    stem = "chartx"
    image_path = tmp_path / f"{stem}.jpg"
    image_path.write_bytes(b"")
    repairer = ScriptedRepairer(
        {
            stem: {
                "chart_type": "line",
                "log_scale": False,
                "series": [
                    {
                        "name": "s",
                        "points": [{"x": "Mar", "y": 3.0}, {"x": "Apr", "y": 4.0}, {"x": "May", "y": 5.0}],
                    }
                ],
            }
        }
    )
    evaluation = evaluate_chart(
        repairer,
        image_path,
        cv,
        ChartContext(y_range=(0.0, 6.0), x_labels=[entry["x"] for entry in TRUTH]),
        TRUTH,
        stem=stem,
    )
    assert evaluation.before["series_matched"] == 2
    assert evaluation.after["series_matched"] == 5
    assert evaluation.after["series_exact_x"] is True
    assert evaluation.after["series_ok_5"] is True
    assert evaluation.stats is not None
    assert evaluation.stats.points_kept == 3
    assert evaluation.error is None


def test_evaluate_chart_failure_leaves_the_reading_as_it_was(tmp_path: Path) -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0)]})
    image_path = tmp_path / "boom.jpg"
    image_path.write_bytes(b"")

    class Exploding:
        def repair(self, image_path: Path, cv_chart_data: ChartData, context: ChartContext) -> ChartData:
            raise RuntimeError("endpoint down")

    evaluation = evaluate_chart(Exploding(), image_path, cv, ChartContext(), TRUTH, stem="boom")
    assert evaluation.error is not None
    assert "endpoint down" in evaluation.error
    assert evaluation.after == evaluation.before
    assert evaluation.stats is None


def test_summarize_repair_evals_reports_before_after_and_merge_diagnostics() -> None:
    evaluation = RepairEvaluation(
        stem="x",
        image="x.jpg",
        before={"series_truth": 5, "series_pred": 2, "series_matched": 2, "series_ok_5": False},
        after={"series_truth": 5, "series_pred": 5, "series_matched": 5, "series_ok_5": True},
        stats=MergeStats(points_proposed=3, points_kept=3, points_dropped_duplicate=1),
        seconds=0.25,
    )
    failed = RepairEvaluation(
        stem="y",
        image="y.jpg",
        before={"series_truth": 5, "series_pred": 1, "series_matched": 1, "series_ok_5": False},
        after={"series_truth": 5, "series_pred": 1, "series_matched": 1, "series_ok_5": False},
        error="ValueError: no JSON object",
        seconds=0.1,
    )
    summary = summarize_repair_evals([evaluation, failed])
    assert summary["charts"] == 2
    assert summary["repair_failed"] == 1
    assert summary["repairs_attempted"] == 1
    assert summary["before"]["series_recall"] == pytest.approx(3 / 10)
    assert summary["after"]["series_recall"] == pytest.approx(6 / 10)
    assert summary["series_ok_5_improved"] == 1
    assert summary["series_ok_5_worsened"] == 0
    assert summary["points_proposed"] == 3
    assert summary["points_kept"] == 3
    assert summary["points_dropped_duplicate"] == 1


def test_oracle_repairer_end_to_end_upper_bound(tmp_path: Path) -> None:
    cv = chart_data({"name": "s", "points": [point("Jan", 1.0), point("Feb", 2.0)]})
    stem = "abcd"
    image_path = tmp_path / f"{stem}.jpg"
    image_path.write_bytes(b"")
    repairer = OracleRepairer({stem: TRUTH}, value_noise=0.02, seed=3)
    context = ChartContext(y_range=(0.0, 5.0), x_labels=[entry["x"] for entry in TRUTH])
    evaluation = evaluate_chart(repairer, image_path, cv, context, TRUTH, stem=stem)
    assert evaluation.before["series_matched"] == 2
    assert evaluation.after["series_matched"] == 5
    assert evaluation.after["series_ok_5"] is True
    noisy = evaluation.after["series_max_error"]
    assert noisy is not None and noisy > 0  # noise is visible, but still inside 5%
