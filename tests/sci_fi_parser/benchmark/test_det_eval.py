from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.benchmark import det_eval
from sci_fi_parser.benchmark.det_eval import (
    aggregate_source,
    detect_polygons,
    evaluate_chart,
    format_table,
    intersection_area,
    label_path,
    load_queue,
    match_polygons,
    polygon_iou,
    primary_view,
    remove_ignore_matches,
    run_eval,
    score_chart,
    short_side,
)
from sci_fi_parser.object_detection.ocr import _MAX_UPSCALE, _MIN_UPSCALE


def rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """An axis-aligned rectangle as a 4-point polygon."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def rotated(poly: np.ndarray, angle: float) -> np.ndarray:
    points = _as_points(poly)
    centre = points.mean(axis=0)
    matrix = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, 1.0)
    return cv2.transform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _as_points(poly) -> np.ndarray:
    return np.asarray(poly, dtype=np.float64).reshape(-1, 2)


# A 1300 px long side is below _UPSCALED_LONG_SIDE / _MIN_UPSCALE = 1228.8... wait, above it:
# 1536 / 1300 < 1.25, so this image is read natively (scale 1.0).
NATIVE_IMAGE = np.zeros((1300, 100, 3), dtype=np.uint8)


def test_primary_view_native_for_large_chart():
    view, scale = primary_view(NATIVE_IMAGE)
    assert scale == 1.0
    assert view is NATIVE_IMAGE


def test_primary_view_enlarges_small_chart_with_max_cap():
    image = np.zeros((100, 80, 3), dtype=np.uint8)
    view, scale = primary_view(image)
    # 1536 / 100 = 15.36 would be the scale, capped at _MAX_UPSCALE.
    assert scale == _MAX_UPSCALE == 3.0
    assert view.shape[:2] == (300, 240)


def test_primary_view_enlarge_threshold_boundary():
    # Enlarges iff 1536 / long_side >= _MIN_UPSCALE, i.e. long side <= 1536 / 1.25 = 1228.8.
    view, scale = primary_view(np.zeros((100, 1228, 3), dtype=np.uint8))
    assert scale >= _MIN_UPSCALE
    assert view.shape[0] != 100
    view, scale = primary_view(np.zeros((100, 1229, 3), dtype=np.uint8))
    assert scale == 1.0
    assert view.shape[0] == 100


def test_polygon_iou_axis_aligned():
    a = rect(0, 0, 10, 10)
    assert polygon_iou(a, a) == pytest.approx(1.0)
    assert polygon_iou(a, rect(20, 20, 30, 30)) == 0.0
    assert polygon_iou(a, rect(5, 0, 15, 10)) == pytest.approx(50 / 150)
    # Containment: IoU is the area ratio.
    assert polygon_iou(rect(0, 0, 20, 10), a) == pytest.approx(100 / 200)


def test_polygon_iou_convex_quads_use_intersectConvexConvex():
    a = rect(0, 0, 10, 10)
    b = rotated(a, 45.0)
    expected = cv2.intersectConvexConvex(
        a.astype(np.float32).reshape(-1, 1, 2), b.astype(np.float32).reshape(-1, 1, 2)
    )[0]
    assert intersection_area(a, b) == pytest.approx(expected)
    iou = polygon_iou(a, b)
    assert 0.0 < iou < 1.0
    assert iou == pytest.approx(polygon_iou(b, a))  # symmetric


def test_polygon_iou_non_convex_falls_back_to_shapely():
    pytest.importorskip("shapely")
    ell = np.array([[0, 0], [10, 0], [10, 5], [5, 5], [5, 10], [0, 10]], dtype=np.float64)  # area 75
    inside = rect(0, 0, 5, 10)  # fully inside the L, area 50
    assert polygon_iou(ell, inside) == pytest.approx(50 / 75)


def test_short_side_is_min_side_of_min_area_rect():
    assert short_side(rect(0, 0, 30, 12)) == pytest.approx(12.0)
    assert short_side(rect(0, 0, 13, 40)) == pytest.approx(13.0)
    assert short_side(rotated(rect(0, 0, 30, 12), 30.0)) == pytest.approx(12.0, abs=1e-3)


def test_match_greedy_by_iou_descending_one_to_one():
    truth = [rect(0, 0, 10, 10)]
    # IoU 100/120 vs 1.0: the exact box wins even though it comes second in the list.
    preds = [rect(0, 0, 12, 10), rect(0, 0, 10, 10)]
    matches = match_polygons(truth, preds)
    assert [(ti, pi) for ti, pi, _ in matches.pairs] == [(0, 1)]
    assert matches.unmatched_pred == [0]
    assert matches.unmatched_truth == []
    # One-to-one: a single wide prediction cannot match two truths (tie -> lower index).
    truth = [rect(0, 0, 10, 10), rect(10, 0, 20, 10)]
    matches = match_polygons(truth, [rect(0, 0, 20, 10)])  # IoU exactly 0.5 with each
    assert len(matches.pairs) == 1
    assert matches.unmatched_truth == [1]


def test_match_iou_threshold_boundary():
    truth = [rect(0, 0, 10, 10)]
    assert len(match_polygons(truth, [rect(0, 0, 20, 10)]).pairs) == 1  # IoU exactly 0.5
    assert len(match_polygons(truth, [rect(1, 0, 21, 10)]).pairs) == 0  # IoU 90/210 < 0.5


def test_ignore_matching_removes_prediction_from_both_counts():
    truth = [rect(0, 0, 10, 10)]
    ignore = [rect(20, 20, 30, 30)]
    preds = [rect(0, 0, 10, 10), rect(20, 20, 30, 30), rect(22, 22, 32, 32)]
    kept, removed = remove_ignore_matches(preds, ignore)
    assert len(removed) == 1  # the exact hit on the ignore box
    assert len(kept) == 2  # the partial overlap has IoU 64/136 < 0.5 and stays
    scored = score_chart(truth, kept)
    assert scored["predictions"] == 2
    assert scored["matched"] == 1
    # The kept partial overlap is a false positive, the removed one is in neither count.
    assert match_polygons(truth, kept).unmatched_pred == [1]


def test_precision_recall_hmean():
    truth = [rect(0, 0, 10, 10), rect(20, 0, 30, 10), rect(40, 0, 50, 10), rect(60, 0, 70, 10)]
    preds = [rect(0, 0, 10, 10), rect(20, 0, 30, 10), rect(100, 100, 110, 110)]
    agg = aggregate_source([{**score_chart(truth, preds), "removed_by_ignore": 0}])
    assert agg["truth"] == 4 and agg["predictions"] == 3 and agg["matched"] == 2
    assert agg["false_positives"] == 1 and agg["missed"] == 2
    assert agg["precision"] == pytest.approx(2 / 3)
    assert agg["recall"] == pytest.approx(0.5)
    assert agg["hmean"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_empty_denominators_report_null_not_zero():
    agg = aggregate_source([{**score_chart([], [rect(0, 0, 10, 10)]), "removed_by_ignore": 0}])
    assert agg["truth"] == 0
    assert agg["recall"] is None and agg["hmean"] is None
    assert agg["precision"] == 0.0  # one prediction, nothing matched


def test_small_text_recall_boundary_at_12_px():
    small = rect(0, 0, 30, 12)  # short side exactly 12 -> small
    big = rect(0, 20, 30, 33)  # short side 13 -> not small
    small_rotated = rotated(rect(0, 40, 30, 52), 30.0)  # short side still 12 (within float noise)
    scored = score_chart([small, big, small_rotated], [small])
    assert scored["small_truth"] == [0, 2]
    assert scored["small_matched"] == 1
    agg = aggregate_source([{**scored, "removed_by_ignore": 0}])
    assert agg["small_text"] == {"truth": 2, "matched": 1, "recall": pytest.approx(0.5)}
    assert agg["recall"] == pytest.approx(1 / 3)


def test_merge_rate_counts_truth_boxes_covered_by_one_prediction():
    t1 = rect(0, 0, 10, 10)
    t2 = rect(10, 0, 20, 10)
    pred = rect(0, -5, 20, 15)  # covers 100% of both, IoU 0.25 with each -> both unmatched
    scored = score_chart([t1, t2], [pred])
    assert scored["unmatched_truth"] == [0, 1]
    assert scored["merged_unmatched"] == [0, 1]
    agg = aggregate_source([{**scored, "removed_by_ignore": 0}])
    # Merge rate is the share of all truth boxes lost to the merge.
    assert agg["merge"]["merge_rate"] == pytest.approx(1.0)


def test_merge_rate_requires_a_second_covered_truth_box():
    t1 = rect(0, 0, 10, 10)
    t2 = rect(10, 0, 20, 10)
    # Covers 100% of t1 but only 40% of t2; IoU with t1 = 100/280 < 0.5 -> t1 unmatched.
    pred = rect(0, -5, 14, 15)
    scored = score_chart([t1, t2], [pred])
    assert scored["unmatched_truth"] == [0, 1]
    assert scored["merged_unmatched"] == []
    agg = aggregate_source([{**scored, "removed_by_ignore": 0}])
    assert agg["merge"]["merge_rate"] == 0.0


def test_merge_rate_covering_prediction_may_match_another_truth():
    t1 = rect(2, 2, 8, 8)
    t2 = rect(12, 12, 18, 18)
    t3 = rect(0, 0, 20, 20)
    pred = rect(0, 0, 20, 20)  # matches t3 exactly, fully covers t1 and t2
    scored = score_chart([t1, t2, t3], [pred])
    assert [ti for ti, _, _ in scored["matches"]] == [2]
    assert scored["merged_unmatched"] == [0, 1]
    agg = aggregate_source([{**scored, "removed_by_ignore": 0}])
    assert agg["merge"]["merge_rate"] == pytest.approx(2 / 3)


def test_evaluate_chart_maps_enlarged_predictions_back_to_native():
    entry = {"chart_id": "funds/a", "source": "funds", "name": "a", "image": "a.jpg"}
    label = {
        "chart_id": "funds/a",
        "status": "done",
        "boxes": [
            {"points": [[0, 0], [10, 0], [10, 10], [0, 10]], "text": "Jan", "ignore": False},
            {"points": [[50, 50], [60, 50], [60, 60], [50, 60]], "text": "###", "ignore": True},
        ],
    }
    image = np.zeros((100, 80, 3), dtype=np.uint8)  # scale 3.0 -> 300x240 view

    def predict(view: np.ndarray) -> list[np.ndarray]:
        assert view.shape[:2] == (300, 240)
        return [
            np.array([[0, 0], [30, 0], [30, 30], [0, 30]]),  # == native 10x10 truth box
            np.array([[150, 150], [180, 150], [180, 180], [150, 180]]),  # == native ignore box
        ]

    record = evaluate_chart(entry, label, predict, image_reader=lambda path: image)
    assert record["scale"] == pytest.approx(3.0)
    assert record["truth"] == 1 and record["ignore"] == 1
    assert record["removed_by_ignore"] == 1
    assert record["predictions"] == 1 and record["matched"] == 1


def test_detect_polygons_drives_text_det_model_directly():
    calls: list[tuple[list, dict]] = []
    polys = [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.int16)]

    class FakeDetModel:
        def __call__(self, images, **kwargs):
            calls.append((images, kwargs))
            yield {"dt_polys": polys, "dt_scores": [0.9]}

    class FakeEngine:
        class paddlex_pipeline:  # noqa: N801 - mirrors the attribute layout
            text_det_model = FakeDetModel()

    view = np.zeros((20, 20, 3), dtype=np.uint8)
    result = detect_polygons(FakeEngine(), view)
    assert len(result) == 1
    assert result[0].shape == (4, 2)
    assert result[0].dtype == np.float64
    # One BGR view in, no parameter overrides: production params live in the model.
    assert calls[0][0] == [view]
    assert calls[0][1] == {}


def test_detect_polygons_accepts_real_engine_shapes():
    """The real engine yields dt_polys as one numpy array (or a None-like miss):
    `or []` on the array raises ValueError, so only None may fall back to empty."""

    class NdarrayModel:
        def __call__(self, images, **kwargs):
            yield {
                "dt_polys": np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32),
                "dt_scores": [0.9],
            }

    class EmptyModel:
        def __call__(self, images, **kwargs):
            yield {"dt_polys": np.empty((0, 4, 2), dtype=np.float32), "dt_scores": []}

    class NoneModel:
        def __call__(self, images, **kwargs):
            yield {"dt_scores": []}

    def engine(model):
        class FakeEngine:
            class paddlex_pipeline:  # noqa: N801 - mirrors the attribute layout
                text_det_model = model()

        return FakeEngine()

    view = np.zeros((20, 20, 3), dtype=np.uint8)
    assert detect_polygons(engine(NdarrayModel), view)[0].shape == (4, 2)
    assert detect_polygons(engine(EmptyModel), view) == []
    assert detect_polygons(engine(NoneModel), view) == []


def test_build_engine_matches_ocr_settings(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(det_eval, "PaddleOCR", FakePaddleOCR)
    det_eval.build_engine()
    assert captured == {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "lang": "en",
        "return_word_box": True,
    }
    monkeypatch.setattr(det_eval, "_exported_model_name", lambda model_dir: "chart_det_n001")
    det_eval.build_engine(tmp_path)
    assert captured["text_detection_model_dir"] == str(tmp_path)
    assert captured["text_detection_model_name"] == "chart_det_n001"
    det_eval.build_engine(tmp_path, 2.4, tmp_path)
    assert captured["text_det_unclip_ratio"] == 2.4
    assert captured["text_recognition_model_dir"] == str(tmp_path)


def test_load_queue_rejects_bad_schema(tmp_path):
    bad = tmp_path / "q.json"
    bad.write_text(json.dumps({"charts": "nope"}), encoding="utf-8")
    with pytest.raises(ValueError, match="queue file"):
        load_queue(bad)


def test_label_path_uses_source_and_name():
    entry = {"chart_id": "benetech/abc", "source": "benetech", "name": "abc"}
    assert label_path(Path("charts"), entry) == Path("charts/benetech/abc.json")
    assert label_path(Path("charts"), {"chart_id": "funds/x.jpg"}) == Path("charts/funds/x.jpg.json")


def _write_queue_and_labels(root: Path) -> Path:
    """A tiny eval queue with real (blank) images and label files under root/text_labels."""
    queue_dir = root / "text_labels"
    for source in ("funds", "benetech"):
        (queue_dir / "charts" / source).mkdir(parents=True)
    images = {}
    for name in ("a", "b", "s1", "t", "m"):
        path = root / f"{name}.jpg"
        cv2.imwrite(str(path), NATIVE_IMAGE)
        images[name] = str(path)

    def write_label(source: str, name: str, status: str, boxes: list[dict]) -> None:
        (queue_dir / "charts" / source / f"{name}.json").write_text(
            json.dumps(
                {
                    "chart_id": f"{source}/{name}",
                    "image": images[name],
                    "width": 100,
                    "height": 1300,
                    "status": status,
                    "guideline_version": 1,
                    "seconds_spent": 0.0,
                    "updated": "2026-11-19T00:00:00+00:00",
                    "boxes": boxes,
                }
            ),
            encoding="utf-8",
        )

    def box(points, text="x", ignore=False):
        return {"points": points, "text": text, "ignore": ignore, "origin": "manual", "edited": False}

    def chart(source: str, name: str) -> dict:
        entry = {
            "chart_id": f"{source}/{name}",
            "source": source,
            "name": name,
            "image": images[name],
            "tier": "C",
        }
        if source == "benetech":
            entry["split"] = "test"
        return entry

    charts = [
        chart("funds", "a"),
        chart("funds", "b"),
        chart("benetech", "s1"),
        chart("funds", "t"),
        chart("funds", "m"),
    ]
    (queue_dir / "queue_eval.json").write_text(json.dumps({"version": 1, "charts": charts}), encoding="utf-8")
    jan = box([[0, 0], [10, 0], [10, 10], [0, 10]], "Jan")
    write_label("funds", "a", "done", [jan, box([[50, 50], [60, 50], [60, 60], [50, 60]], "###", True)])
    write_label("funds", "b", "done", [jan, box([[10, 0], [20, 0], [20, 10], [10, 10]], "Feb")])
    write_label("benetech", "s1", "done", [box([[0, 0], [30, 0], [30, 12], [0, 12]], "70")])
    write_label("funds", "t", "todo", [])
    # funds/m intentionally has no label file.
    return queue_dir


# Per-chart predictions for the queue above, in queue order (native pixels; images are native).
QUEUE_PREDS = iter(
    [
        [rect(0, 0, 10, 10), rect(50, 50, 60, 60)],  # a: one match, one on the ignore box
        [rect(0, -5, 20, 15)],  # b: one merged box over both truth boxes
        [rect(0, 0, 30, 12)],  # s1: exact match on the small tick
    ]
)


def test_run_eval_aggregates_per_source_and_writes_json(tmp_path):
    queue_dir = _write_queue_and_labels(tmp_path)
    out = tmp_path / "reports" / "det_eval"
    report = run_eval(
        queue_dir / "queue_eval.json",
        lambda view: [p.copy() for p in next(QUEUE_PREDS)],
        out=out,
    )
    json_path = out / "det_eval.json"
    assert json_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["sources"]["funds"]["truth"] == 3

    funds = report["sources"]["funds"]
    assert funds["charts"] == 2
    assert funds["truth"] == 3 and funds["predictions"] == 2 and funds["matched"] == 1
    assert funds["removed_by_ignore"] == 1
    assert funds["precision"] == pytest.approx(0.5)
    assert funds["recall"] == pytest.approx(1 / 3)
    assert funds["merge"]["merge_rate"] == pytest.approx(2 / 3)
    assert funds["merge"]["unmatched"] == 2

    benetech = report["sources"]["benetech"]
    assert benetech["charts"] == 1
    assert benetech["recall"] == pytest.approx(1.0)
    assert benetech["small_text"]["recall"] == pytest.approx(1.0)

    assert {s["chart_id"] for s in report["skipped"]} == {"funds/t", "funds/m"}

    table = format_table(report)
    assert "funds" in table and "benetech" in table and "%" in table


def test_main_end_to_end_with_fake_engine(tmp_path, monkeypatch, capsys):
    queue_dir = _write_queue_and_labels(tmp_path)
    preds = iter(
        [
            [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32),
             np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=np.float32)],
            [np.array([[0, -5], [20, -5], [20, 15], [0, 15]], dtype=np.float32)],
            [np.array([[0, 0], [30, 0], [30, 12], [0, 12]], dtype=np.float32)],
        ]
    )

    class FakeDetModel:
        def __call__(self, images, **kwargs):
            yield {"dt_polys": next(preds), "dt_scores": [0.9]}

    class FakeEngine:
        class paddlex_pipeline:  # noqa: N801
            text_det_model = FakeDetModel()

    monkeypatch.setattr(det_eval, "build_engine", lambda *args, **kwargs: FakeEngine())
    out = tmp_path / "out"
    det_eval.main(["--queue", str(queue_dir / "queue_eval.json"), "--out", str(out)])
    captured = capsys.readouterr().out
    assert "funds" in captured and "benetech" in captured
    assert (out / "det_eval.json").exists()
    report = json.loads((out / "det_eval.json").read_text(encoding="utf-8"))
    assert report["sources"]["funds"]["matched"] == 1
    assert report["sources"]["benetech"]["small_text"]["recall"] == 1.0


def test_main_reads_gif_chart_images(tmp_path, monkeypatch, capsys):
    """Fund charts can be GIFs; main must read them, not record them unreadable."""
    from PIL import Image

    gif = tmp_path / "g.gif"
    Image.fromarray(np.full((1300, 100, 3), 255, np.uint8)).save(gif, format="GIF")
    queue_dir = tmp_path / "text_labels"
    (queue_dir / "charts" / "funds").mkdir(parents=True)
    (queue_dir / "charts" / "funds" / "g.json").write_text(
        json.dumps(
            {
                "chart_id": "funds/g",
                "image": str(gif),
                "width": 100,
                "height": 1300,
                "status": "done",
                "guideline_version": 1,
                "seconds_spent": 0.0,
                "updated": "2026-11-19T00:00:00+00:00",
                "boxes": [
                    {
                        "points": [[10, 10], [20, 10], [20, 20], [10, 20]],
                        "text": "x",
                        "ignore": False,
                        "origin": "manual",
                        "edited": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (queue_dir / "queue_eval.json").write_text(
        json.dumps(
            {
                "version": 1,
                "charts": [
                    {"chart_id": "funds/g", "source": "funds", "name": "g", "image": str(gif)}
                ],
            }
        ),
        encoding="utf-8",
    )

    class FakeDetModel:
        def __call__(self, images, **kwargs):
            yield {"dt_polys": [np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float32)], "dt_scores": [0.9]}

    class FakeEngine:
        class paddlex_pipeline:  # noqa: N801
            text_det_model = FakeDetModel()

    monkeypatch.setattr(det_eval, "build_engine", lambda *args, **kwargs: FakeEngine())
    out = tmp_path / "out"
    det_eval.main(["--queue", str(queue_dir / "queue_eval.json"), "--out", str(out)])
    report = json.loads((out / "det_eval.json").read_text(encoding="utf-8"))
    records = report.get("records") or []
    assert all(r.get("error") != "image not readable" for r in records)
    assert report["sources"]["funds"]["matched"] == 1
