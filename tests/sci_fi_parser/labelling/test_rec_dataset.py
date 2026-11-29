"""Tests for the mixed-geometry recognition crop dataset exporter."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.labelling import rec_dataset


def _box(points: list[list[float]], text: str, *, ignore: bool = False) -> dict:
    return {"points": points, "text": text, "ignore": ignore, "origin": "manual"}


def _queue_chart(
    tmp_path: Path,
    name: str,
    boxes: list[dict],
    *,
    source: str = "funds",
    status: str = "done",
    width: int = 1280,
    height: int = 1280,
) -> dict:
    image_path = tmp_path / "images" / f"{name}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), np.full((height, width, 3), 255, np.uint8))
    label_path = tmp_path / "labels" / source / f"{name}.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(
        json.dumps(
            {
                "chart_id": f"{source}/{name}",
                "image": str(image_path),
                "width": width,
                "height": height,
                "status": status,
                "boxes": boxes,
            }
        ),
        encoding="utf-8",
    )
    return {"chart_id": f"{source}/{name}", "source": source, "name": name, "image": str(image_path)}


def _write_queue(tmp_path: Path, entries: list[dict]) -> Path:
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"version": 1, "charts": entries}), encoding="utf-8")
    return queue_path


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    polygons: list[list[list[float]]],
    *,
    native_width: int,
) -> tuple[list[np.ndarray], list[tuple]]:
    """Fake both engines and the production cropper; return crop quads and engine calls."""

    engine_calls: list[tuple] = []

    def build_engine(det_model_dir=None, det_unclip_ratio=None, rec_model_dir=None):
        engine_calls.append((det_model_dir, det_unclip_ratio, rec_model_dir))
        return {"det_model_dir": det_model_dir}

    def detect_polygons(engine, view):
        scale = view.shape[1] / native_width
        return [np.asarray(polygon, dtype=np.float64) * scale for polygon in polygons]

    cropped_quads: list[np.ndarray] = []

    def cropper(image, quads):
        cropped_quads.extend(np.asarray(quad) for quad in quads)
        return [np.full((6, 8, 3), 127, np.uint8) for _ in quads]

    monkeypatch.setattr(rec_dataset.det_eval, "build_engine", build_engine)
    monkeypatch.setattr(rec_dataset.det_eval, "detect_polygons", detect_polygons)
    monkeypatch.setattr(rec_dataset, "pipeline_cropper", lambda: cropper)
    return cropped_quads, engine_calls


def _build(tmp_path: Path, queue: Path, **kwargs) -> dict:
    return rec_dataset.build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        character_dict=kwargs.pop(
            "character_dict", set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ")
        ),
        **kwargs,
    )


def _records(path: Path) -> list[tuple[str, str]]:
    return [tuple(line.split("\t", 1)) for line in path.read_text(encoding="utf-8").splitlines()]


def test_matching_crops_predicted_polygons_and_labels_with_truth(tmp_path, monkeypatch):
    first_truth = [[10, 10], [40, 10], [40, 20], [10, 20]]
    first_prediction = [[8, 8], [42, 8], [42, 22], [8, 22]]
    second = [[100, 40], [160, 40], [160, 55], [100, 55]]
    entry = _queue_chart(
        tmp_path,
        "c0",
        [
            _box(first_truth, "first"),
            _box(second, "second"),
            _box([[200, 10], [230, 10], [230, 20], [200, 20]], "ignored", ignore=True),
        ],
    )
    queue = _write_queue(tmp_path, [entry])
    cropped_quads, _ = _install_fakes(
        monkeypatch,
        [first_prediction, second, [[500, 10], [540, 10], [540, 20], [500, 20]]],
        native_width=1280,
    )
    stats = _build(tmp_path, queue, val_share=0.0)
    records = _records(tmp_path / "export/run1/train.txt")
    assert sorted(text for _, text in records) == ["first", "first", "second", "second"]
    assert stats["crops_written"] == {"fine_tuned": 2, "stock": 2}
    assert stats["train_lines"] == 4
    assert any(np.allclose(quad, first_prediction) for quad in cropped_quads)
    assert not any(np.allclose(quad, first_truth) for quad in cropped_quads)
    for relative_path, _ in records:
        assert relative_path.startswith("crops/")
        assert (tmp_path / "export/run1" / relative_path).is_file()


def test_empty_newline_and_out_of_dictionary_drops_are_counted(tmp_path, monkeypatch):
    point_sets = [
        [[10 + 50 * index, 10], [40 + 50 * index, 10], [40 + 50 * index, 20], [10 + 50 * index, 20]]
        for index in range(5)
    ]
    entry = _queue_chart(
        tmp_path,
        "c0",
        [
            _box(points, text)
            for points, text in zip(point_sets, ["ok", "", "bad\nline", "café", "x" * 26], strict=True)
        ],
    )
    queue = _write_queue(tmp_path, [entry])
    _install_fakes(monkeypatch, point_sets, native_width=1280)

    stats = _build(tmp_path, queue, val_share=0.0, character_dict=set("okbadlinecfx"))

    # One candidate of each kind per detector geometry; only "ok" produces crops.
    assert stats["drops"] == {"empty": 2, "newline": 2, "out_of_dictionary": 2, "too_long": 2}
    assert stats["crops_written"] == {"fine_tuned": 1, "stock": 1}
    assert [text for _, text in _records(tmp_path / "export/run1/train.txt")] == ["ok", "ok"]


def test_train_val_split_never_shares_a_chart(tmp_path, monkeypatch):
    points = [[10, 10], [40, 10], [40, 20], [10, 20]]
    entries = [_queue_chart(tmp_path, f"c{index}", [_box(points, "text")]) for index in range(10)]
    queue = _write_queue(tmp_path, entries)
    _install_fakes(monkeypatch, [points], native_width=1280)

    stats = _build(tmp_path, queue, val_share=0.2)
    run_dir = tmp_path / "export/run1"

    def chart_ids(path: Path) -> set[str]:
        return {Path(path).stem.split("_native_", 1)[0] for path, _ in _records(path)}

    train_charts = chart_ids(run_dir / "train.txt")
    val_charts = chart_ids(run_dir / "val.txt")
    assert not train_charts & val_charts
    assert train_charts | val_charts == {f"funds_c{index}" for index in range(10)}
    assert stats["train_charts"] == 8
    assert stats["val_charts"] == 2


def test_stock_adds_the_same_crops_on_native_and_enlarged_views(tmp_path, monkeypatch):
    points = [[10, 10], [40, 10], [40, 20], [10, 20]]
    entry = _queue_chart(tmp_path, "small", [_box(points, "text")], width=240, height=160)
    queue = _write_queue(tmp_path, [entry])
    _, engine_calls = _install_fakes(monkeypatch, [points], native_width=240)

    stats = _build(tmp_path, queue, val_share=0.0, det_model_dir="tuned-model", det_unclip_ratio=2.4)

    assert [view for view, _, _ in rec_dataset.detector_views(np.zeros((160, 240, 3), np.uint8))] == [
        "native",
        "upscaled",
    ]
    assert stats["crops_written"] == {"fine_tuned": 2, "stock": 2}
    assert stats["train_lines"] == 4
    assert engine_calls == [("tuned-model", 2.4, None), (None, 2.4, None)]
    paths = [path for path, _ in _records(tmp_path / "export/run1/train.txt")]
    assert {view for path in paths for view in ("native", "upscaled") if f"_{view}_" in path} == {
        "native",
        "upscaled",
    }
    geometries = {
        geometry for path in paths for geometry in ("fine_tuned", "stock") if f"_{geometry}_" in path
    }
    assert geometries == {"fine_tuned", "stock"}


def test_unsure_chart_is_excluded(tmp_path, monkeypatch):
    points = [[10, 10], [40, 10], [40, 20], [10, 20]]
    entry = _queue_chart(tmp_path, "unsure", [_box(points, "text")], status="unsure")
    queue = _write_queue(tmp_path, [entry])
    _install_fakes(monkeypatch, [points], native_width=1280)

    stats = _build(tmp_path, queue, val_share=0.0)

    assert stats["charts"] == 0
    assert stats["train_lines"] == 0


def test_missing_recogniser_dictionary_fails_clearly(tmp_path):
    with pytest.raises(RuntimeError, match="recogniser character dictionary"):
        rec_dataset.load_character_dictionary(tmp_path / "missing-model")


def test_stock_crops_are_capped_to_the_fine_tuned_count(tmp_path, monkeypatch):
    """Spec 4.1: the stock crops are added in the same number as the fine-tuned ones."""

    boxes = [
        _box([[10, 10], [40, 10], [40, 20], [10, 20]], "one"),
        _box([[50, 10], [80, 10], [80, 20], [50, 20]], "two"),
        _box([[90, 10], [120, 10], [120, 20], [90, 20]], "three"),
    ]
    entry = _queue_chart(tmp_path, "c0", boxes)
    queue = _write_queue(tmp_path, [entry])
    truth = [np.asarray(box["points"], dtype=np.float64) for box in boxes]

    def build_engine(det_model_dir=None, det_unclip_ratio=None, rec_model_dir=None):
        return {"stock": det_model_dir is None}

    def detect_polygons(engine, view):
        return truth if engine["stock"] else truth[:1]

    def cropper(image, quads):
        return [np.full((6, 8, 3), 127, np.uint8) for _ in quads]

    monkeypatch.setattr(rec_dataset.det_eval, "build_engine", build_engine)
    monkeypatch.setattr(rec_dataset.det_eval, "detect_polygons", detect_polygons)
    monkeypatch.setattr(rec_dataset, "pipeline_cropper", lambda: cropper)

    stats = _build(tmp_path, queue, val_share=0.0)

    assert stats["crops_written"] == {"fine_tuned": 1, "stock": 1}
    records = _records(tmp_path / "export/run1/train.txt")
    assert [text for path, text in records if "_stock_" in path] == ["one"]


def test_stock_crops_survive_when_the_fine_tune_matched_nothing(tmp_path, monkeypatch):
    points = [[10, 10], [40, 10], [40, 20], [10, 20]]
    entry = _queue_chart(tmp_path, "c0", [_box(points, "text")])
    queue = _write_queue(tmp_path, [entry])

    def build_engine(det_model_dir=None, det_unclip_ratio=None, rec_model_dir=None):
        return {"stock": det_model_dir is None}

    def detect_polygons(engine, view):
        return [np.asarray(points, dtype=np.float64)] if engine["stock"] else []

    def cropper(image, quads):
        return [np.full((6, 8, 3), 127, np.uint8) for _ in quads]

    monkeypatch.setattr(rec_dataset.det_eval, "build_engine", build_engine)
    monkeypatch.setattr(rec_dataset.det_eval, "detect_polygons", detect_polygons)
    monkeypatch.setattr(rec_dataset, "pipeline_cropper", lambda: cropper)

    stats = _build(tmp_path, queue, val_share=0.0)

    assert stats["crops_written"] == {"fine_tuned": 0, "stock": 1}
