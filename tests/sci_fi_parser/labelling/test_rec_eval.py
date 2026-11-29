"""Tests for the recognition-crop evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.labelling import rec_eval


def _write_crop(root: Path, name: str, text: str) -> str:
    path = root / "crops" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((16, 48, 3), 255, np.uint8))
    return f"crops/{name}\t{text}"


def test_load_pairs_resolves_relative_to_the_list_file(tmp_path):
    line = _write_crop(tmp_path, "a_native_fine_tuned_0000.png", "12.5%")
    (tmp_path / "val.txt").write_text(line + "\n\n", encoding="utf-8")

    pairs = rec_eval.load_pairs(tmp_path / "val.txt")

    assert pairs == [(tmp_path / "crops/a_native_fine_tuned_0000.png", "12.5%")]


def test_geometry_is_read_from_the_crop_filename():
    assert rec_eval.geometry_of(Path("crops/x_native_fine_tuned_0001.png")) == "fine_tuned"
    assert rec_eval.geometry_of(Path("crops/x_upscaled_stock_0003.png")) == "stock"
    assert rec_eval.geometry_of(Path("crops/other_0000.png")) == "unknown"


def test_score_splits_geometries_and_counts_exact_and_tolerant(tmp_path):
    pairs = [
        (Path("crops/a_native_fine_tuned_0000.png"), "1500"),
        (Path("crops/b_native_fine_tuned_0000.png"), "Revenues"),
        (Path("crops/c_native_stock_0000.png"), "2020"),
        (Path("crops/d_native_stock_0000.png"), "Costs"),
    ]
    texts = ["1500", "Revenus", "2020", "Taxes"]

    report = rec_eval.score(pairs, texts)

    # "Revenus" is one edit away from "Revenues" (8 chars, budget 8 // 6 = 1) -> tolerant only.
    assert report["fine_tuned"] == {"n": 2, "exact": 0.5, "tolerant": 1.0}
    assert report["stock"] == {"n": 2, "exact": 0.5, "tolerant": 0.5}
    assert report["all"] == {"n": 4, "exact": 0.5, "tolerant": 0.75}


def test_short_numeric_labels_are_never_tolerated():
    pairs = [(Path("crops/a_native_stock_0000.png"), "1993")]

    report = rec_eval.score(pairs, ["21993"])

    assert report["all"]["exact"] == 0.0
    assert report["all"]["tolerant"] == 0.0


def test_recognise_unwraps_word_box_tuples_and_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(rec_eval, "BATCH_SIZE", 2)
    calls: list[int] = []

    def rec_model(images):
        calls.append(len(images))
        for image in images:
            yield {"rec_text": (f"t{image[0, 0, 0]}", ["word"])}

    images = [np.full((4, 4, 3), value, np.uint8) for value in (1, 2, 3)]

    assert rec_eval.recognise(rec_model, images) == ["t1", "t2", "t3"]
    assert calls == [2, 1]


def test_evaluate_reads_crops_and_feeds_the_model(tmp_path):
    lines = [
        _write_crop(tmp_path, "a_native_fine_tuned_0000.png", "12.5%"),
        _write_crop(tmp_path, "b_native_stock_0000.png", "Costs"),
    ]
    (tmp_path / "val.txt").write_text("\n".join(lines), encoding="utf-8")
    pairs = rec_eval.load_pairs(tmp_path / "val.txt")

    def rec_model(images):
        assert len(images) == 2
        assert images[0].shape == (16, 48, 3)
        return [{"rec_text": "12.5%"}, {"rec_text": "Taxes"}]

    report = rec_eval.evaluate(pairs, rec_model)

    assert report["fine_tuned"]["exact"] == 1.0
    assert report["stock"]["exact"] == 0.0


def test_missing_crop_fails_clearly(tmp_path):
    with pytest.raises(ValueError, match="could not read recognition crop"):
        rec_eval.read_crop(tmp_path / "missing.png")


def test_main_compares_stock_with_the_given_model(tmp_path, monkeypatch):
    line = _write_crop(tmp_path, "a_native_fine_tuned_0000.png", "Costs")
    (tmp_path / "val.txt").write_text(line, encoding="utf-8")
    built: list[object] = []

    def build_rec_model(model_dir=None):
        built.append(model_dir)
        return lambda images: [{"rec_text": "Costs" if model_dir else "Costs"}]

    monkeypatch.setattr(rec_eval, "build_rec_model", build_rec_model)

    exit_code = rec_eval.main([str(tmp_path), "--rec-model-dir", str(tmp_path / "tuned")])

    assert exit_code == 0
    assert built == [None, tmp_path / "tuned"]


def test_report_is_json_serialisable(tmp_path, monkeypatch, capsys):
    line = _write_crop(tmp_path, "a_native_fine_tuned_0000.png", "Costs")
    (tmp_path / "val.txt").write_text(line, encoding="utf-8")
    monkeypatch.setattr(
        rec_eval, "build_rec_model", lambda model_dir=None: lambda images: [{"rec_text": "Costs"}]
    )

    rec_eval.main([str(tmp_path)])

    payload = json.loads(capsys.readouterr().out)
    assert payload["models"]["stock"]["all"] == {"n": 1, "exact": 1.0, "tolerant": 1.0}
