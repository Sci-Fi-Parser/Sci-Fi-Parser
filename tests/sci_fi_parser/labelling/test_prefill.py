"""Tests for sci_fi_parser.labelling.prefill with synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sci_fi_parser.labelling.prefill import IOU_SUGGESTION_THRESHOLD, prefill_entry, quad_iou
from sci_fi_parser.object_detection.models import OcrBox, OcrOutput, OcrToken


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _token(token_id: str, text: str, box: tuple[float, float, float, float], polygon=None) -> OcrToken:
    left, top, right, bottom = box
    return OcrToken(
        token_id=token_id,
        original_text=text,
        normalized_text=text,
        confidence=0.9,
        box=OcrBox(left=left, top=top, right=right, bottom=bottom),
        polygon=polygon,
    )


@pytest.fixture
def funds_entry(tmp_path: Path) -> dict:
    data_dir = "mf_filings/sample"
    name = "chart_1.jpg"
    (tmp_path / "images").mkdir(parents=True)
    (tmp_path / "images" / name).write_bytes(b"fake-jpg")
    ocr = {
        "schema_version": "ocr-token-v1",
        "tokens": [
            {
                "token_id": "ocr-0",
                "original_text": "Hello",
                "normalized_text": "Hello",
                "confidence": 0.99,
                "box": {"left": 1.0, "top": 2.0, "right": 30.0, "bottom": 12.0},
                "polygon": None,
            },
            {
                "token_id": "ocr-1",
                "original_text": "diagonal",
                "normalized_text": "diagonal",
                "confidence": 0.95,
                "box": {"left": 8.0, "top": 20.0, "right": 40.0, "bottom": 35.0},
                "polygon": [[10.0, 20.0], [40.0, 25.0], [38.0, 35.0], [8.0, 30.0]],
            },
        ],
    }
    _write_json(tmp_path / data_dir / "ocr" / f"{name}.json", ocr)
    return {
        "chart_id": f"funds/{name}",
        "source": "funds",
        "name": name,
        "image": f"images/{name}",
        "data_dir": data_dir,
        "tier": "A",
        "context": {"self_check": "series_verified false"},
    }


@pytest.fixture
def benetech_entry(tmp_path: Path) -> dict:
    name = "abc123"
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)
    (tmp_path / "images" / f"{name}.jpg").write_bytes(b"fake-jpg")
    annotation = {
        "text": [
            {
                "id": 0,
                "polygon": {"x0": 0, "x1": 40, "x2": 40, "x3": 0, "y0": 0, "y1": 0, "y2": 12, "y3": 12},
                "text": "Jan",
                "role": "tick_label",
            },
            {
                "id": 1,
                "polygon": {
                    "x0": 100, "x1": 150, "x2": 150, "x3": 100,
                    "y0": 50, "y1": 50, "y2": 62, "y3": 62,
                },
                "text": "Title",
                "role": "chart_title",
            },
        ]
    }
    _write_json(tmp_path / "annotations" / f"{name}.json", annotation)
    return {
        "chart_id": f"benetech/{name}",
        "source": "benetech",
        "name": name,
        "image": f"images/{name}.jpg",
        "annotation": f"annotations/{name}.json",
        "tier": "B",
        "split": "dev",
        "context": {"missed_ticks": ["Jan"]},
    }


def test_funds_prefill_quad_and_axis_aligned_box(funds_entry: dict, tmp_path: Path) -> None:
    label_root = tmp_path / "text_labels"
    boxes = prefill_entry(funds_entry, label_root, tmp_path)
    assert len(boxes) == 2
    plain, quad = boxes
    # Token without polygon: axis-aligned box, clockwise from top-left.
    assert plain["points"] == [[1.0, 2.0], [30.0, 2.0], [30.0, 12.0], [1.0, 12.0]]
    assert plain["text"] == "Hello"
    assert plain["origin"] == "ocr"
    assert plain["ignore"] is False
    assert plain["edited"] is False
    # Token with polygon: the quad is used as-is.
    assert quad["points"] == [[10.0, 20.0], [40.0, 25.0], [38.0, 35.0], [8.0, 30.0]]
    assert quad["text"] == "diagonal"
    assert quad["origin"] == "ocr"


def test_prefill_result_is_cached(funds_entry: dict, tmp_path: Path) -> None:
    label_root = tmp_path / "text_labels"
    boxes = prefill_entry(funds_entry, label_root, tmp_path)
    cache = label_root / "prefill" / "funds" / "chart_1.jpg.json"
    assert cache.exists()
    # Change the OCR cache: the prefill cache must win on the next call.
    ocr_path = tmp_path / funds_entry["data_dir"] / "ocr" / f"{funds_entry['name']}.json"
    data = json.loads(ocr_path.read_text(encoding="utf-8"))
    data["tokens"][0]["original_text"] = "CHANGED"
    ocr_path.write_text(json.dumps(data), encoding="utf-8")
    again = prefill_entry(funds_entry, label_root, tmp_path)
    assert again == boxes


def _fake_ocr_output() -> OcrOutput:
    return OcrOutput(
        tokens=[
            # Overlaps the "Jan" annotation with IoU 300/780 ~= 0.38 >= 0.3: not a suggestion.
            _token("o0", "Jan2", (15, 0, 65, 12)),
            # Disjoint in x from "Jan" (IoU ~ 0 < 0.3): a suggestion.
            _token("o1", "Feb", (45, 0, 95, 12)),
            # Disjoint from every annotation: a suggestion, kept as its quad.
            _token("o2", "Note", (50, 30, 70, 40), polygon=[[50, 30], [70, 32], [69, 40], [49, 38]]),
        ]
    )


def test_benetech_prefill_annotations_plus_suggestions(benetech_entry: dict, tmp_path: Path) -> None:
    label_root = tmp_path / "text_labels"
    calls: list[str] = []

    def fake_ocr(image_path: str) -> OcrOutput:
        calls.append(image_path)
        return _fake_ocr_output()

    boxes = prefill_entry(benetech_entry, label_root, tmp_path, ocr_fn=fake_ocr)
    assert calls == [str(tmp_path / benetech_entry["image"])]
    benetech = [b for b in boxes if b["origin"] == "benetech"]
    suggestions = [b for b in boxes if b["origin"] == "ocr"]
    assert [b["text"] for b in benetech] == ["Jan", "Title"]
    assert benetech[0]["points"] == [[0.0, 0.0], [40.0, 0.0], [40.0, 12.0], [0.0, 12.0]]
    # "Jan2" (IoU 1/3 with the annotation) is dropped; "Feb" and "Note" are kept.
    assert [b["text"] for b in suggestions] == ["Feb", "Note"]
    assert suggestions[1]["points"] == [[50.0, 30.0], [70.0, 32.0], [69.0, 40.0], [49.0, 38.0]]
    for b in boxes:
        assert b["ignore"] is False and b["edited"] is False
    # The production OCR run is disk-cached under prefill_ocr/<stem>.json.
    ocr_cache = label_root / "prefill_ocr" / f"{benetech_entry['name']}.json"
    assert ocr_cache.exists()


def test_benetech_prefill_uses_ocr_cache_without_running_ocr(benetech_entry: dict, tmp_path: Path) -> None:
    label_root = tmp_path / "text_labels"
    prefill_entry(benetech_entry, label_root, tmp_path, ocr_fn=lambda path: _fake_ocr_output())

    def boom(path: str) -> OcrOutput:
        raise AssertionError("OCR must not run when the prefill_ocr cache exists")

    # Clear only the prefill cache, keep the prefill_ocr cache.
    (label_root / "prefill" / "benetech" / f"{benetech_entry['name']}.json").unlink()
    boxes = prefill_entry(benetech_entry, label_root, tmp_path, ocr_fn=boom)
    assert [b["text"] for b in boxes if b["origin"] == "ocr"] == ["Feb", "Note"]


def test_quad_iou() -> None:
    a = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert quad_iou(a, a) == pytest.approx(1.0)
    assert quad_iou(a, [[100, 100], [110, 100], [110, 110], [100, 110]]) == 0.0
    half = [[0, 0], [5, 0], [5, 10], [0, 10]]
    assert 0.4 < quad_iou(a, half) < 0.7
    assert quad_iou(a, half) == pytest.approx(quad_iou(half, a))  # symmetric
    # Threshold semantics on the annotation-vs-token shapes used above.
    annotation = [[0, 0], [40, 0], [40, 12], [0, 12]]
    assert quad_iou(annotation, [[15, 0], [65, 0], [65, 12], [15, 12]]) >= IOU_SUGGESTION_THRESHOLD
    assert quad_iou(annotation, [[25, 0], [75, 0], [75, 12], [25, 12]]) < IOU_SUGGESTION_THRESHOLD
    assert quad_iou(annotation, [[45, 0], [95, 0], [95, 12], [45, 12]]) == 0.0
    assert IOU_SUGGESTION_THRESHOLD == 0.3
