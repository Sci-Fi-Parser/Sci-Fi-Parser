"""Pre-fill of text boxes for the labelling queue (spec section 4.3, "Pre-fill").

Fund charts get the final tokens of the production OCR cache as quads (rotated pass)
or axis-aligned boxes, origin ``ocr``. Benetech charts get the annotated polygons,
origin ``benetech``, plus production OCR tokens whose box has IoU < 0.3 with every
annotated polygon, as origin ``ocr`` suggestions.

Results are cached under ``<label root>/prefill/<chart_id>.json``; the production OCR
run for Benetech charts is cached separately under ``<label root>/prefill_ocr/<stem>.json``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# An OCR token whose box overlaps an annotated polygon by at least this IoU is not a
# suggestion; below it, it is offered as one.
IOU_SUGGESTION_THRESHOLD = 0.3

# An OCR runner takes an image path and returns an OcrOutput. Injectable for tests.
OcrFn = Callable[[str], Any]


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as JSON to ``path`` atomically (temporary file + rename)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_queue(path: str | Path) -> dict:
    """Load a queue file (``queue_train.json`` / ``queue_eval.json``)."""

    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def prefill_entry(
    entry: dict,
    label_root: str | Path,
    base_dir: str | Path = ".",
    ocr_fn: OcrFn | None = None,
) -> list[dict]:
    """Boxes pre-filled for one queue entry, cached under ``prefill/<chart_id>.json``.

    Args:
        entry: One queue chart (``chart_id``, ``source``, ``name``, ``image``, ...).
        label_root: The ``train_data/text_labels`` directory holding the caches.
        base_dir: Directory relative paths in the entry (``image``, ``data_dir``,
            ``annotation``) are resolved against.
        ocr_fn: OCR runner for Benetech charts without a cached OCR result.

    Returns:
        Boxes as ``{"points", "text", "ignore", "origin", "edited"}`` dicts, points as
        4-point lists in native image pixels, clockwise from the top-left of the text
        in reading direction.
    """

    chart_id = entry["chart_id"]
    cache = Path(label_root) / "prefill" / f"{chart_id}.json"
    if cache.exists():
        return list(json.loads(cache.read_text(encoding="utf-8"))["boxes"])
    source = entry.get("source")
    if source == "funds":
        boxes = _funds_boxes(entry, Path(base_dir))
    elif source == "benetech":
        boxes = _benetech_boxes(entry, Path(label_root), Path(base_dir), ocr_fn)
    else:
        boxes = []
    atomic_write_json(cache, {"chart_id": chart_id, "boxes": boxes})
    return boxes


def _funds_boxes(entry: dict, base_dir: Path) -> list[dict]:
    """Boxes from the cached production OCR of a fund chart (OcrOutput JSON)."""

    ocr_path = base_dir / entry["data_dir"] / "ocr" / f"{entry['name']}.json"
    data = json.loads(ocr_path.read_text(encoding="utf-8"))
    return [_make_box(_token_points(token), _token_text(token), "ocr") for token in data.get("tokens", [])]


def _benetech_boxes(entry: dict, label_root: Path, base_dir: Path, ocr_fn: OcrFn | None) -> list[dict]:
    """Annotated polygons plus non-overlapping production OCR tokens of a Benetech chart."""

    annotation = json.loads((base_dir / entry["annotation"]).read_text(encoding="utf-8"))
    annotated: list[list[list[float]]] = []
    boxes: list[dict] = []
    for item in annotation.get("text", []):
        poly = item["polygon"]
        points = [
            [float(poly["x0"]), float(poly["y0"])],
            [float(poly["x1"]), float(poly["y1"])],
            [float(poly["x2"]), float(poly["y2"])],
            [float(poly["x3"]), float(poly["y3"])],
        ]
        annotated.append(points)
        boxes.append(_make_box(points, str(item.get("text", "")), "benetech"))
    for token in _cached_ocr_tokens(entry, label_root, base_dir, ocr_fn):
        points = _token_points(token)
        if all(quad_iou(points, other) < IOU_SUGGESTION_THRESHOLD for other in annotated):
            boxes.append(_make_box(points, _token_text(token), "ocr"))
    return boxes


def _cached_ocr_tokens(entry: dict, label_root: Path, base_dir: Path, ocr_fn: OcrFn | None) -> list[dict]:
    """Production OCR tokens of a Benetech image, disk-cached under ``prefill_ocr/``."""

    cache = label_root / "prefill_ocr" / f"{entry['name']}.json"
    if cache.exists():
        return list(json.loads(cache.read_text(encoding="utf-8"))["tokens"])
    if ocr_fn is None:
        ocr_fn = _default_ocr_fn
    output = ocr_fn(str(base_dir / entry["image"]))
    tokens = [
        {
            "text": token.original_text,
            "box": token.box.model_dump(),
            "polygon": token.polygon,
        }
        for token in output.tokens
    ]
    atomic_write_json(cache, {"image": entry["image"], "tokens": tokens})
    return tokens


def _default_ocr_fn(image_path: str):
    """Run the production OCR pipeline on ``image_path`` (imported lazily)."""

    from sci_fi_parser.object_detection.ocr import Ocr

    return Ocr(image_path).run_ocr()


def _token_text(token: dict) -> str:
    return str(token.get("original_text") or token.get("text") or token.get("normalized_text") or "")


def _token_points(token: dict) -> list[list[float]]:
    """A token's quad when it came from a rotated pass, else its axis-aligned box."""

    polygon = token.get("polygon")
    if polygon and len(polygon) == 4:
        return [[float(x), float(y)] for x, y in polygon]
    box = token["box"]
    left, top = float(box["left"]), float(box["top"])
    right, bottom = float(box["right"]), float(box["bottom"])
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _make_box(points: list[list[float]], text: str, origin: str) -> dict:
    return {"points": points, "text": text, "ignore": False, "origin": origin, "edited": False}


def quad_iou(first: list[list[float]], second: list[list[float]]) -> float:
    """IoU of two quads, measured on filled masks in a canvas that fits both."""

    coords = np.asarray([*first, *second], dtype=np.float64)
    width = int(np.ceil(coords[:, 0].max())) + 2
    height = int(np.ceil(coords[:, 1].max())) + 2
    mask_first = np.zeros((height, width), dtype=np.uint8)
    mask_second = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_first, [np.asarray(first, dtype=np.int32)], 1)
    cv2.fillPoly(mask_second, [np.asarray(second, dtype=np.int32)], 1)
    intersection = np.count_nonzero(mask_first & mask_second)
    union = np.count_nonzero(mask_first | mask_second)
    return float(intersection) / union if union else 0.0
