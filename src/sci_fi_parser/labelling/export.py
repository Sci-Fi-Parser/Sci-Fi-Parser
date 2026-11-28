"""Export hand-labelled text boxes as a PaddleOCR text-detection training dataset.

Implements spec section 4.5 (console script ``build-det-dataset``) and the data half of
section 5.2 (Benetech scatter auto labels).

For every done chart of a queue file the exporter writes the same image views the
production OCR pipeline feeds the detector -- the native image, the enlarged image when
the pipeline enlarges (same constants and interpolation as ``ocr.py``), and the rotated
views produced by calling ``ocr._rotate_image`` -- with the label boxes transformed by the
same geometry. Boxes more than 50 % outside a view are dropped; partly outside boxes are
clipped and exported as ignore (transcription ``###``).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sci_fi_parser.benchmark.funds import load_image
from sci_fi_parser.object_detection import ocr
from sci_fi_parser.object_detection.models import OcrOutput, OcrToken
from sci_fi_parser.object_detection.ocr import (
    _MAX_UPSCALE,
    _MIN_UPSCALE,
    _UPSCALED_LONG_SIDE,
    Ocr,
)

# Transcription PaddleOCR uses for ignore (illegible / junk) regions.
IGNORE_TRANSCRIPTION = "###"
DEFAULT_QUEUE = "train_data/text_labels/queue_train.json"
DEFAULT_LABELS_ROOT = "train_data/text_labels/charts"
DEFAULT_EXPORT_ROOT = "train_data/text_labels/export"
DEFAULT_BENETECH_ROOT = "train_data/benetech_raw/train"
DEFAULT_AUTO_OCR_ROOT = "train_data/text_labels/auto_ocr"
# Section 5.2: an OCR token overlapping no annotated polygon by at least this IoU.
_SCATTER_IOU_THRESHOLD = 0.3
# Section 5.2: polygons whose short side exceeds this multiple of the median tick-label
# short side become ignore.
_OVERSIZED_FACTOR = 1.6
# Section 4.5: boxes more than this fraction outside a view are dropped.
_OUTSIDE_DROP_FRACTION = 0.5

_IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass
class LabelBox:
    """One label box in native image pixels (4 points, clockwise from top-left)."""

    points: list[list[float]]
    text: str
    ignore: bool = False


@dataclass
class ExportChart:
    """A chart to export: its image and its label boxes in native coordinates."""

    chart_id: str
    source: str
    image: Path
    boxes: list[LabelBox]


@dataclass
class View:
    """One image view the pipeline feeds the detector, with its native-to-view matrix."""

    name: str
    image: np.ndarray
    # 2x3 affine matrix mapping native image coordinates to view coordinates.
    matrix: np.ndarray


@dataclass
class ExportedBox:
    """A label box in view coordinates, ready for the dataset line."""

    points: list[list[float]]
    text: str
    ignore: bool


def map_points(points: Sequence[Sequence[float]], matrix: np.ndarray) -> np.ndarray:
    """Map 2D points through a 2x3 affine matrix."""
    pts = np.asarray(points, dtype=np.float64)
    return np.asarray(pts @ matrix[:, :2].T + matrix[:, 2])


def _compose(forward: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Compose two 2x3 affine matrices: first apply ``base``, then ``forward``."""
    first = np.vstack([base, [0.0, 0.0, 1.0]])
    second = np.vstack([forward, [0.0, 0.0, 1.0]])
    return np.asarray((second @ first)[:2])


def _quad_bbox(points: Sequence[Sequence[float]]) -> list[float]:
    """Axis-aligned bounding box [left, top, right, bottom] of a quad."""
    pts = np.asarray(points, dtype=np.float64)
    return [
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    ]


def chart_views(image: np.ndarray, boxes: Sequence[LabelBox]) -> list[View]:
    """The views the production pipeline feeds the detector for this chart.

    Native always; the enlarged image when the pipeline enlarges (same constants and
    interpolation as ``ocr.run_ocr``); the -45 degree rotated view and, when at least
    ``ocr._MIN_TALL_TOKENS`` native boxes are tall per ``ocr._is_tall``, the -90 degree
    view. Rotated views are produced by calling ``ocr._rotate_image`` on the enlarged
    image when it enlarges, else the native one, and points are mapped with the forward
    matrix ``cv2.invertAffineTransform(inverse)``.
    """
    height, width = image.shape[:2]
    scale = min(_MAX_UPSCALE, _UPSCALED_LONG_SIDE / max(width, height))
    enlarges = scale >= _MIN_UPSCALE
    identity = _IDENTITY.copy()
    views = [View("native", image, identity)]
    base, base_matrix = image, identity
    if enlarges:
        enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        scale_matrix = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
        views.append(View("upscaled", enlarged, scale_matrix))
        base, base_matrix = enlarged, scale_matrix
    tall = sum(ocr._is_tall(_quad_bbox(box.points)) for box in boxes) >= ocr._MIN_TALL_TOKENS
    angles = [(ocr._DIAGONAL_ANGLE, "rot-45")]
    if tall:
        angles.append((ocr._VERTICAL_ANGLE, "rot-90"))
    for angle, name in angles:
        rotated, inverse = ocr._rotate_image(base, angle)
        forward = cv2.invertAffineTransform(inverse)
        views.append(View(name, rotated, _compose(forward, base_matrix)))
    return views


def _polygon_area(points: np.ndarray) -> float:
    """Absolute shoelace area of a polygon."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _edge_intersection(a: list[float], b: list[float], axis: int, bound: float) -> list[float]:
    """Intersection of segment a-b with the line coordinate ``axis`` == ``bound``."""
    other = 1 - axis
    t = (bound - a[axis]) / (b[axis] - a[axis]) if b[axis] != a[axis] else 0.0
    point = [0.0, 0.0]
    point[axis] = bound
    point[other] = a[other] + t * (b[other] - a[other])
    return point


def _clip_to_rect(points: np.ndarray, width: float, height: float) -> np.ndarray | None:
    """Clip a polygon to the rectangle [0, width] x [0, height] (Sutherland-Hodgman)."""
    poly: list[list[float]] = np.asarray(points, dtype=np.float64).tolist()
    edges = (
        (lambda p: p[0] >= 0.0, 0, 0.0),
        (lambda p: p[0] <= width, 0, width),
        (lambda p: p[1] >= 0.0, 1, 0.0),
        (lambda p: p[1] <= height, 1, height),
    )
    for keep, axis, bound in edges:
        if not poly:
            return None
        clipped: list[list[float]] = []
        for index in range(len(poly)):
            current, previous = poly[index], poly[index - 1]
            if keep(current):
                if not keep(previous):
                    clipped.append(_edge_intersection(previous, current, axis, bound))
                clipped.append(current)
            elif keep(previous):
                clipped.append(_edge_intersection(previous, current, axis, bound))
        poly = clipped
    if not poly:
        return None
    return np.asarray(poly, dtype=np.float64)


def view_boxes(boxes: Sequence[LabelBox], view: View) -> list[ExportedBox]:
    """Transform label boxes into a view, dropping and clipping as spec 4.5 requires.

    Boxes more than 50 % outside the view are dropped; partly outside ones are clipped
    to their intersection's bounding box and marked ignore; fully inside ones keep
    their points and their ignore flag.
    """
    height, width = view.image.shape[:2]
    exported: list[ExportedBox] = []
    for box in boxes:
        points = map_points(box.points, view.matrix)
        area = _polygon_area(points)
        if area <= 0.0:
            continue
        clipped = _clip_to_rect(points, width, height)
        clipped_area = _polygon_area(clipped) if clipped is not None else 0.0
        if clipped_area <= 0.0:
            continue
        outside = 1.0 - clipped_area / area
        if outside > _OUTSIDE_DROP_FRACTION:
            continue
        if outside > 1e-9 and clipped is not None:
            xs, ys = clipped[:, 0], clipped[:, 1]
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            exported.append(ExportedBox([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], box.text, True))
        else:
            exported.append(
                ExportedBox([[float(x), float(y)] for x, y in points], box.text, box.ignore)
            )
    return exported


def _resolve_image(image: str, queue_path: Any) -> Path:
    """Resolve a queue image path, falling back to the queue file's repo root."""
    path = Path(image)
    if path.is_absolute() or path.exists():
        return path
    candidate = Path(queue_path).resolve().parents[2] / path
    return candidate if candidate.exists() else path


def _load_queue_chart(entry: dict[str, Any], labels_root: Path, queue_path: Any) -> ExportChart | None:
    """Load one queue entry's label file; None when it is not done or has no labels yet."""
    source, name = str(entry["source"]), str(entry["name"])
    label_path = labels_root / source / f"{name}.json"
    if not label_path.exists():
        stem_path = labels_root / source / f"{Path(name).stem}.json"
        if stem_path.exists():
            label_path = stem_path
    if not label_path.exists():
        return None
    data = json.loads(label_path.read_text(encoding="utf-8"))
    if data.get("status") != "done":
        return None
    boxes = [
        LabelBox(
            [[float(x), float(y)] for x, y in box["points"]],
            str(box.get("text", "")),
            bool(box.get("ignore", False)),
        )
        for box in data.get("boxes", [])
    ]
    return ExportChart(
        chart_id=str(entry.get("chart_id", f"{source}/{name}")),
        source=source,
        image=_resolve_image(str(entry["image"]), queue_path),
        boxes=boxes,
    )


def load_done_charts(
    entries: Sequence[dict[str, Any]], labels_root: Path | str, queue_path: Any, *, first: int | None = None
) -> list[ExportChart]:
    """The done charts of a queue, in queue order, optionally limited to the first N."""
    labels_root = Path(labels_root)
    charts: list[ExportChart] = []
    for entry in entries:
        if first is not None and len(charts) >= first:
            break
        chart = _load_queue_chart(entry, labels_root, queue_path)
        if chart is not None:
            charts.append(chart)
    return charts


def _polygon_points(polygon: dict[str, Any]) -> list[list[float]]:
    """A Benetech annotation polygon dict as 4 points, clockwise from top-left."""
    return [[float(polygon[f"x{i}"]), float(polygon[f"y{i}"])] for i in range(4)]


def _pad_box(points: Sequence[Sequence[float]], pad: float) -> list[list[float]]:
    """Expand an oriented 4-point box by ``pad`` pixels on every side, in its own axes.

    The hand labels are tight to the ink; the stock detector emits DB-unclip-dilated
    polygons, and the production recogniser is tuned to crops of that geometry.
    ``--pad-native`` grows the exported truth towards the production geometry.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pad <= 0 or pts.shape[0] != 4:
        return [[float(x), float(y)] for x, y in pts]
    center = pts.mean(axis=0)
    ex = pts[1] - pts[0]
    ey = pts[3] - pts[0]
    exn = ex / np.linalg.norm(ex)
    eyn = ey / np.linalg.norm(ey)
    padded: list[list[float]] = []
    for point in pts:
        delta = point - center
        dx = float(np.dot(delta, exn)) + np.sign(float(np.dot(delta, exn))) * pad
        dy = float(np.dot(delta, eyn)) + np.sign(float(np.dot(delta, eyn))) * pad
        shifted = center + exn * dx + eyn * dy
        padded.append([float(shifted[0]), float(shifted[1])])
    return padded


def _short_side(points: Sequence[Sequence[float]]) -> float:
    """Length of the shortest edge of a quad."""
    pts = np.asarray(points, dtype=np.float64)
    edges = np.roll(pts, -1, axis=0) - pts
    return float(np.min(np.linalg.norm(edges, axis=1)))


def _polygon_iou(first: np.ndarray, second: np.ndarray, shape: tuple[int, ...]) -> float:
    """IoU of two polygons, computed on masks cropped to their joint bounding box."""
    all_points = np.vstack([first, second])
    x0 = max(0, int(np.floor(all_points[:, 0].min())))
    y0 = max(0, int(np.floor(all_points[:, 1].min())))
    x1 = min(shape[1], int(np.ceil(all_points[:, 0].max())))
    y1 = min(shape[0], int(np.ceil(all_points[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    width, height = x1 - x0, y1 - y0
    offset = np.array([x0, y0], dtype=np.float64)
    first_mask = np.zeros((height, width), dtype=np.uint8)
    second_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(first_mask, [np.round(first - offset).astype(np.int32)], 1)
    cv2.fillPoly(second_mask, [np.round(second - offset).astype(np.int32)], 1)
    intersection = np.count_nonzero(first_mask & second_mask)
    union = np.count_nonzero(first_mask | second_mask)
    return float(intersection) / union if union else 0.0


def _token_points(token: OcrToken) -> list[list[float]]:
    """The quad of an OCR token: its oriented polygon when it has one, else its box."""
    if token.polygon:
        return [[float(x), float(y)] for x, y in token.polygon]
    box = token.box
    return [
        [box.left, box.top],
        [box.right, box.top],
        [box.right, box.bottom],
        [box.left, box.bottom],
    ]


def _cached_ocr_tokens(
    image_path: Path | str, auto_ocr_root: Path | str, *, ocr_factory: Callable[[str], Any] | None = None
) -> list[OcrToken]:
    """Production OCR tokens of an image, disk-cached under ``auto_ocr_root/<stem>.json``."""
    cache = Path(auto_ocr_root) / f"{Path(image_path).stem}.json"
    if cache.exists():
        return OcrOutput.model_validate_json(cache.read_text(encoding="utf-8")).tokens
    factory = ocr_factory or Ocr
    output = factory(str(image_path)).run_ocr()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(output.model_dump_json(), encoding="utf-8")
    return list(output.tokens)


def scatter_label_boxes(
    record: dict[str, Any],
    image_path: Path | str,
    auto_ocr_root: Path | str,
    *,
    ocr_factory: Callable[[str], Any] | None = None,
) -> list[LabelBox]:
    """Auto labels for a Benetech scatter chart (spec 5.2).

    Annotated polygons with their text; polygons whose text contains a newline or whose
    short side is over 1.6 x the median tick-label short side of the chart become
    ignore. Every production OCR token overlapping no annotated polygon (IoU < 0.3)
    becomes an ignore region.
    """
    image = load_image(Path(image_path))
    shape = image.shape
    annotated = [(_polygon_points(entry["polygon"]), entry) for entry in record.get("text", [])]
    tick_shorts = [_short_side(points) for points, entry in annotated if entry.get("role") == "tick_label"]
    median_tick = float(statistics.median(tick_shorts)) if tick_shorts else None
    boxes: list[LabelBox] = []
    for points, entry in annotated:
        text = str(entry.get("text", ""))
        ignore = "\n" in text
        if median_tick is not None and _short_side(points) > _OVERSIZED_FACTOR * median_tick:
            ignore = True
        boxes.append(LabelBox(points, text, ignore))
    for token in _cached_ocr_tokens(image_path, auto_ocr_root, ocr_factory=ocr_factory):
        token_points = _token_points(token)
        if all(
            _polygon_iou(np.asarray(token_points), np.asarray(points), shape) < _SCATTER_IOU_THRESHOLD
            for points, _ in annotated
        ):
            boxes.append(LabelBox(token_points, token.original_text, True))
    return boxes


def scatter_auto_charts(
    benetech_root: Path | str, auto_ocr_root: Path | str, *, ocr_factory: Callable[[str], Any] | None = None
) -> list[ExportChart]:
    """All Benetech scatter charts (source == "extracted", chart-type == "scatter")."""
    root = Path(benetech_root)
    charts: list[ExportChart] = []
    for annotation_path in sorted((root / "annotations").glob("*.json")):
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        if record.get("source") != "extracted" or record.get("chart-type") != "scatter":
            continue
        stem = annotation_path.stem
        image = root / "images" / f"{stem}.jpg"
        boxes = scatter_label_boxes(record, image, auto_ocr_root, ocr_factory=ocr_factory)
        charts.append(ExportChart(chart_id=f"scatter/{stem}", source="scatter", image=image, boxes=boxes))
    return charts


def _val_indices(charts: Sequence[ExportChart], val_share: float, seed: int) -> set[int]:
    """Validation chart indices: chosen per chart, stratified by source, seeded."""
    by_source: dict[str, list[int]] = {}
    for index, chart in enumerate(charts):
        by_source.setdefault(chart.source, []).append(index)
    val: set[int] = set()
    for source in sorted(by_source):
        shuffled = list(by_source[source])
        random.Random(seed).shuffle(shuffled)
        count = int(round(val_share * len(shuffled)))
        val.update(shuffled[:count])
    return val


def build_dataset(
    *,
    queue_path: Path | str,
    labels_root: Path | str,
    export_root: Path | str,
    run_name: str = "run1",
    first: int | None = None,
    val_share: float = 0.1,
    extra_auto: Sequence[str] = (),
    seed: int = 0,
    pad_native: float = 0.0,
    benetech_root: Path | str = DEFAULT_BENETECH_ROOT,
    auto_ocr_root: Path | str = DEFAULT_AUTO_OCR_ROOT,
    ocr_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Build the PaddleOCR detection dataset under ``export_root/run_name``.

    Reads the queue file, exports every chart whose label file has status "done"
    (first N in queue order when ``first`` is set), plus the scatter auto labels when
    "scatter" is in ``extra_auto``. Writes ``train.txt`` / ``val.txt`` (one line per
    view: ``<image path>\\t<JSON list of {"transcription", "points"}>``) and the view
    images under ``views/``. Validation charts are chosen per chart, stratified by
    source with the given seed, so no chart contributes views to both files.
    """
    queue = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    charts = load_done_charts(queue.get("charts", []), labels_root, queue_path, first=first)
    if "scatter" in extra_auto:
        charts = charts + scatter_auto_charts(benetech_root, auto_ocr_root, ocr_factory=ocr_factory)
    if pad_native > 0:
        for chart in charts:
            for box in chart.boxes:
                box.points = _pad_box(box.points, pad_native)
    val = _val_indices(charts, val_share, seed)
    run_dir = Path(export_root) / run_name
    views_dir = run_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    train_lines: list[str] = []
    val_lines: list[str] = []
    for index, chart in enumerate(charts):
        image = load_image(Path(chart.image))
        safe_id = chart.chart_id.replace("/", "_").replace("\\", "_")
        lines = val_lines if index in val else train_lines
        for view in chart_views(image, chart.boxes):
            records = [
                {
                    "transcription": IGNORE_TRANSCRIPTION if box.ignore else box.text,
                    "points": [[round(float(x), 2), round(float(y), 2)] for x, y in box.points],
                }
                for box in view_boxes(chart.boxes, view)
            ]
            if not records:
                continue
            filename = f"{safe_id}_{view.name}.png"
            cv2.imwrite(str(views_dir / filename), view.image)
            lines.append(f"views/{filename}\t{json.dumps(records, ensure_ascii=False)}")
    for name, lines in (("train.txt", train_lines), ("val.txt", val_lines)):
        (run_dir / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "charts": len(charts),
        "val_charts": len(val),
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``build-det-dataset``."""
    parser = argparse.ArgumentParser(
        prog="build-det-dataset",
        description="Export done hand labels as a PaddleOCR text-detection dataset.",
    )
    parser.add_argument("run_name", nargs="?", default="run1", help="run directory under the export root")
    parser.add_argument("--queue", default=DEFAULT_QUEUE, help="queue JSON file")
    parser.add_argument("--labels-root", default=DEFAULT_LABELS_ROOT, help="per-chart label file root")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="export root directory")
    parser.add_argument("--benetech-root", default=DEFAULT_BENETECH_ROOT, help="Benetech train data root")
    parser.add_argument("--auto-ocr-root", default=DEFAULT_AUTO_OCR_ROOT, help="production OCR cache root")
    parser.add_argument("--first", type=int, default=None, help="export only the first N done charts")
    parser.add_argument("--val-share", type=float, default=0.1, help="validation share, per chart")
    parser.add_argument(
        "--pad-native",
        type=float,
        default=0.0,
        help="grow every exported box by this many native pixels on each side "
        "(towards the stock detector's unclip-dilated geometry)",
    )
    parser.add_argument(
        "--extra-auto",
        action="append",
        choices=["scatter"],
        default=[],
        help="add auto-labelled data (Benetech scatter charts)",
    )
    args = parser.parse_args(argv)
    stats = build_dataset(
        queue_path=args.queue,
        labels_root=args.labels_root,
        export_root=args.export_root,
        run_name=args.run_name,
        first=args.first,
        val_share=args.val_share,
        extra_auto=args.extra_auto,
        pad_native=args.pad_native,
        benetech_root=args.benetech_root,
        auto_ocr_root=args.auto_ocr_root,
    )
    print(
        f"wrote {stats['run_dir']}: {stats['charts']} charts "
        f"({stats['charts'] - stats['val_charts']} train / {stats['val_charts']} val), "
        f"train.txt {stats['train_lines']} lines, val.txt {stats['val_lines']} lines"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
