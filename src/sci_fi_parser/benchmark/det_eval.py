"""Detection-only evaluation (E3) of the text detector on hand-labelled charts.

Spec section 6. Reads an eval queue (``--queue``, default
``train_data/text_labels/queue_eval.json``) plus the labelled per-chart files
(``train_data/text_labels/charts/<source>/<name>.json``; non-ignore boxes are truth,
ignore boxes are ignore) and scores the detector alone against them.

Predictions are the detector alone on the primary view of each chart — the enlarged
image when the production pipeline enlarges that chart (same constants and
``cv2.INTER_CUBIC`` interpolation as ``object_detection/ocr.py``), else the native
image — obtained by driving the production engine's det model
(``engine.paddlex_pipeline.text_det_model``) directly, with the returned polygons
mapped back to native pixels. Matching is polygon IoU >= 0.5, greedy by IoU
descending, one-to-one; predictions matching an ignore box are removed from both
counts. Reported per source (funds / benetech): precision, recall, H-mean,
small-text recall (truth short side <= 12 px native; short side = min side of
``cv2.minAreaRect``) and merge rate.

Interpretation choices where the spec leaves room:

- Polygon IoU uses ``cv2.intersectConvexConvex`` when both polygons are convex (every
  detector quad and every labelled rectangle is), which is exact for convex
  polygons; non-convex polygons fall back to shapely (a paddlex dependency).
- "Predictions matching an ignore box are removed from both counts": a prediction
  whose IoU with any ignore box is >= 0.5 (the same matching rule) is dropped
  entirely — it is neither a match nor a false positive — and ignore boxes are
  never truth.
- Merge rate denominator is all non-ignore truth boxes: the share of truth boxes
  that are left unmatched because a single kept prediction covers >= 50% of their
  area and >= 50% of another truth box's area. The covering prediction may itself
  be matched to a different truth box. The unmatched count is reported alongside.
- Only label files with status "done" or "unsure" are scored; todo / skipped /
  missing files are listed under "skipped" in the report.
- Metrics with an empty denominator are reported as null ("-" in the table), not 0.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from paddleocr import PaddleOCR  # type: ignore[import-untyped]

from sci_fi_parser.benchmark.funds import load_image
from sci_fi_parser.object_detection.ocr import (
    _MAX_UPSCALE,
    _MIN_UPSCALE,
    _UPSCALED_LONG_SIDE,
    _exported_model_name,
)

# Matching rule (spec section 6): polygon IoU >= 0.5, greedy by IoU descending, one-to-one.
IOU_THRESHOLD = 0.5
# Small text: truth short side <= 12 px in native pixels (min side of cv2.minAreaRect).
SMALL_TEXT_MAX_SHORT_SIDE = 12.0
# A merged-away truth box is covered >= 50% by one prediction that also covers >= 50%
# of another truth box.
MERGE_COVER_THRESHOLD = 0.5
# Label files with these statuses are scored.
SCORED_STATUSES = ("done", "unsure")

# A polygon is an (n, 2) array of xy points in image pixels.
Polygon = np.ndarray
# predict(view) -> polygons in view pixel coordinates.
PredictFn = Callable[[np.ndarray], list[Polygon]]
ImageReader = Callable[[str], np.ndarray | None]


def _points(poly: Any) -> np.ndarray:
    return np.asarray(poly, dtype=np.float64).reshape(-1, 2)


def _contour(points: np.ndarray) -> np.ndarray:
    return points.astype(np.float32).reshape(-1, 1, 2)


def polygon_area(poly: Any) -> float:
    points = _points(poly)
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(_contour(points)))


def _is_convex(points: np.ndarray) -> bool:
    return len(points) < 4 or bool(cv2.isContourConvex(_contour(points)))


def intersection_area(first: Any, second: Any) -> float:
    """Intersection area of two simple polygons.

    Convex pairs (every detector quad and every labelled rectangle) use
    ``cv2.intersectConvexConvex``, which is exact for convex polygons; non-convex
    polygons fall back to shapely.
    """
    a, b = _points(first), _points(second)
    if len(a) < 3 or len(b) < 3:
        return 0.0
    if _is_convex(a) and _is_convex(b):
        area, _ = cv2.intersectConvexConvex(_contour(a), _contour(b))
        return float(area)
    from shapely.geometry import Polygon  # type: ignore[import-untyped]

    intersection = Polygon(a).intersection(Polygon(b))
    return float(intersection.area) if not intersection.is_empty else 0.0


def polygon_iou(first: Any, second: Any) -> float:
    intersection = intersection_area(first, second)
    union = polygon_area(first) + polygon_area(second) - intersection
    return intersection / union if union > 0 else 0.0


def coverage(pred: Any, truth: Any) -> float:
    """Share of ``truth``'s area covered by ``pred``."""
    area = polygon_area(truth)
    return intersection_area(pred, truth) / area if area > 0 else 0.0


def short_side(poly: Any) -> float:
    """Short side of the minimum-area rotated rectangle (``cv2.minAreaRect``)."""
    points = _points(poly)
    if len(points) < 3:
        return 0.0
    return float(min(cv2.minAreaRect(_contour(points))[1]))


def primary_view(image: np.ndarray) -> tuple[np.ndarray, float]:
    """The primary view the production pipeline feeds the detector, and its scale.

    Mirrors ``Ocr.run_ocr``: the long side is scaled towards ``_UPSCALED_LONG_SIDE``
    px, capped at ``_MAX_UPSCALE``, with ``cv2.INTER_CUBIC``; when that scale reaches
    ``_MIN_UPSCALE`` the enlarged image is the primary view, otherwise the native
    image is. Returns ``(view, scale)`` with scale = view pixels per native pixel.
    """
    scale = min(_MAX_UPSCALE, _UPSCALED_LONG_SIDE / max(image.shape[:2]))
    if scale >= _MIN_UPSCALE:
        enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return enlarged, scale
    return image, 1.0


def build_engine(
    det_model_dir: str | Path | None = None,
    det_unclip_ratio: float | None = None,
    rec_model_dir: str | Path | None = None,
) -> PaddleOCR:
    """Build the production PaddleOCR engine exactly as ``Ocr`` does.

    With ``det_model_dir`` set, the exported model's directory and its model name
    (read from the dir's own config, see ``ocr._exported_model_name``) are passed as
    ``text_detection_model_dir`` / ``text_detection_model_name``. ``det_unclip_ratio``
    and ``rec_model_dir`` mirror the matching ``Ocr`` arguments.
    """
    det_settings: dict[str, Any] = {}
    if det_model_dir is not None:
        det_model_dir = Path(det_model_dir)
        det_settings = {
            "text_detection_model_name": _exported_model_name(det_model_dir),
            "text_detection_model_dir": str(det_model_dir),
        }
    if det_unclip_ratio is not None:
        det_settings["text_det_unclip_ratio"] = float(det_unclip_ratio)
    if rec_model_dir is not None:
        rec_model_dir = Path(rec_model_dir)
        det_settings |= {
            "text_recognition_model_name": _exported_model_name(rec_model_dir),
            "text_recognition_model_dir": str(rec_model_dir),
        }
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        return_word_box=True,
        **det_settings,
    )


def detect_polygons(engine: PaddleOCR, view: np.ndarray) -> list[Polygon]:
    """Run only the detection model of a PaddleOCR engine on one BGR image.

    Drives ``engine.paddlex_pipeline.text_det_model`` directly, the same call the
    OCR pipeline makes; called without overrides it uses the production detection
    parameters stored in the model itself. Returns polygons in view pixel
    coordinates (``dt_polys``).
    """
    results = list(engine.paddlex_pipeline.text_det_model([view]))
    polys = results[0].get("dt_polys")
    if polys is None:  # a numpy array is truthy-ambiguous; only None means "no boxes"
        polys = []
    return [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polys]


@dataclass(slots=True)
class Matches:
    """One-to-one greedy matches: (truth index, prediction index, IoU) triples."""

    pairs: list[tuple[int, int, float]]
    unmatched_truth: list[int]
    unmatched_pred: list[int]


def match_polygons(
    truth: list[Polygon], preds: list[Polygon], iou_threshold: float = IOU_THRESHOLD
) -> Matches:
    """Greedy one-to-one matching by IoU descending; only IoU >= ``iou_threshold`` pairs match."""
    candidates: list[tuple[float, int, int]] = []
    for ti, t in enumerate(truth):
        for pi, p in enumerate(preds):
            iou = polygon_iou(t, p)
            if iou >= iou_threshold:
                candidates.append((-iou, ti, pi))
    candidates.sort()  # IoU descending, deterministic tie-break on indices
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for neg_iou, ti, pi in candidates:
        if ti in used_truth or pi in used_pred:
            continue
        used_truth.add(ti)
        used_pred.add(pi)
        pairs.append((ti, pi, -neg_iou))
    return Matches(
        pairs,
        [i for i in range(len(truth)) if i not in used_truth],
        [i for i in range(len(preds)) if i not in used_pred],
    )


def remove_ignore_matches(
    preds: list[Polygon], ignore_boxes: list[Polygon], iou_threshold: float = IOU_THRESHOLD
) -> tuple[list[Polygon], list[Polygon]]:
    """Split predictions into (kept, removed); removed ones match an ignore box.

    "Matching an ignore box" uses the same IoU >= threshold rule as truth matching.
    Removed predictions leave both counts: they are neither matches nor false
    positives.
    """
    kept: list[Polygon] = []
    removed: list[Polygon] = []
    for p in preds:
        if any(polygon_iou(p, ignore) >= iou_threshold for ignore in ignore_boxes):
            removed.append(p)
        else:
            kept.append(p)
    return kept, removed


def merged_unmatched(
    truth: list[Polygon],
    preds: list[Polygon],
    unmatched_truth: list[int],
    cover_threshold: float = MERGE_COVER_THRESHOLD,
) -> list[int]:
    """Unmatched truth boxes merged away by a single prediction.

    A truth box counts as merged when one prediction covers >= ``cover_threshold``
    of its area and >= ``cover_threshold`` of another truth box's area. The
    prediction may itself be matched to a different truth box.
    """
    merged: list[int] = []
    for ti in unmatched_truth:
        if any(
            coverage(p, truth[ti]) >= cover_threshold
            and any(tj != ti and coverage(p, truth[tj]) >= cover_threshold for tj in range(len(truth)))
            for p in preds
        ):
            merged.append(ti)
    return merged


def score_chart(
    truth: list[Polygon],
    preds: list[Polygon],
    iou_threshold: float = IOU_THRESHOLD,
    small_max_short_side: float = SMALL_TEXT_MAX_SHORT_SIDE,
    cover_threshold: float = MERGE_COVER_THRESHOLD,
) -> dict[str, Any]:
    """Score one chart: matching, small-text and merge bookkeeping."""
    matches = match_polygons(truth, preds, iou_threshold)
    matched_truth = {ti for ti, _, _ in matches.pairs}
    small = [ti for ti, t in enumerate(truth) if short_side(t) <= small_max_short_side]
    return {
        "truth": len(truth),
        "predictions": len(preds),
        "matched": len(matches.pairs),
        "matches": [(ti, pi, iou) for ti, pi, iou in matches.pairs],
        "unmatched_truth": matches.unmatched_truth,
        "unmatched_pred": matches.unmatched_pred,
        "small_truth": small,
        "small_matched": sum(1 for ti in small if ti in matched_truth),
        "merged_unmatched": merged_unmatched(truth, preds, matches.unmatched_truth, cover_threshold),
    }


def aggregate_source(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average the per-chart scores of one source into the reported metrics."""
    truth = sum(r["truth"] for r in records)
    predictions = sum(r["predictions"] for r in records)
    matched = sum(r["matched"] for r in records)
    removed = sum(r["removed_by_ignore"] for r in records)
    precision = matched / predictions if predictions else None
    recall = matched / truth if truth else None
    if precision is None or recall is None or precision + recall == 0:
        hmean = None
    else:
        hmean = 2.0 * precision * recall / (precision + recall)
    small_truth = sum(len(r["small_truth"]) for r in records)
    small_matched = sum(r["small_matched"] for r in records)
    small_recall = small_matched / small_truth if small_truth else None
    unmatched = sum(len(r["unmatched_truth"]) for r in records)
    merged = sum(len(r["merged_unmatched"]) for r in records)
    merge_rate = merged / truth if truth else None
    return {
        "charts": len(records),
        "truth": truth,
        "predictions": predictions,
        "matched": matched,
        "false_positives": predictions - matched,
        "missed": truth - matched,
        "removed_by_ignore": removed,
        "precision": precision,
        "recall": recall,
        "hmean": hmean,
        "small_text": {"truth": small_truth, "matched": small_matched, "recall": small_recall},
        "merge": {
            "truth": truth,
            "unmatched": unmatched,
            "merged_unmatched": merged,
            "merge_rate": merge_rate,
        },
    }


def load_queue(path: str | Path) -> dict[str, Any]:
    """Load and validate an eval queue file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("charts"), list):
        raise ValueError(f"queue file {path} must hold {{'version': ..., 'charts': [...]}}")
    return data


def label_path(labels_root: str | Path, entry: dict[str, Any]) -> Path:
    """Per-chart label file of a queue entry: ``<labels_root>/<source>/<name>.json``."""
    chart_id = str(entry.get("chart_id", ""))
    source = str(entry.get("source") or chart_id.split("/", 1)[0])
    name = str(entry.get("name") or chart_id.split("/", 1)[-1])
    return Path(labels_root) / source / f"{name}.json"


def evaluate_chart(
    entry: dict[str, Any],
    label: dict[str, Any],
    predict: PredictFn,
    image_reader: ImageReader = cv2.imread,
) -> dict[str, Any]:
    """Evaluate one queue chart: detect on the primary view, match against the labels."""
    record: dict[str, Any] = {
        "chart_id": entry.get("chart_id"),
        "source": entry.get("source") or str(entry.get("chart_id", "")).split("/", 1)[0],
        "image": entry.get("image"),
        "status": label.get("status"),
    }
    image = image_reader(str(entry["image"]))
    if image is None:
        record["error"] = "image not readable"
        return record
    view, scale = primary_view(image)
    # Polygons come back in view pixels; map them to native pixels.
    preds = [np.asarray(p, dtype=np.float64).reshape(-1, 2) / scale for p in predict(view)]
    boxes = label.get("boxes") or []
    truth = [_points(b["points"]) for b in boxes if not b.get("ignore", False)]
    ignore = [_points(b["points"]) for b in boxes if b.get("ignore", False)]
    kept, removed = remove_ignore_matches(preds, ignore, IOU_THRESHOLD)
    record.update(score_chart(truth, kept))
    record["removed_by_ignore"] = len(removed)
    record["ignore"] = len(ignore)
    record["scale"] = scale
    return record


def _out_json_path(out: Path) -> Path:
    return out if out.suffix == ".json" else out / "det_eval.json"


def run_eval(
    queue_path: str | Path,
    predict: PredictFn,
    *,
    labels_root: str | Path | None = None,
    image_reader: ImageReader = cv2.imread,
    out: str | Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the whole eval queue through ``predict`` and build the report.

    ``predict`` is the detector on the primary view (injectable, so tests need no
    paddle); ``image_reader`` reads a chart image path. When ``out`` is given the
    report is written as JSON to it (a directory gets ``det_eval.json`` inside).
    """
    queue_path = Path(queue_path)
    labels_root = Path(labels_root) if labels_root is not None else queue_path.parent / "charts"
    entries = load_queue(queue_path)["charts"]
    if limit is not None:
        entries = entries[:limit]
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for entry in entries:
        path = label_path(labels_root, entry)
        if not path.exists():
            skipped.append({"chart_id": entry.get("chart_id"), "reason": "no label file"})
            continue
        label = json.loads(path.read_text(encoding="utf-8"))
        if label.get("status") not in SCORED_STATUSES:
            reason = f"status {label.get('status')!r} not scored"
            skipped.append({"chart_id": entry.get("chart_id"), "reason": reason})
            continue
        record = evaluate_chart(entry, label, predict, image_reader)
        if "error" in record:
            skipped.append({"chart_id": record["chart_id"], "reason": record["error"]})
            continue
        records.append(record)
    sources: dict[str, Any] = {}
    def source_of(e: dict[str, Any]) -> str:
        return str(e.get("source") or str(e.get("chart_id", "")).split("/", 1)[0])

    all_sources = sorted({source_of(e) for e in entries})
    for source in all_sources:
        sources[source] = aggregate_source([r for r in records if str(r["source"]) == source])
    report: dict[str, Any] = {
        "version": 1,
        "queue": str(queue_path),
        "labels_root": str(labels_root),
        "iou_threshold": IOU_THRESHOLD,
        "small_text_max_short_side_px": SMALL_TEXT_MAX_SHORT_SIDE,
        "merge_cover_threshold": MERGE_COVER_THRESHOLD,
        "scored_statuses": list(SCORED_STATUSES),
        "sources": sources,
        "charts": records,
        "skipped": skipped,
    }
    if out is not None:
        json_path = _out_json_path(Path(out))
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        report["out"] = str(json_path)
    return report


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


def format_table(report: dict[str, Any]) -> str:
    """The printed summary table, one row per source."""
    header = (
        f'{"source":<10} {"charts":>6} {"truth":>6} {"preds":>6} {"TP":>5} {"FP":>5} {"FN":>5} {"ign":>4}'
        f' {"precision":>9} {"recall":>7} {"H-mean":>7} {"small-rec":>9} {"merge-rate":>10}'
    )
    lines = [header]
    for source in sorted(report["sources"]):
        m = report["sources"][source]
        lines.append(
            f'{source:<10} {m["charts"]:>6} {m["truth"]:>6} {m["predictions"]:>6} {m["matched"]:>5}'
            f' {m["false_positives"]:>5} {m["missed"]:>5} {m["removed_by_ignore"]:>4}'
            f' {_percent(m["precision"]):>9} {_percent(m["recall"]):>7} {_percent(m["hmean"]):>7}'
            f' {_percent(m["small_text"]["recall"]):>9} {_percent(m["merge"]["merge_rate"]):>10}'
        )
    skipped = report.get("skipped") or []
    if skipped:
        lines.append(f"({len(skipped)} queue charts skipped: no scored label file)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--queue",
        type=Path,
        default=Path("train_data/text_labels/queue_eval.json"),
        help="eval queue JSON (default: %(default)s)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="root of the per-chart label files (default: <queue dir>/charts)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/detector/det_eval"),
        help="output directory for det_eval.json, or a .json file path (default: %(default)s)",
    )
    parser.add_argument(
        "--det-model-dir",
        type=Path,
        default=None,
        help="exported text detection model to evaluate instead of the stock one",
    )
    parser.add_argument(
        "--det-unclip-ratio",
        type=float,
        default=None,
        help="DB post-processing unclip ratio (margin around each detected polygon)",
    )
    parser.add_argument(
        "--rec-model-dir",
        type=Path,
        default=None,
        help="exported text recognition model (accepted for symmetry; detection-only)",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N queue charts")
    args = parser.parse_args(argv)
    if not args.queue.exists():
        parser.error(f"queue file not found: {args.queue}")
    engine = build_engine(args.det_model_dir, args.det_unclip_ratio, args.rec_model_dir)

    def predict(view: np.ndarray) -> list[Polygon]:
        return detect_polygons(engine, view)

    report = run_eval(
        args.queue,
        predict,
        labels_root=args.labels,
        out=args.out,
        limit=args.limit,
        image_reader=read_chart_image,
    )
    print(format_table(report))
    if "out" in report:
        print(f"wrote {report['out']}")


def read_chart_image(path: str) -> np.ndarray | None:
    """Chart image via the funds reader (GIF goes through PIL); None if unreadable.

    ``evaluate_chart`` records a None return as ``"image not readable"``.
    """
    try:
        return load_image(Path(path))
    except (ValueError, OSError):  # pragma: no cover - unreadable-file edge
        return None
