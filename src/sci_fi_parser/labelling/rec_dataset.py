"""Export detector crops as a PaddleOCR text-recognition training dataset.

Implements round-3 spec section 4.1. For every done chart of the training queue,
both the selected fine-tuned detector and the stock detector run on the native and,
when the production pipeline enlarges, enlarged views. Predicted polygons are
matched to non-ignore hand labels and cropped with the production ``CropByPolys``
routine. Charts, rather than individual crops, are split between train and val.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sci_fi_parser.benchmark import det_eval
from sci_fi_parser.benchmark.funds import load_image
from sci_fi_parser.benchmark.rec_reread import pipeline_cropper
from sci_fi_parser.labelling.export import _val_indices, load_done_charts

DEFAULT_QUEUE = "train_data/text_labels/queue_train.json"
DEFAULT_LABELS_ROOT = "train_data/text_labels/charts"
DEFAULT_EXPORT_ROOT = "train_data/text_labels/rec_export"
DEFAULT_DET_MODEL_DIR = "train_data/models/chart_det_n300auto"
DEFAULT_REC_MODEL_DIR = Path.home() / ".paddlex/official_models/PP-OCRv6_medium_rec"
# The production recogniser's label limit (PP-OCRv6_medium_rec.yml: max_text_length 25).
# Longer truth texts are truncated by PaddleOCR's label encoder, so the crop would be
# trained against a label that stops mid-string; they are dropped and counted instead.
REC_MAX_TEXT_LENGTH = 25


def load_character_dictionary(model_dir: Path | str = DEFAULT_REC_MODEL_DIR) -> set[str]:
    """Read the recogniser's character dictionary from its exported model config.

    PaddleX's ``CTCLabelDecode`` defaults to ``use_space_char=True`` and appends an
    ASCII space to the configured list, so the returned effective dictionary does too.
    A missing or malformed model dictionary is an error, never a guessed fallback.
    """

    model_dir = Path(model_dir)
    try:
        from paddlex.inference.models.utils.model_config import (  # type: ignore[import-untyped]
            load_model_config,
        )

        config = load_model_config(model_dir)
    except Exception as exc:
        raise RuntimeError(f"Could not read recogniser character dictionary from {model_dir}: {exc}") from exc
    characters = config.get("PostProcess", {}).get("character_dict") if isinstance(config, dict) else None
    if (
        not isinstance(characters, list)
        or not characters
        or any(not isinstance(character, str) or len(character) != 1 for character in characters)
    ):
        raise RuntimeError(
            f"Could not read recogniser character dictionary from {model_dir}: "
            "PostProcess.character_dict is missing or malformed"
        )
    return set(characters) | {" "}


def detector_views(image: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    """The upright views production OCR reads: native, plus enlarged when used."""

    views = [("native", image, 1.0)]
    primary, scale = det_eval.primary_view(image)
    if scale != 1.0:
        views.append(("upscaled", primary, scale))
    return views


def _drop_reason(
    text: str, characters: Collection[str], max_length: int = REC_MAX_TEXT_LENGTH
) -> str | None:
    if text == "":
        return "empty"
    if "\n" in text or "\r" in text:
        return "newline"
    if any(character not in characters for character in text):
        return "out_of_dictionary"
    if len(text) > max_length:
        return "too_long"
    return None


def build_dataset(
    *,
    queue_path: Path | str,
    labels_root: Path | str,
    export_root: Path | str,
    run_name: str = "run1",
    det_model_dir: Path | str = DEFAULT_DET_MODEL_DIR,
    det_unclip_ratio: float = 2.0,
    first: int | None = None,
    val_share: float = 0.1,
    seed: int = 0,
    rec_model_dir: Path | str = DEFAULT_REC_MODEL_DIR,
    character_dict: Collection[str] | None = None,
) -> dict[str, Any]:
    """Build the mixed fine-tuned/stock recognition crop dataset.

    ``character_dict`` is injectable for tests; production reads it from the installed
    recogniser. The same unclip ratio is used for both detectors so their learned box
    geometry is the only difference between the two crop sources.
    """

    queue = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    charts = load_done_charts(queue.get("charts", []), labels_root, queue_path, first=first)
    characters = (
        set(character_dict) if character_dict is not None else load_character_dictionary(rec_model_dir)
    )
    engines = (
        ("fine_tuned", det_eval.build_engine(det_model_dir, det_unclip_ratio, None)),
        ("stock", det_eval.build_engine(None, det_unclip_ratio, None)),
    )
    cropper = pipeline_cropper()
    val = _val_indices(charts, val_share, seed)
    run_dir = Path(export_root) / run_name
    crops_dir = run_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    train_lines: list[str] = []
    val_lines: list[str] = []
    crops_written = {"fine_tuned": 0, "stock": 0}
    drops = {"empty": 0, "newline": 0, "out_of_dictionary": 0, "too_long": 0}

    for chart_index, chart in enumerate(charts):
        image = load_image(Path(chart.image))
        safe_id = chart.chart_id.replace("/", "_").replace("\\", "_")
        lines = val_lines if chart_index in val else train_lines
        truth_boxes = [box for box in chart.boxes if not box.ignore]
        for view_name, view, scale in detector_views(image):
            truth = [np.asarray(box.points, dtype=np.float64) * scale for box in truth_boxes]
            found: dict[str, tuple[list[np.ndarray], list[tuple[int, str, float]]]] = {}
            for geometry, engine in engines:
                predictions = det_eval.detect_polygons(engine, view)
                matches = det_eval.match_polygons(truth, predictions)
                accepted: list[tuple[int, str, float]] = []
                for truth_index, prediction_index, iou in matches.pairs:
                    text = truth_boxes[truth_index].text
                    reason = _drop_reason(text, characters)
                    if reason is not None:
                        drops[reason] += 1
                    else:
                        accepted.append((prediction_index, text, iou))
                found[geometry] = (predictions, accepted)
            # Spec 4.1: the stock crops are added in the same number as the fine-tuned ones,
            # from the same charts. Stock matches the tight boxes less often and sometimes
            # more (merged labels); when it has more, keep only its best matches by IoU so
            # the mix stays balanced. A chart/view where the fine-tune matched nothing keeps
            # its stock crops: they still teach the geometry the rest of the pipeline emits.
            fine_count = len(found["fine_tuned"][1])
            for geometry, (predictions, accepted) in found.items():
                if geometry == "stock" and 0 < fine_count < len(accepted):
                    accepted = sorted(accepted, key=lambda item: (-item[2], item[0]))[:fine_count]
                if not accepted:
                    continue
                quads = [predictions[prediction_index] for prediction_index, _, _ in accepted]
                cropped = list(cropper(view, quads))
                if len(cropped) != len(accepted):
                    raise RuntimeError(
                        f"Cropper returned {len(cropped)} crops for {len(accepted)} polygons "
                        f"on {chart.chart_id} ({view_name}, {geometry})"
                    )
                for index, ((_, text, _), crop) in enumerate(zip(accepted, cropped, strict=True)):
                    filename = f"{safe_id}_{view_name}_{geometry}_{index:04d}.png"
                    crop_path = crops_dir / filename
                    if not cv2.imwrite(str(crop_path), crop):
                        raise RuntimeError(f"Could not write recognition crop {crop_path}")
                    relative_path = (Path("crops") / filename).as_posix()
                    lines.append(f"{relative_path}\t{text}")
                    crops_written[geometry] += 1

    for name, lines in (("train.txt", train_lines), ("val.txt", val_lines)):
        (run_dir / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "charts": len(charts),
        "crops_written": crops_written,
        "drops": drops,
        "train_charts": len(charts) - len(val),
        "val_charts": len(val),
        "train_lines": len(train_lines),
        "val_lines": len(val_lines),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``build-rec-dataset``."""

    parser = argparse.ArgumentParser(
        prog="build-rec-dataset",
        description="Export matched detector crops as a PaddleOCR text-recognition dataset.",
    )
    parser.add_argument("run_name", nargs="?", default="run1", help="run directory under the export root")
    parser.add_argument("--queue", default=DEFAULT_QUEUE, help="training queue JSON file")
    parser.add_argument("--labels-root", default=DEFAULT_LABELS_ROOT, help="per-chart label file root")
    parser.add_argument(
        "--export-root", default=DEFAULT_EXPORT_ROOT, help="recognition export root directory"
    )
    parser.add_argument(
        "--det-model-dir", default=DEFAULT_DET_MODEL_DIR, help="fine-tuned detection model directory"
    )
    parser.add_argument(
        "--det-unclip-ratio", type=float, default=2.0, help="DB unclip ratio for both detectors"
    )
    parser.add_argument("--val-share", type=float, default=0.1, help="validation share, split per chart")
    parser.add_argument("--first", type=int, default=None, help="export only the first N done charts")
    args = parser.parse_args(argv)
    stats = build_dataset(
        queue_path=args.queue,
        labels_root=args.labels_root,
        export_root=args.export_root,
        run_name=args.run_name,
        det_model_dir=args.det_model_dir,
        det_unclip_ratio=args.det_unclip_ratio,
        first=args.first,
        val_share=args.val_share,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
