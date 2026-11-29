"""Score recognisers on exported recognition crops (round-3 spec 4.3).

Runs a recogniser over the crops written by ``build-rec-dataset`` and compares its
text with the label that crop was exported with, using the benchmark's own
``label_matches`` rule (exact, and tolerant as ``bench-axes`` scores labels). The
result is split by the detector geometry that produced each crop, because that is
what the fine-tune is meant to improve and what the stock mix must not regress.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sci_fi_parser.benchmark import det_eval
from sci_fi_parser.benchmark.axes import label_matches

GEOMETRIES = ("fine_tuned", "stock")
BATCH_SIZE = 32


def load_pairs(list_file: Path) -> list[tuple[Path, str]]:
    """``(crop path, label)`` pairs of a PaddleOCR rec list file, paths made absolute."""

    list_file = Path(list_file)
    pairs: list[tuple[Path, str]] = []
    for line in list_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        relative, _, text = line.partition("\t")
        pairs.append((list_file.parent / relative, text))
    return pairs


def geometry_of(crop: Path) -> str:
    """Which detector produced the crop, read from the filename ``build-rec-dataset`` writes."""

    for geometry in GEOMETRIES:
        if f"_{geometry}_" in Path(crop).name:
            return geometry
    return "unknown"


def read_crop(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"could not read recognition crop: {path}")
    return image


def recognise(rec_model: Any, images: Sequence[np.ndarray]) -> list[str]:
    """Text of every crop, in order, from the production recogniser object."""

    texts: list[str] = []
    for start in range(0, len(images), BATCH_SIZE):
        for result in rec_model(list(images[start : start + BATCH_SIZE])):
            text = result["rec_text"]
            if isinstance(text, (list, tuple)):  # return_word_box=True: (text, words)
                text = text[0]
            texts.append(str(text))
    return texts


def score(pairs: Sequence[tuple[Path, str]], texts: Sequence[str]) -> dict[str, dict[str, float]]:
    """Exact and tolerant match rates per geometry, plus an ``all`` row."""

    tallies: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "exact": 0, "tolerant": 0})
    for (crop, truth), text in zip(pairs, texts, strict=True):
        for key in (geometry_of(crop), "all"):
            row = tallies[key]
            row["n"] += 1
            row["exact"] += int(label_matches(text, truth, tolerant=False))
            row["tolerant"] += int(label_matches(text, truth, tolerant=True))
    return {
        key: {
            "n": row["n"],
            "exact": row["exact"] / row["n"],
            "tolerant": row["tolerant"] / row["n"],
        }
        for key, row in tallies.items()
        if row["n"]
    }


def evaluate(pairs: Sequence[tuple[Path, str]], rec_model: Any) -> dict[str, dict[str, float]]:
    images = [read_crop(crop) for crop, _ in pairs]
    return score(pairs, recognise(rec_model, images))


def build_rec_model(model_dir: str | Path | None = None) -> Any:
    """The recogniser of a PaddleOCR engine built exactly as production builds it."""

    engine = det_eval.build_engine(rec_model_dir=model_dir)
    return engine.paddlex_pipeline.text_rec_model


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir", type=Path, help="directory written by build-rec-dataset")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument(
        "--rec-model-dir",
        type=Path,
        default=None,
        help="fine-tuned recogniser to compare with the stock one (default: stock only)",
    )
    args = parser.parse_args(argv)

    pairs = load_pairs(args.dataset_dir / f"{args.split}.txt")
    report = {"stock": evaluate(pairs, build_rec_model(None))}
    if args.rec_model_dir is not None:
        report["tuned"] = evaluate(pairs, build_rec_model(args.rec_model_dir))
    print(json.dumps({"dataset": str(args.dataset_dir), "split": args.split, "models": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
