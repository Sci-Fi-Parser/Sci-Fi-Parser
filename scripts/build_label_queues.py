"""Build the labelling queues of spec 4.2 and the detection eval queue of section 6 (E3).

Writes into ``--out-dir`` (default ``train_data/text_labels``):

* ``queue_train.json``  -- 180 fund + 120 Benetech entries, interleaved F B F B F
* ``queue_eval.json``   -- 36 fund + 24 Benetech test-split entries (E3)
* ``pool_benetech_stems.json`` -- the ``bench-axes --exclude`` file for selection set S-B

Fund samples are dev2 (all usable charts) plus label_pool; label_pool is filtered by
every filing_id present in dev, dev2, test or tagged, while dev2 keeps all of its own
usable charts (its filings are disjoint from the other samples' anyway).  Run after
Step 0 (``--fixable`` and ``--baseline-dir``) and after the samples are classified
(``classify_mf.py``) and OCR'd (``ocr_all.py``).

Usage:
    uv run python scripts/build_label_queues.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sci_fi_parser.labelling.pools import (
    QUEUE_VERSION,
    benetech_pool,
    build_eval_queue,
    build_queue,
    funds_pool,
    s_b_exclude_stems,
)

DEFAULT_FIXABLE = Path("reports/detector/step0/fixable_dev.json")
DEFAULT_BASELINE_DIR = Path("reports/detector/step0/baseline")
DEFAULT_OUT_DIR = Path("train_data/text_labels")
DEFAULT_BENETECH_DATA = Path("train_data/benetech_raw/train")
DEFAULT_DEV2 = Path("train_data/mf_filings/dev2")
DEFAULT_LABEL_POOL = Path("train_data/mf_filings/label_pool")
DEFAULT_DET_EVAL = Path("train_data/mf_filings/det_eval")
DEFAULT_EXCLUDE_SAMPLES = (
    Path("train_data/mf_filings/dev"),
    Path("train_data/mf_filings/dev2"),
    Path("train_data/mf_filings/test"),
    Path("train_data/mf_filings/tagged"),
)


def _filing_ids(sample: Path) -> set[str]:
    """Every filing_id of a fetched sample, read from its ``meta.jsonl``."""

    ids = set()
    for line in (sample / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["filing_id"])
    return ids


def _load_fixable_stems(path: Path) -> list[str]:
    """The ``fixable`` stems of Step 0's ``fixable_dev.json`` (``{"fixable": [{"stem": ...}]}``)."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    fixable = payload["fixable"] if isinstance(payload, dict) else payload
    return [str(entry["stem"] if isinstance(entry, dict) else entry) for entry in fixable]


def _baseline_records(baseline_dir: Path) -> list[dict[str, Any]]:
    """The ``charts`` list of the dev ``results_*_detected.json`` of a Step 0 baseline dir."""

    candidates = sorted(baseline_dir.glob("results_*_detected.json"))
    dev = [path for path in candidates if "dev" in path.name]
    path = (dev or candidates)[0]
    return json.loads(path.read_text(encoding="utf-8"))["charts"]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixable", type=Path, default=DEFAULT_FIXABLE, help="Step 0 fixable_dev.json")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--benetech-data", type=Path, default=DEFAULT_BENETECH_DATA)
    parser.add_argument("--dev2", type=Path, default=DEFAULT_DEV2, help="fund sample used in full")
    parser.add_argument(
        "--label-pool", type=Path, default=DEFAULT_LABEL_POOL, help="fund sample, filings excluded"
    )
    parser.add_argument("--det-eval", type=Path, default=DEFAULT_DET_EVAL)
    parser.add_argument(
        "--exclude-samples",
        type=Path,
        nargs="+",
        default=list(DEFAULT_EXCLUDE_SAMPLES),
        help="samples whose filing_ids are never labelled (dev, dev2, test, tagged)",
    )
    arguments = parser.parse_args(argv)

    if not arguments.fixable.exists():
        parser.error(f"--fixable not found: {arguments.fixable} (run Step 0 first)")
    fixable_stems = _load_fixable_stems(arguments.fixable)
    records = _baseline_records(arguments.baseline_dir)

    # label_pool must not contain any filing of dev, dev2, test or tagged; dev2 itself
    # contributes all of its own usable charts (disjoint from the other samples).
    excluded = set().union(*(_filing_ids(sample) for sample in arguments.exclude_samples))
    dev2_excluded = excluded - _filing_ids(arguments.dev2)

    benetech_entries = benetech_pool(arguments.benetech_data, "dev", fixable_stems, records)
    funds_entries = funds_pool([arguments.dev2], dev2_excluded) + funds_pool([arguments.label_pool], excluded)
    queue_train = {"version": QUEUE_VERSION, "charts": build_queue(funds_entries, benetech_entries)}
    queue_eval = {
        "version": QUEUE_VERSION,
        "charts": build_eval_queue(arguments.det_eval, excluded, arguments.benetech_data),
    }
    stems = s_b_exclude_stems(benetech_entries)

    _write_json(arguments.out_dir / "queue_train.json", queue_train)
    _write_json(arguments.out_dir / "queue_eval.json", queue_eval)
    _write_json(arguments.out_dir / "pool_benetech_stems.json", stems)

    def tier_counts(entries: list[dict[str, Any]]) -> dict[str, int]:
        return {tier: sum(1 for entry in entries if entry["tier"] == tier) for tier in "ABC"}

    print(f"queue_train.json: {len(queue_train['charts'])} charts")
    print(f"  funds    {len(funds_entries):4d}  tiers {tier_counts(funds_entries)}")
    print(f"  benetech {len(benetech_entries):4d}  tiers {tier_counts(benetech_entries)}")
    print(f"queue_eval.json: {len(queue_eval['charts'])} charts")
    print(f"pool_benetech_stems.json: {len(stems['stems'])} stems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
