"""Tests for the labelling data pools and queue builder (spec 4.2, section 6 E3).

All fixtures are synthetic and live in ``tmp_path``; nothing here touches
``train_data/`` or ``reports/``, and the production pipeline self-check is replaced by
an injected fake, so no Paddle run happens.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from sci_fi_parser.labelling import pools
from sci_fi_parser.labelling.pools import (
    benetech_pool,
    build_eval_queue,
    build_queue,
    funds_pool,
    s_b_exclude_stems,
)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_label_queues import main as build_queues_main  # noqa: E402

BENETECH_TYPES = ("vertical_bar", "line", "horizontal_bar")


# ---------------------------------------------------------------- fixtures


def _stems(split: str, count: int, prefix: str = "c") -> list[str]:
    """``count`` synthetic stems that ``chart_split`` puts in ``split``."""

    from sci_fi_parser.benchmark.axes import chart_split

    found: list[str] = []
    index = 0
    while len(found) < count:
        stem = f"{prefix}{index:04d}"
        if chart_split(stem) == split:
            found.append(stem)
        index += 1
    return found


def _polygon(x: float, y: float) -> dict:
    return {"x0": x, "y0": y, "x1": x + 20, "y1": y, "x2": x + 20, "y2": y + 12, "x3": x, "y3": y + 12}


def _benetech_annotation(chart_type: str) -> dict:
    return {
        "source": "extracted",
        "chart-type": chart_type,
        "text": [
            {"id": 1, "text": "Jan", "polygon": _polygon(0, 200)},
            {"id": 2, "text": "Feb", "polygon": _polygon(30, 200)},
            {"id": 3, "text": "0", "polygon": _polygon(0, 150)},
            {"id": 4, "text": "10", "polygon": _polygon(0, 50)},
        ],
        "axes": {
            "x-axis": {
                "ticks": [
                    {"id": 1, "tick_pt": {"x": 10, "y": 206}},
                    {"id": 2, "tick_pt": {"x": 40, "y": 206}},
                ]
            },
            "y-axis": {
                "ticks": [{"id": 3, "tick_pt": {"x": 5, "y": 156}}, {"id": 4, "tick_pt": {"x": 6, "y": 56}}]
            },
        },
    }


def _make_benetech_dir(root: Path, charts: list[tuple[str, str]]) -> Path:
    """A Benetech-style data root with ``annotations/`` (and empty ``images/``)."""

    data = root / "benetech_raw" / "train"
    (data / "annotations").mkdir(parents=True, exist_ok=True)
    (data / "images").mkdir(parents=True, exist_ok=True)
    for stem, chart_type in charts:
        (data / "annotations" / f"{stem}.json").write_text(json.dumps(_benetech_annotation(chart_type)))
        (data / "images" / f"{stem}.jpg").write_bytes(b"")
    return data


def _baseline_record(stem: str, both_tolerant: bool, wrong=(("Mar", ""),), extra=("Zed",)) -> dict:
    return {
        "stem": stem,
        "chart_type": "line",
        "both_tolerant": both_tolerant,
        "failures": {"wrong_labels": [list(pair) for pair in wrong], "extra_labels": list(extra)},
    }


def _benetech_fixture(
    tmp_path: Path, a: int, b: int, c: int
) -> tuple[Path, list[str], list[dict], dict[str, str]]:
    """dev-split Benetech dir with ``a`` fixable, ``b`` failing and ``c`` clean charts (types cyclic).

    Returns (data dir, fixable stems, baseline records, stem -> chart type).
    """

    stems = _stems("dev", a + b + c)
    type_of = {stem: BENETECH_TYPES[index % 3] for index, stem in enumerate(stems)}
    data = _make_benetech_dir(tmp_path, list(type_of.items()))
    fixable = stems[:a]
    records = [_baseline_record(stem, False) for stem in stems[: a + b]] + [
        _baseline_record(stem, True, wrong=(), extra=()) for stem in stems[a + b :]
    ]
    return data, fixable, records, type_of


def _make_funds_sample(root: Path, dirname: str, charts: list[dict], *, write_classes: bool = True) -> Path:
    """An mf_filings-style sample: ``meta.jsonl``, ``classes.jsonl``, ``ocr/<name>.json``."""

    sample = root / dirname
    (sample / "images").mkdir(parents=True)
    meta, classes = [], []
    for spec in charts:
        name = spec["name"]
        meta.append({"name": name, "filing_id": spec["filing_id"], "before": "before", "after": "after"})
        classes.append({"name": name, "label": spec["label"], "top": []})
        (sample / "images" / name).write_bytes(b"\xff\xd8\xff")
        if spec.get("ocr", True):
            (sample / "ocr").mkdir(exist_ok=True)
            tokens = [
                {
                    "token_id": f"t{index}",
                    "original_text": f"tok{index}",
                    "normalized_text": f"tok{index}",
                    "confidence": confidence,
                    "box": {"left": 0.0, "top": 0.0, "right": 5.0, "bottom": 5.0},
                }
                for index, confidence in enumerate(spec.get("confs", [0.99]))
            ]
            (sample / "ocr" / f"{name}.json").write_text(
                json.dumps({"schema_version": "ocr-token-v1", "tokens": tokens})
            )
    (sample / "meta.jsonl").write_text("\n".join(json.dumps(row) for row in meta) + "\n")
    if write_classes:
        (sample / "classes.jsonl").write_text("\n".join(json.dumps(row) for row in classes) + "\n")
    return sample


def _fake_self_check(failing_names: set[str]):
    """A stand-in for the production pipeline self-check, keyed on the image file name."""

    def check(image_path: Path, ocr, chart_type: str, hints) -> list[str]:
        if Path(image_path).name in failing_names:
            return ["series_not_verified"]
        return []

    return check


def _prefix_mix_ok(queue: list[dict]) -> tuple[bool, int]:
    """Every prefix of length n keeps 3n/5 funds: floor(3n/5) <= funds <= ceil(3n/5)."""

    funds = 0
    for n, entry in enumerate(queue, start=1):
        if entry["source"] == "funds":
            funds += 1
        low, high = 3 * n // 5, -(-3 * n // 5)
        if not low <= funds <= high:
            return False, n
    return True, 0


# ---------------------------------------------------------------- benetech_pool


def test_benetech_pool_sizes_tiers_schema_and_context(tmp_path):
    data, fixable, records, type_of = _benetech_fixture(tmp_path, a=30, b=60, c=40)
    result = benetech_pool(data, "dev", fixable, records)

    assert len(result) == 90 + 30
    failing, clean = result[:90], result[90:]
    tiers = [entry["tier"] for entry in failing]
    assert set(tiers) <= {"A", "B"}
    assert tiers == sorted(tiers, key="AB".index)  # every tier A entry before every tier B entry
    assert all(entry["tier"] == "C" for entry in clean) and len(clean) == 30
    # each chart type at least 20 % of the 90 (30 per type are available in A+B here)
    counts = Counter(type_of[entry["name"]] for entry in failing)
    assert set(counts) == set(BENETECH_TYPES)
    assert all(count >= 18 for count in counts.values())
    # shared queue-entry schema
    for entry in result:
        assert set(entry) == {"chart_id", "source", "name", "image", "annotation", "tier", "split", "context"}
        assert entry["chart_id"] == f"benetech/{entry['name']}"
        assert entry["source"] == "benetech"
        assert entry["image"].endswith(f"images/{entry['name']}.jpg")
        assert entry["annotation"].endswith(f"annotations/{entry['name']}.json")
        assert entry["split"] == "dev"
    # missed ticks come from the baseline failures (wrong_labels + extra_labels)
    assert failing[0]["context"]["missed_ticks"] == ["Mar", "Zed"]
    assert clean[0]["context"]["missed_ticks"] == []
    # deterministic (tier C is a seed-0 sample)
    assert benetech_pool(data, "dev", fixable, records) == result


def test_benetech_pool_type_floor_pulls_from_later_tier(tmp_path):
    # 80 fixable line charts + 30 failing bar charts: the 90 must still hold >= 18 bars
    stems = _stems("dev", 110)
    type_of = {stem: "line" if index < 80 else "vertical_bar" for index, stem in enumerate(stems)}
    data = _make_benetech_dir(tmp_path, list(type_of.items()))
    records = [_baseline_record(stem, False) for stem in stems]
    result = benetech_pool(data, "dev", stems[:80], records)

    failing = result[:90]
    counts = Counter(type_of[entry["name"]] for entry in failing)
    assert len(failing) == 90
    assert counts["vertical_bar"] == 18  # the 20 % floor, filled from tier B
    assert counts["line"] == 72
    assert len(result) == 90  # no clean (both_tolerant true) charts exist


def test_benetech_pool_type_floor_when_tiers_do_not_allow(tmp_path):
    # only 5 failing horizontal bars exist: the floor cannot be met, all 5 are taken
    stems = _stems("dev", 85)
    type_of = {stem: "line" if index < 80 else "horizontal_bar" for index, stem in enumerate(stems)}
    data = _make_benetech_dir(tmp_path, list(type_of.items()))
    records = [_baseline_record(stem, False) for stem in stems]
    result = benetech_pool(data, "dev", stems[:80], records)

    assert len(result) == 85  # 90 wanted, only 85 failing charts exist
    assert sum(1 for entry in result if type_of[entry["name"]] == "horizontal_bar") == 5


# ---------------------------------------------------------------- funds_pool


def _funds_fixture(tmp_path: Path) -> tuple[Path, Path, set[str], set[str]]:
    """dev2-like and label_pool-like samples; returns (dev2, label_pool, excluded, failing names)."""

    dev2_charts = (
        [
            {"name": f"a{index:03d}.jpg", "filing_id": "f-a", "label": "line_chart", "confs": [0.99]}
            for index in range(100)
        ]
        + [
            {"name": f"b{index:03d}.jpg", "filing_id": "f-b", "label": "pie_chart", "confs": [0.5]}
            for index in range(60)
        ]
        + [
            {"name": f"c{index:03d}.jpg", "filing_id": "f-c", "label": "bar_chart", "confs": [0.99]}
            for index in range(50)
        ]
    )
    pool_charts = [
        {"name": "d000.jpg", "filing_id": "f-d", "label": "line_chart", "confs": [0.99]},
        {"name": "e000.jpg", "filing_id": "fid-excl", "label": "line_chart", "confs": [0.99]},
        {"name": "g000.jpg", "filing_id": "f-g", "label": "table", "confs": [0.99]},
        {"name": "h000.jpg", "filing_id": "f-h", "label": "pie_chart", "confs": [0.99], "ocr": False},
    ]
    dev2 = _make_funds_sample(tmp_path, "dev2", dev2_charts)
    label_pool = _make_funds_sample(tmp_path, "label_pool", pool_charts)
    failing = {f"a{index:03d}.jpg" for index in range(100)} | {"d000.jpg"}
    return dev2, label_pool, {"fid-excl"}, failing


def test_funds_pool_tiers_sizes_exclusion_and_schema(tmp_path):
    dev2, label_pool, excluded, failing = _funds_fixture(tmp_path)
    result = funds_pool([dev2, label_pool], excluded, self_check=_fake_self_check(failing))

    assert len(result) == 140 + 40
    tier_a, tier_b, clean = result[:101], result[101:140], result[140:]
    assert all(entry["tier"] == "A" for entry in tier_a)  # 100 from dev2 + d000 from label_pool
    assert all(entry["tier"] == "B" for entry in tier_b)  # low-confidence pies, 39 of the 60 taken
    assert len(clean) == 40 and all(entry["tier"] == "C" for entry in clean)
    names = {entry["name"] for entry in result}
    assert "e000.jpg" not in names  # excluded filing_id
    assert "g000.jpg" not in names  # not a line/pie/bar chart
    assert "h000.jpg" not in names  # no OCR cache yet, so not usable
    for entry in result:
        assert set(entry) == {"chart_id", "source", "name", "image", "data_dir", "tier", "context"}
        assert entry["chart_id"] == f"funds/{entry['name']}"
        assert entry["source"] == "funds"
        assert entry["image"] == f"{entry['data_dir']}/images/{entry['name']}"
    assert tier_a[0]["context"]["self_check"] == "series_not_verified"
    assert tier_b[0]["context"]["self_check"] == "low_confidence_token"
    assert clean[0]["context"]["self_check"] == "none"
    # deterministic (tier C is a seed-0 sample)
    assert funds_pool([dev2, label_pool], excluded, self_check=_fake_self_check(failing)) == result


def test_funds_pool_requires_classes_jsonl(tmp_path):
    sample = _make_funds_sample(
        tmp_path, "raw", [{"name": "x.jpg", "filing_id": "f-x", "label": "line_chart"}], write_classes=False
    )
    with pytest.raises(FileNotFoundError, match="classify"):
        funds_pool([sample], set(), self_check=_fake_self_check(set()))


# ---------------------------------------------------------------- build_queue


def _entry(source: str, index: int, tier: str) -> dict:
    return {"source": source, "name": f"{source[0]}{index:03d}", "tier": tier}


def test_build_queue_prefix_mix_and_tier_order():
    funds = [_entry("funds", index, tier) for index, tier in enumerate(["A"] * 60 + ["B"] * 60 + ["C"] * 60)]
    benetech = [
        _entry("benetech", index, tier) for index, tier in enumerate(["A"] * 40 + ["B"] * 40 + ["C"] * 40)
    ]
    queue = build_queue(funds, benetech)

    assert len(queue) == 300
    assert [entry["source"] for entry in queue[:5]] == ["funds", "benetech", "funds", "benetech", "funds"]
    ok, bad_n = _prefix_mix_ok(queue)
    assert ok, f"prefix of length {bad_n} breaks the 60/40 mix"
    # each source keeps its own order, so tiers stay ordered within it
    funds_out = [entry for entry in queue if entry["source"] == "funds"]
    benetech_out = [entry for entry in queue if entry["source"] == "benetech"]
    assert funds_out == funds and benetech_out == benetech
    assert [entry["tier"] for entry in funds_out] == sorted((e["tier"] for e in funds_out), key="ABC".index)
    assert [entry["tier"] for entry in benetech_out] == sorted(
        (e["tier"] for e in benetech_out), key="ABC".index
    )


def test_build_queue_small_exact_pattern():
    queue = build_queue(
        [_entry("funds", i, "A") for i in range(3)], [_entry("benetech", i, "B") for i in range(2)]
    )
    assert [entry["source"] for entry in queue] == ["funds", "benetech", "funds", "benetech", "funds"]


def test_build_queue_unbalanced_sources_still_complete():
    queue = build_queue([_entry("funds", i, "A") for i in range(10)], [_entry("benetech", 0, "B")])
    assert len(queue) == 11
    assert {entry["name"] for entry in queue} == {f"f{i:03d}" for i in range(10)} | {"b000"}


# ---------------------------------------------------------------- build_eval_queue / exclude file


def test_build_eval_queue_counts_splits_and_determinism(tmp_path):
    det_eval_charts = (
        [
            {"name": f"l{index:02d}.jpg", "filing_id": f"ef-l{index}", "label": "line_chart"}
            for index in range(40)
        ]
        + [
            {"name": f"p{index:02d}.jpg", "filing_id": f"ef-p{index}", "label": "pie_chart"}
            for index in range(20)
        ]
        + [
            {"name": f"b{index:02d}.jpg", "filing_id": f"ef-b{index}", "label": "bar_chart"}
            for index in range(20)
        ]
        + [{"name": "x.jpg", "filing_id": "fid-excl", "label": "line_chart"}]
    )
    det_eval = _make_funds_sample(tmp_path, "det_eval", det_eval_charts)
    test_stems = _stems("test", 60, prefix="t")
    type_of = {stem: BENETECH_TYPES[index % 3] for index, stem in enumerate(test_stems)}
    benetech = _make_benetech_dir(tmp_path, list(type_of.items()))

    result = build_eval_queue(det_eval, {"fid-excl"}, benetech)

    funds_entries, benetech_entries = result[:36], result[36:]
    assert len(funds_entries) == 36 and len(benetech_entries) == 24
    assert all(entry["source"] == "funds" and entry["tier"] == "C" for entry in funds_entries)
    assert all(entry["name"] != "x.jpg" for entry in funds_entries)  # excluded filing
    assert all(entry["data_dir"] == str(det_eval) for entry in funds_entries)
    counts = Counter(type_of[entry["name"]] for entry in benetech_entries)
    assert counts == {"vertical_bar": 10, "line": 10, "horizontal_bar": 4}
    from sci_fi_parser.benchmark.axes import chart_split

    for entry in benetech_entries:
        assert entry["source"] == "benetech" and entry["split"] == "test" and entry["tier"] == "C"
        assert entry["annotation"].endswith(f"annotations/{entry['name']}.json")
        assert entry["context"] == {"missed_ticks": []}
        assert chart_split(entry["name"]) == "test"
    assert build_eval_queue(det_eval, {"fid-excl"}, benetech) == result  # seed 0, deterministic


def test_s_b_exclude_stems():
    entries = [
        {"source": "benetech", "name": "c0002"},
        {"source": "funds", "name": "a.jpg"},
        {"source": "benetech", "name": "c0001"},
    ]
    assert s_b_exclude_stems(entries) == {"stems": ["c0001", "c0002"]}


# ---------------------------------------------------------------- the CLI script


def test_build_label_queues_script(tmp_path, monkeypatch):
    # Benetech dev split: 6 fixable + 6 failing + 6 clean; plus 30 test-split charts for the eval queue
    dev_stems = _stems("dev", 18)
    test_stems = _stems("test", 30, prefix="t")
    type_of = {stem: BENETECH_TYPES[index % 3] for index, stem in enumerate(dev_stems + test_stems)}
    benetech = _make_benetech_dir(tmp_path, list(type_of.items()))
    fixable = dev_stems[:6]
    records = [_baseline_record(stem, False) for stem in dev_stems[:12]] + [
        _baseline_record(stem, True, wrong=(), extra=()) for stem in dev_stems[12:]
    ]
    fixable_path = tmp_path / "fixable_dev.json"
    fixable_path.write_text(json.dumps({"fixable": [{"stem": stem} for stem in fixable], "reverse": []}))
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    (baseline_dir / "results_dev_detected.json").write_text(
        json.dumps({"split": "dev", "mode": "detected", "summary": {}, "charts": records})
    )

    # fund samples: dev2 (used in full), label_pool (filings excluded), hygiene samples, det_eval
    dev2_charts = (
        [{"name": f"a{i}.jpg", "filing_id": "fa", "label": "line_chart", "confs": [0.99]} for i in range(6)]
        + [{"name": f"b{i}.jpg", "filing_id": "fb", "label": "pie_chart", "confs": [0.5]} for i in range(6)]
        + [{"name": f"c{i}.jpg", "filing_id": "fc", "label": "bar_chart", "confs": [0.99]} for i in range(6)]
    )
    pool_charts = [
        {"name": "d0.jpg", "filing_id": "fd", "label": "line_chart", "confs": [0.99]},
        {
            "name": "d1.jpg",
            "filing_id": "fx",
            "label": "line_chart",
            "confs": [0.99],
        },  # filing in dev -> excluded
        {"name": "d2.jpg", "filing_id": "fe", "label": "pie_chart", "confs": [0.5]},
        {"name": "d3.jpg", "filing_id": "ff", "label": "bar_chart", "confs": [0.99]},
    ]
    det_eval_charts = [
        {"name": f"e{i}.jpg", "filing_id": f"fe{i}", "label": ["line_chart", "pie_chart", "bar_chart"][i % 3]}
        for i in range(10)
    ]
    dev2 = _make_funds_sample(tmp_path, "dev2", dev2_charts)
    label_pool = _make_funds_sample(tmp_path, "label_pool", pool_charts)
    det_eval = _make_funds_sample(tmp_path, "det_eval", det_eval_charts)
    hygiene = []
    for name, filing in (("dev", "fx"), ("test", "ft"), ("tagged", "fg")):
        sample = tmp_path / name
        sample.mkdir()
        (sample / "meta.jsonl").write_text(json.dumps({"name": "z.jpg", "filing_id": filing}) + "\n")
        hygiene.append(sample)

    monkeypatch.setattr(
        pools, "_pipeline_self_check", _fake_self_check({f"a{i}.jpg" for i in range(6)} | {"d0.jpg"})
    )
    out_dir = tmp_path / "text_labels"
    exit_code = build_queues_main(
        [
            "--fixable",
            str(fixable_path),
            "--baseline-dir",
            str(baseline_dir),
            "--out-dir",
            str(out_dir),
            "--benetech-data",
            str(benetech),
            "--dev2",
            str(dev2),
            "--label-pool",
            str(label_pool),
            "--det-eval",
            str(det_eval),
            "--exclude-samples",
            *[str(sample) for sample in hygiene + [dev2]],
        ]
    )
    assert exit_code == 0

    queue_train = json.loads((out_dir / "queue_train.json").read_text())
    queue_eval = json.loads((out_dir / "queue_eval.json").read_text())
    stems = json.loads((out_dir / "pool_benetech_stems.json").read_text())

    assert queue_train["version"] == 1 and queue_eval["version"] == 1
    # funds: dev2 6A+6B+6C and label_pool d0(A), d2(B), d3(C); d1 is excluded by its filing
    funds = [entry for entry in queue_train["charts"] if entry["source"] == "funds"]
    benetech_out = [entry for entry in queue_train["charts"] if entry["source"] == "benetech"]
    assert len(funds) == 18 + 3 and len(benetech_out) == 12 + 6
    assert {"d0.jpg", "d2.jpg", "d3.jpg"} <= {entry["name"] for entry in funds}
    assert "d1.jpg" not in {entry["name"] for entry in funds}
    # the interleave pattern F B F B F, and the 60/40 mix over whole blocks
    assert [entry["source"] for entry in queue_train["charts"][:5]] == [
        "funds",
        "benetech",
        "funds",
        "benetech",
        "funds",
    ]
    ok, _ = _prefix_mix_ok(queue_train["charts"][:35])  # 7 full F B F B F blocks
    assert ok
    # the S-B exclude file lists exactly the pooled benetech stems
    assert stems == {"stems": sorted(entry["name"] for entry in benetech_out)}
    # eval queue: all 10 det_eval charts (none excluded) + 24 test-split benetech charts
    assert len(queue_eval["charts"]) == 10 + 24
    eval_funds = [entry for entry in queue_eval["charts"] if entry["source"] == "funds"]
    eval_benetech = [entry for entry in queue_eval["charts"] if entry["source"] == "benetech"]
    assert len(eval_funds) == 10 and len(eval_benetech) == 24
    assert all(entry["tier"] == "C" for entry in queue_eval["charts"])
    assert Counter(type_of[entry["name"]] for entry in eval_benetech) == {
        "vertical_bar": 10,
        "line": 10,
        "horizontal_bar": 4,
    }
    assert all(entry["split"] == "test" for entry in eval_benetech)
