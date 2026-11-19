"""Data pools and queue building for the hand-labelling round (spec 4.2 and section 6, E3).

Two pools feed ``train_data/text_labels/queue_train.json``:

* **Benetech** (``benetech_pool``): 120 charts of one split (the dev split for the train
  queue), ``source == "extracted"``, types vertical_bar / line / horizontal_bar, via
  ``benchmark.axes.load_charts``.  Tier A: stems in the Step 0 ``fixable_dev.json`` list.
  Tier B: the remaining charts with ``both_tolerant`` false in the Step 0 baseline
  records.  Tier C: charts with ``both_tolerant`` true, random with seed 0.  90 entries
  are taken from A then B, keeping every chart type at least 20 % of the 90 where the
  tiers allow it (the floor, not a cap: all failing horizontal bars are welcome); then 30
  from C.
* **Funds** (``funds_pool``): 180 charts from the given mf_filings samples (dev2 plus
  label_pool), classified by ``classes.jsonl`` (line_chart / pie_chart / bar_chart kept),
  excluding every ``filing_id`` in ``excluded_filing_ids``.  OCR tokens come from the
  production cache ``<sample>/ocr/<name>.json``; a chart without a cache file is not
  usable yet and is skipped.  Tier A: the pipeline self-check fails (line chart with
  ``series_verified`` false or a printed end value left unpaired; pie not verified; bars
  read but not verified).  Tier B: any OCR token with confidence < 0.8.  Tier C: random,
  seed 0.  140 entries are taken from A then B, then 40 from C.

``build_queue`` interleaves the two sources in the repeating pattern F B F B F (60 %
funds / 40 % Benetech), keeping each source's tier order, so every prefix of the queue
keeps the 60/40 mix (exactly, for the planned 180/120 split) and the worst failures come
first.  ``build_eval_queue`` builds ``queue_eval.json`` (section 6 E3): 36 random fund
charts of ``det_eval`` plus 24 random Benetech test-split charts (10 vertical_bar,
10 line, 4 horizontal_bar), no prioritising.  ``s_b_exclude_stems`` writes the exclude
file for ``bench-axes --exclude`` (selection set S-B).

Queue entry schemas (shared file contract):

* funds:  ``{"chart_id": "funds/<name>", "source": "funds", "name": "<name>",
  "image": "<sample>/images/<name>", "data_dir": "<sample>", "tier": "A|B|C",
  "context": {"self_check": "..."}}``
* benetech: ``{"chart_id": "benetech/<stem>", "source": "benetech", "name": "<stem>",
  "image": "<data>/images/<stem>.jpg", "annotation": "<data>/annotations/<stem>.json",
  "tier": "A|B|C", "split": "dev|test", "context": {"missed_ticks": ["..."]}}``

Interpretation choices where the spec leaves room:

* ``missed_ticks`` is read from the baseline record's ``failures.wrong_labels`` (the
  annotated text of each misread tick) and ``failures.extra_labels`` (the extra
  predictions), as the task contract states; sorted and de-duplicated.
* "A printed end value left unpaired" for fund line charts is derived from the pipeline
  result alone, because ``truth_lines.json`` does not exist for the labelling samples:
  ``chart_series`` stores, per series, ``diagnostics["end_labels_unpaired"]`` = the number
  of numeric tokens printed right of the plot that no series claimed as its ``end_label``.
* "Bars read but not verified" is taken literally: a bar chart whose ``labelled_bars``
  were read (not ``None``) but not ``verified`` is tier A; a bar chart whose bars were not
  read at all is not A by itself.
* The 140-from-A-then-B fund selection keeps chart types in the pool's proportion
  naturally (the tiers are subsets of the pool); no extra capping is applied, because
  capping would drop the worst failures the queue must lead with.
* Eval entries carry tier "C" and an empty context: E3 does not prioritise.
* When one source of ``build_queue`` runs out, its entries cannot keep the 60/40 mix, so
  the rest of the other source is appended at the end.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sci_fi_parser.object_detection.models import OcrOutput

QUEUE_VERSION = 1
SEED = 0  # every random draw in this module uses seed 0, as the spec states

POOL_BENETECH_FROM_FAILING = 90  # taken from tier A, then tier B
POOL_BENETECH_FROM_CLEAN = 30  # taken from tier C
POOL_FUNDS_FROM_FAILING = 140  # taken from tier A, then tier B
POOL_FUNDS_FROM_CLEAN = 40  # taken from tier C
# Every chart type keeps at least this share of the 90 failing Benetech charts where the
# tiers allow it ("at least 20 % of the 90"): one fifth, in integer arithmetic.
TYPE_FLOOR_NUMERATOR, TYPE_FLOOR_DENOMINATOR = 1, 5

LOW_CONFIDENCE = 0.8  # tier B threshold on OCR token confidence
FUNDS_KEEP_LABELS = ("line_chart", "pie_chart", "bar_chart")

EVAL_FUNDS_COUNT = 36
EVAL_BENETECH_BY_TYPE = {"vertical_bar": 10, "line": 10, "horizontal_bar": 4}

# Repeating interleave pattern of build_queue: 3 funds + 2 Benetech per block (60/40).
_QUEUE_PATTERN = ("funds", "benetech", "funds", "benetech", "funds")

SelfCheck = Callable[[Path, "OcrOutput", str, Sequence[str]], list[str]]


def _axes() -> Any:
    """Import ``benchmark.axes`` lazily: it pulls in PaddleOCR, which tests avoid paying for twice."""

    from sci_fi_parser.benchmark import axes

    return axes


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _missed_ticks(record: dict[str, Any] | None) -> list[str]:
    """Annotated tick texts the baseline missed, from a baseline chart record's failures."""

    if record is None:
        return []
    failures = record.get("failures") or {}
    missed = {str(pair[0]) for pair in failures.get("wrong_labels") or []}
    missed.update(str(extra) for extra in failures.get("extra_labels") or [])
    return sorted(missed)


def _type_floor(total: int) -> int:
    """ceil(total / 5) without floating point: at least 20 % of ``total`` per chart type."""

    return -(-total * TYPE_FLOOR_NUMERATOR // TYPE_FLOOR_DENOMINATOR)


def _take_with_type_floor(
    candidates: Sequence[tuple[dict[str, Any], str]], total: int
) -> list[dict[str, Any]]:
    """Take up to ``total`` entries from ``candidates`` (tier order), each chart type at
    least ``ceil(total/5)`` times where the candidates allow it.

    First pass keeps the earliest entries of each type up to the floor (so a type the
    early tiers lack is filled from the later ones); second pass fills the rest in the
    original tier order.  The floor is not a cap: more of a type are taken when slots
    remain ("all failing horizontal bars are welcome").
    """

    floor = _type_floor(total)
    selected: list[dict[str, Any]] = []
    rest: list[tuple[dict[str, Any], str]] = []
    counts: Counter[str] = Counter()
    for entry, chart_type in candidates:
        if len(selected) < total and counts[chart_type] < floor:
            selected.append(entry)
            counts[chart_type] += 1
        else:
            rest.append((entry, chart_type))
    for entry, _ in rest:
        if len(selected) >= total:
            break
        selected.append(entry)
    return selected


def _benetech_entry(
    data_dir: Path, chart: Any, tier: str, split: str, record: dict[str, Any] | None
) -> dict[str, Any]:
    return {
        "chart_id": f"benetech/{chart.stem}",
        "source": "benetech",
        "name": chart.stem,
        "image": str(chart.image_path),
        "annotation": str(data_dir / "annotations" / f"{chart.stem}.json"),
        "tier": tier,
        "split": split,
        "context": {"missed_ticks": _missed_ticks(record)},
    }


def benetech_pool(
    data_dir: str | Path,
    split: str,
    fixable_stems: Iterable[str],
    baseline_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The Benetech labelling pool: 90 failing charts (tier A then B, type floor) + 30 clean (tier C).

    ``data_dir`` is the Benetech data root (``annotations/`` and ``images/`` inside),
    ``split`` the split to pool ("dev" for the train queue, "test" for the eval queue),
    ``fixable_stems`` the stems of Step 0's ``fixable_dev.json`` ``fixable`` list, and
    ``baseline_records`` the ``charts`` list of a ``results_*_detected.json`` baseline.
    """

    axes = _axes()
    data = Path(data_dir)
    fixable = set(fixable_stems)
    records = {record["stem"]: record for record in baseline_records}
    tier_a: list[tuple[dict[str, Any], str]] = []
    tier_b: list[tuple[dict[str, Any], str]] = []
    tier_c: list[tuple[dict[str, Any], str]] = []
    for chart in axes.load_charts(data, split):  # sorted by stem, extracted + the three types
        record = records.get(chart.stem)
        # A chart missing from the baseline is treated as failing: label it, do not skip it.
        both_tolerant = bool(record.get("both_tolerant")) if record is not None else False
        if chart.stem in fixable:
            tier_a.append((_benetech_entry(data, chart, "A", split, record), chart.chart_type))
        elif not both_tolerant:
            tier_b.append((_benetech_entry(data, chart, "B", split, record), chart.chart_type))
        else:
            tier_c.append((_benetech_entry(data, chart, "C", split, record), chart.chart_type))
    failing = _take_with_type_floor(tier_a + tier_b, POOL_BENETECH_FROM_FAILING)
    clean_pool = [entry for entry, _ in tier_c]
    clean = random.Random(SEED).sample(clean_pool, min(POOL_BENETECH_FROM_CLEAN, len(clean_pool)))
    return failing + clean


def _load_classes(sample: Path) -> dict[str, str]:
    """name -> classified label of a fetched sample, from its ``classes.jsonl``."""

    path = sample / "classes.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{sample} has no classes.jsonl: classify it first with "
            f"train_data/mf_filings/tools/classify_mf.py {sample}"
        )
    return {record["name"]: record["label"] for record in _read_jsonl(path)}


def _sample_charts(sample: Path, excluded_filing_ids: set[str]) -> list[tuple[str, str, dict[str, Any]]]:
    """(name, chart label, meta record) of a sample's line/pie/bar charts, filings excluded."""

    classes = _load_classes(sample)
    meta = {record["name"]: record for record in _read_jsonl(sample / "meta.jsonl")}
    charts = []
    for name in sorted(classes):
        label = classes[name]
        if label not in FUNDS_KEEP_LABELS:
            continue
        record = meta.get(name, {})
        if record.get("filing_id") in excluded_filing_ids:
            continue
        charts.append((name, label, record))
    return charts


def _pipeline_self_check(
    image_path: Path, ocr: OcrOutput, chart_type: str, hints: Sequence[str]
) -> list[str]:
    """Run the production CV analysis on cached OCR and name the self-checks that failed.

    Same style as ``benchmark.funds._run_line`` / ``_run_pie`` / ``_run_bars``: load the
    image, feed the cached ``OcrOutput`` to ``analyze_ocr_cv``, then check the result.
    Since ``truth_lines.json`` does not exist for the labelling samples, "a printed end
    value left unpaired" is taken from the pipeline result alone: each series'
    ``diagnostics["end_labels_unpaired"]`` counts the numeric tokens printed right of the
    plot that no series paired as its ``end_label``.
    """

    from sci_fi_parser.benchmark.funds import load_image
    from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
    from sci_fi_parser.object_detection.detection_pipeline import series_verified

    image = load_image(Path(image_path))
    stage = analyze_ocr_cv(image, ocr, chart_type, hints=hints)  # type: ignore[arg-type]
    failures: list[str] = []
    if chart_type == "line_chart":
        if not series_verified(stage):
            failures.append("series_not_verified")
        series = stage.series or (
            [stage.line_series] if stage.line_series and stage.line_series.points else []
        )
        unpaired = sum(int(one.diagnostics.get("end_labels_unpaired", 0)) for one in series)
        if unpaired:
            failures.append("unpaired_end_value")
    elif chart_type == "pie_chart":
        if stage.pie is None or not stage.pie.verified:
            failures.append("pie_not_verified")
    elif chart_type == "bar_chart":
        bars = stage.labelled_bars
        if bars is not None and not bars.verified:
            failures.append("bars_not_verified")
    return failures


def _funds_entry(sample: Path, name: str, tier: str, self_check: str) -> dict[str, Any]:
    return {
        "chart_id": f"funds/{name}",
        "source": "funds",
        "name": name,
        "image": str(sample / "images" / name),
        "data_dir": str(sample),
        "tier": tier,
        "context": {"self_check": self_check},
    }


def funds_pool(
    sample_dirs: Sequence[str | Path],
    excluded_filing_ids: Iterable[str],
    *,
    self_check: SelfCheck | None = None,
) -> list[dict[str, Any]]:
    """The fund labelling pool: 140 self-check-failing / low-confidence charts + 40 random.

    Every sample in ``sample_dirs`` is scanned (dev2 plus label_pool); charts whose
    ``filing_id`` is in ``excluded_filing_ids`` are dropped.  ``self_check`` is injectable
    for tests and defaults to the production pipeline run on the cached OCR.
    """

    from sci_fi_parser.object_detection.models import OcrOutput

    check = self_check if self_check is not None else _pipeline_self_check
    excluded = set(excluded_filing_ids)
    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []
    tier_c: list[dict[str, Any]] = []
    for sample_dir in sample_dirs:
        sample = Path(sample_dir)
        for name, label, record in _sample_charts(sample, excluded):
            ocr_path = sample / "ocr" / f"{name}.json"
            if not ocr_path.exists():
                continue  # not OCR'd yet, so not a usable chart
            ocr = OcrOutput.model_validate_json(ocr_path.read_text(encoding="utf-8"))
            hints = [text for text in (record.get("before"), record.get("after")) if text]
            failures = check(sample / "images" / name, ocr, label, hints)
            if failures:
                tier_a.append(_funds_entry(sample, name, "A", ";".join(failures)))
            elif any(token.confidence < LOW_CONFIDENCE for token in ocr.tokens):
                tier_b.append(_funds_entry(sample, name, "B", "low_confidence_token"))
            else:
                tier_c.append(_funds_entry(sample, name, "C", "none"))
    failing = (tier_a + tier_b)[:POOL_FUNDS_FROM_FAILING]
    clean = random.Random(SEED).sample(tier_c, min(POOL_FUNDS_FROM_CLEAN, len(tier_c)))
    return failing + clean


def build_queue(
    funds_entries: Sequence[dict[str, Any]], benetech_entries: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Interleave the two pools in the repeating pattern F B F B F (60 % funds / 40 % Benetech).

    Each source is consumed in its given (tier) order, so within a source the tiers stay
    ordered and the worst failures come first.  While both sources remain, every prefix
    of the result keeps the 60/40 mix as closely as any sequence can
    (``floor(3n/5) <= funds <= ceil(3n/5)`` for a prefix of length ``n``); with the
    planned 180 funds / 120 Benetech the mix is exact for every prefix.  When one source
    runs out, the rest of the other is appended.
    """

    funds = list(funds_entries)
    benetech = list(benetech_entries)
    queue: list[dict[str, Any]] = []
    while funds or benetech:
        for source in _QUEUE_PATTERN:
            if not (funds or benetech):
                break
            if source == "funds" and funds:
                queue.append(funds.pop(0))
            elif source == "benetech" and benetech:
                queue.append(benetech.pop(0))
            elif funds:
                queue.append(funds.pop(0))
            else:
                queue.append(benetech.pop(0))
    return queue


def build_eval_queue(
    det_eval_dir: str | Path,
    excluded_filing_ids: Iterable[str],
    benetech_data_dir: str | Path,
) -> list[dict[str, Any]]:
    """The detection eval queue (section 6, E3): 36 random fund charts + 24 Benetech test charts.

    Fund charts are a random (seed 0) sample of the line/pie/bar charts of
    ``det_eval_dir``, filings in ``excluded_filing_ids`` excluded, with no prioritising
    (tier "C").  Benetech charts are a random (seed 0) sample of the test split
    (``chart_split(stem) == "test"``), 10 vertical_bar, 10 line and 4 horizontal_bar.
    """

    axes = _axes()
    excluded = set(excluded_filing_ids)
    det_eval = Path(det_eval_dir)
    fund_candidates = _sample_charts(det_eval, excluded)
    fund_sample = random.Random(SEED).sample(fund_candidates, min(EVAL_FUNDS_COUNT, len(fund_candidates)))
    funds_entries = [_funds_entry(det_eval, name, "C", "none") for name, _, _ in fund_sample]

    data = Path(benetech_data_dir)
    by_type: dict[str, list[Any]] = {}
    for chart in axes.load_charts(data, "test"):
        by_type.setdefault(chart.chart_type, []).append(chart)
    rng = random.Random(SEED)
    benetech_entries: list[dict[str, Any]] = []
    for chart_type, count in EVAL_BENETECH_BY_TYPE.items():
        group = sorted(by_type.get(chart_type, []), key=lambda chart: chart.stem)
        for chart in rng.sample(group, min(count, len(group))):
            benetech_entries.append(_benetech_entry(data, chart, "C", "test", None))
    return funds_entries + benetech_entries


def s_b_exclude_stems(benetech_entries: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """The ``--exclude`` file for ``bench-axes`` (selection set S-B): every pooled Benetech stem."""

    return {"stems": sorted(entry["name"] for entry in benetech_entries if entry.get("source") == "benetech")}
