"""Chart coverage scan of a mutual-funds sample: where the reader stands, per class.

For one or more mf sample dirs (``train_data/mf_filings/<sample>`` with ``images/``,
``classes.jsonl`` from ``tools/classify_mf.py`` and OCR token caches under ``ocr/``),
this module reports, per classifier label:

* the class distribution, over all images and over images with a short side of at
  least 150 pixels (the ``MIN_SIDE`` cut of the sample's ``tools/ocr_all.py``,
  under which a chart is too small to be worth reading);
* for the classes the reader claims to support (``line_chart``, ``pie_chart``,
  ``bar_chart``) how many images have an OCR token cache, and -- of those -- what
  the reader's *own self-check* says about them.

What "breaks" means
    A chart "breaks" the parser when the reader's self-check fails, NOT when the
    reader's answer mismatches a ground truth.  There is no truth file here; the
    reader is believed only as far as it can check itself:

    * a line chart is ``ok`` when ``series_verified`` accepts it (every traced
      series named, its end agreeing with the value printed beside it); it is
      ``readable_but_unverified`` when series were traced but the checks were not
      all met; ``not_read`` when not a single series with points came out;
    * a pie chart is ``ok`` when ``PieChart.verified`` accepts it (printed shares
      sum to 100 and match the drawn slices); ``readable_but_unverified`` when
      entries were read but the drawing check failed; ``not_read`` when nothing
      was read from it;
    * a bar chart is ``ok`` when ``LabelledBars.verified`` accepts it (nearly all
      bars as long as their printed value says); ``readable_but_unverified`` when
      labelled bars came out but disagreed with their lengths; ``not_read`` when
      no labelled bars came out.

    A chart-classed image the table gate recognizes (threshold 0.45; zero chart
    misflags on the hand-checked scoring set) counts as ``table_page`` instead: a
    performance table misfiled into the chart class, routed away from chart reading
    by the production pipeline too -- not a broken chart.

    A supported-class image with no ``ocr/<name>.json`` cache is counted ``no_ocr``
    and NOT run: this scan only reads caches and never OCRs or writes anything
    inside ``train_data/``.  An image that cannot be decoded at all is ``error``.

So the numbers say what the reader can be trusted on today and where it stops; a
chart classed ``not_read`` or ``readable_but_unverified`` is where the reader
breaks, in the self-check sense above.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from sci_fi_parser.benchmark.funds import load_image
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.table_gate import detect_table_page
from sci_fi_parser.object_detection.detection_pipeline import series_verified
from sci_fi_parser.object_detection.models import OcrOutput

SUPPORTED_CLASSES = ("line_chart", "pie_chart", "bar_chart")
MIN_SIDE = 150  # the ocr_all.py cut: a chart smaller than this is not worth reading
# A chart-classed image the table gate routed away from chart reading: a table
# misfiled into a chart class, not a broken chart.
_SEGMENTS = ("ok", "readable_but_unverified", "not_read", "table_page", "no_ocr", "error")


def read_classes(sample: Path) -> list[dict[str, Any]]:
    """The classifier's rows for a sample, as written by ``tools/classify_mf.py``."""

    return [json.loads(line) for line in (sample / "classes.jsonl").read_text(encoding="utf-8").splitlines()]


def image_min_side(path: Path) -> int | None:
    """Short image side in pixels from the header only; ``None`` when undecodable."""

    try:
        with Image.open(path) as image:
            return min(image.size)
    except Exception:  # noqa: BLE001 - a broken image is data, not a crash
        return None


def class_distribution(rows: Sequence[dict[str, Any]], images: Path) -> dict[str, dict[str, int]]:
    """Per label: how many images, and how many with a short side of at least ``MIN_SIDE``."""

    distribution: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = distribution.setdefault(
            row["label"], {"total": 0, "min_side_ge_150": 0, "small_or_unreadable": 0}
        )
        counts["total"] += 1
        side = image_min_side(images / row["name"])
        if side is not None and side >= MIN_SIDE:
            counts["min_side_ge_150"] += 1
        else:
            counts["small_or_unreadable"] += 1
    return dict(sorted(distribution.items(), key=lambda item: -item[1]["total"]))


def read_hints(sample: Path) -> dict[str, list[str]]:
    """The text each image's record has around it, when the sample kept it (pie hints)."""

    meta = sample / "meta.jsonl"
    if not meta.exists():
        return {}
    around: dict[str, list[str]] = {}
    for line in meta.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        around[record["name"]] = [
            text for text in (record.get("before"), record.get("after")) if text
        ]
    return around


def _line_outcome(stage: Any) -> tuple[str, dict[str, Any]]:
    series = stage.series or (
        [stage.line_series] if stage.line_series and stage.line_series.points else []
    )
    if series_verified(stage):
        return "ok", {"series": len(series)}
    if series:
        return "readable_but_unverified", {"series": len(series)}
    return "not_read", {"series": 0}


def _pie_outcome(pie: Any) -> tuple[str, dict[str, Any]]:
    if pie is None:
        return "not_read", {"slices": 0}
    detail = {
        "slices": len(pie.slices),
        "total": round(float(pie.total), 1),
        "from_hints": pie.from_hints,
    }
    if pie.verified:
        return "ok", detail
    if pie.slices:
        return "readable_but_unverified", detail
    return "not_read", detail


def _bars_outcome(bars: Any) -> tuple[str, dict[str, Any]]:
    if bars is None:
        return "not_read", {"bars": 0}
    detail = {
        "bars": len(bars.bars),
        "agreement": round(float(bars.agreement), 3),
        "vertical": bars.vertical,
    }
    if bars.verified:
        return "ok", detail
    if bars.bars:
        return "readable_but_unverified", detail
    return "not_read", detail


def read_chart(sample: Path, name: str, label: str, hints: Sequence[str] = ()) -> dict[str, Any]:
    """One supported-class chart through the reader, from its OCR cache alone.

    The outcome segment is as the module docstring describes; the scan never falls
    back to running OCR, and never writes anything under ``sample``.
    """

    cached = sample / "ocr" / f"{name}.json"
    if not cached.exists():
        return {"name": name, "label": label, "outcome": "no_ocr", "detail": {}}
    try:
        image = load_image(sample / "images" / name)
        ocr = OcrOutput.model_validate_json(cached.read_text(encoding="utf-8"))
        gate = detect_table_page(image, tokens=ocr.tokens)
        if gate.is_table:
            return {
                "name": name,
                "label": label,
                "outcome": "table_page",
                "detail": {"confidence": round(gate.confidence, 3), "reasons": gate.reasons},
            }
        if label == "pie_chart":
            outcome, detail = _pie_outcome(analyze_ocr_cv(image, ocr, "pie_chart", hints=hints).pie)
        elif label == "bar_chart":
            outcome, detail = _bars_outcome(analyze_ocr_cv(image, ocr, "bar_chart").labelled_bars)
        else:
            outcome, detail = _line_outcome(analyze_ocr_cv(image, ocr, "line_chart"))
    except Exception as error:  # noqa: BLE001 - a chart the reader crashes on is a finding
        return {"name": name, "label": label, "outcome": "error", "detail": {"error": type(error).__name__}}
    return {"name": name, "label": label, "outcome": outcome, "detail": detail}


def _read_item(item: tuple[Path, str, str, tuple[str, ...]]) -> dict[str, Any]:
    sample, name, label, hints = item
    return read_chart(sample, name, label, hints)


def scan_sample(sample: Path, jobs: int = 1) -> dict[str, Any]:
    """The full coverage report for one sample dir (read-only)."""

    rows = read_classes(sample)
    items: list[tuple[Path, str, str, tuple[str, ...]]] = []
    hints = {}
    supported_rows = [row for row in rows if row["label"] in SUPPORTED_CLASSES]
    if any(row["label"] == "pie_chart" for row in supported_rows):
        hints = read_hints(sample)
    for row in supported_rows:
        items.append((sample, row["name"], row["label"], tuple(hints.get(row["name"], []))))
    if jobs > 1 and len(items) > 1:
        with ProcessPoolExecutor(jobs) as pool:
            charts = list(pool.map(_read_item, items))
    else:
        charts = [read_chart(*item) for item in items]

    supported: dict[str, dict[str, Any]] = {}
    for label in SUPPORTED_CLASSES:
        label_charts = [chart for chart in charts if chart["label"] == label]
        counts = {key: 0 for key in _SEGMENTS}
        for chart in label_charts:
            counts[chart["outcome"]] += 1
        counts["charts"] = len(label_charts)
        counts["has_ocr"] = len(label_charts) - counts["no_ocr"]
        supported[label] = {"segments": counts, "charts": label_charts}
    return {
        "sample": str(sample),
        "images": len(rows),
        "class_distribution": class_distribution(rows, sample / "images"),
        "supported": supported,
    }


def run_scan(samples: Sequence[Path], jobs: int = 1) -> dict[str, Any]:
    """Coverage reports for several sample dirs, keyed by directory name."""

    return {"samples": {sample.name: scan_sample(sample, jobs) for sample in samples}}


def format_report(report: dict[str, Any]) -> str:
    """The whole report as a printable text/markdown block, one section per sample."""

    lines: list[str] = ["# MF chart coverage scan", ""]
    lines.append(
        "Outcomes are the reader's own self-checks (verified / read but unchecked ok /"
        " nothing read); `no_ocr` images have no OCR cache and were not run."
    )
    for sample in report["samples"].values():
        name = sample["sample"]
        if isinstance(name, str):
            name = Path(name).name
        lines += ["", f"## {name} ({sample['images']} images)", "", "### class distribution", ""]
        lines.append("| label | total | min side >= 150 | small/unreadable |")
        lines.append("|---|---:|---:|---:|")
        for label, counts in sample["class_distribution"].items():
            lines.append(
                f"| {label} | {counts['total']} | {counts['min_side_ge_150']}"
                f" | {counts['small_or_unreadable']} |"
            )
        lines += ["", "### supported classes (OCR-cached charts through the reader)", ""]
        lines.append("| class | charts | has ocr | ok | readable, unverified | not read | no ocr | error |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label in SUPPORTED_CLASSES:
            counts = sample["supported"][label]["segments"]
            lines.append(
                f"| {label} | {counts['charts']} | {counts['has_ocr']} | {counts['ok']}"
                f" | {counts['readable_but_unverified']} | {counts['not_read']}"
                f" | {counts['no_ocr']} | {counts['error']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("samples", nargs="+", type=Path, help="mf sample dirs (with images/, classes.jsonl)")
    parser.add_argument("--out", type=Path, default=Path("reports/coverage"), help="report dir")
    parser.add_argument("--jobs", type=int, default=4)
    arguments = parser.parse_args()
    report = run_scan(arguments.samples, arguments.jobs)
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "mf_coverage.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = format_report(report)
    (arguments.out / "mf_coverage.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
