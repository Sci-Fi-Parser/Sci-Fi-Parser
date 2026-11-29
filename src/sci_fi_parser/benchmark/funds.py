"""Chart reading on the graphs of SEC mutual-fund filings, without a VLM.

The data is a folder of chart images taken from shareholder reports (N-CSR and the
like): growth-of-$10,000 line charts with two to six series, and allocation pies.
Layout::

    images/<name>            the chart, as filed (JPG, GIF or PNG)
    ocr/<name>.json          its OCR tokens, written on first use so later runs need no Paddle
    meta.jsonl               one record per image: name, label (line_chart, pie_chart, ...),
                             and optionally the text before and after it in its document
    truth_lines.json         per line chart: number of drawn series, printed end values

Nobody has typed in the data behind these charts, so the truth is what a person can read
off them with certainty: how many lines are drawn, and the end value the chart prints for
each. Scores are per chart.

Line charts
    count_ok        every drawn series found, and no extra one
    ends_ok         every printed end value matched by a series' end, within 2 % of the
                    labelled axis span (charts that print end values)
    full_ok         both of the above
    end_agreement   over the series the pipeline paired with a printed end value: how
                    often the value *measured* at the line's end is within 1 % of the axis
                    span of the printed one. This is the check on tracing and scale; note
                    that the scale's one free shift is fitted on the same pairs.
    shade_kept      over the grey series of charts with several: how many keep one shade
                    of grey from their first half to their second. A drawn line has one
                    shade, so a series that changes shade has switched lines on the way; this
                    is the only check on what lies between a line's two ends
    named           series given a legend name (not checked against a truth)
    verified        charts the pipeline lets off the LLM (``series_verified``), and how
                    many of those are ``full_ok``

    Charts marked ``hard`` in the truth (lines that coincide, filled areas) are also
    reported apart.

Pie charts have no truth file. The text before and after the image, when the record has
it, is passed to the reader as hints. Reported is what the reader can check on its own:
whether the printed shares add up to 100, whether the drawing shows a slice for each, and
how many pies pass both (``verified``).

Bar charts have no truth file either. Most have a value axis and are left to the VLM;
reported is how many are bars that each print their percentage, lying in rows or
standing in columns (``rows_read``), and how many of those have bars as long as their
values say (``verified``).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from sci_fi_parser.benchmark import rec_reread
from sci_fi_parser.benchmark.rec_reread import pipeline_cropper
from sci_fi_parser.object_detection import ocr as ocr_module
from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.detection_pipeline import series_verified
from sci_fi_parser.object_detection.models import OcrOutput

END_TOLERANCE = 0.02
AGREEMENT_TOLERANCE = 0.01
PIE_TOTAL_TOLERANCE = 1.5
GREY_SPREAD = 40  # a series colour whose channels differ by no more than this is a grey
SHADE_KEPT = 25.0  # grey levels a series' shade may move between its halves
SHADE_MIN_COLUMNS = 40

_engine: ocr_module.Ocr | None = None
_det_model_dir: Path | None = None
_det_unclip_ratio: float | None = None
_rec_model_dir: Path | None = None
_rec_reread = False
_rec_model: Any = None
_cropper: Any = None


def _init_worker(
    det_model_dir: Path | None,
    det_unclip_ratio: float | None = None,
    rec_model_dir: Path | None = None,
    rec_reread: bool = False,
) -> None:
    global _engine, _det_model_dir, _det_unclip_ratio, _rec_model_dir, _rec_reread
    _det_model_dir = det_model_dir
    _det_unclip_ratio = det_unclip_ratio
    _rec_model_dir = rec_model_dir
    _rec_reread = rec_reread
    _engine = ocr_module.Ocr(
        det_model_dir=det_model_dir,
        det_unclip_ratio=det_unclip_ratio,
        rec_model_dir=rec_model_dir,
    )


def load_image(path: Path) -> np.ndarray:
    """BGR pixels; GIF goes through PIL because OpenCV does not read it."""

    if path.suffix.lower() == ".gif":
        with Image.open(path) as image:
            return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return image


def _cache_name(
    det_model_dir: Path | None, det_unclip_ratio: float | None, rec_model_dir: Path | None
) -> str:
    """Cache directory name for one OCR configuration (``ocr`` for the stock engine)."""

    if det_model_dir is None and det_unclip_ratio is None and rec_model_dir is None:
        return "ocr"
    parts = [det_model_dir.name if det_model_dir is not None else "stock"]
    if det_unclip_ratio is not None:
        parts.append(f"u{det_unclip_ratio:g}")
    if rec_model_dir is not None:
        parts.append(rec_model_dir.name)
    return f"ocr_{'_'.join(parts)}"


def _ocr_cache_dir(data: Path) -> Path:
    """``ocr/`` for the stock engine, else ``ocr_<configuration>/`` (never shared).

    The key carries every setting that changes the OCR output — the detector directory,
    its unclip ratio and the recogniser directory — so two configurations never read
    each other's cache.
    """

    return data / _cache_name(_det_model_dir, _det_unclip_ratio, _rec_model_dir)


def _recogniser() -> Any:
    """The production recogniser, built on first use (the padded re-read's model)."""

    global _engine, _rec_model
    if _rec_model is None:
        if _engine is None:
            _engine = ocr_module.Ocr(
                det_model_dir=_det_model_dir,
                det_unclip_ratio=_det_unclip_ratio,
                rec_model_dir=_rec_model_dir,
            )
        _rec_model = _engine.ocr.paddlex_pipeline.text_rec_model
    return _rec_model


def _ocr(data: Path, name: str, image: np.ndarray) -> OcrOutput:
    global _engine, _cropper
    cached = _ocr_cache_dir(data) / f"{name}.json"
    if cached.exists():
        output = OcrOutput.model_validate_json(cached.read_text(encoding="utf-8"))
    else:
        if _engine is None:
            _engine = ocr_module.Ocr(
                det_model_dir=_det_model_dir,
                det_unclip_ratio=_det_unclip_ratio,
                rec_model_dir=_rec_model_dir,
            )
        _engine.read_image(image)
        output = _engine.run_ocr()
        cached.parent.mkdir(exist_ok=True)
        cached.write_text(output.model_dump_json(), encoding="utf-8")
    if _rec_reread:
        if _cropper is None:
            _cropper = pipeline_cropper()
        output, _ = rec_reread.reread_tokens(
            output, image, rec_model=_recogniser(), cropper=_cropper
        )
    return output


def matched_ends(truth: list[float], predicted: list[float], tolerance: float) -> int:
    """How many true end values have a predicted one of their own within ``tolerance``."""

    free = sorted(predicted)
    count = 0
    for value in sorted(truth):
        near = min(free, key=lambda item: abs(item - value), default=None)
        if near is not None and abs(near - value) <= tolerance:
            free.remove(near)
            count += 1
    return count


def shade_changes(image: np.ndarray, series: list) -> list[float]:
    """Per grey series, how far its shade moves between its first and second half, in grey levels.

    A drawn line has one shade, so a traced series that changes shade has switched lines.
    The shade is read under the series' polyline; coloured series are left out.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    changes = []
    for one in series:
        if (
            one.colour is None
            or max(one.colour) - min(one.colour) > GREY_SPREAD
            or len(one.polyline_pixels) < 2
        ):
            continue
        xs, ys = (np.array(values) for values in zip(*one.polyline_pixels, strict=True))
        columns = np.arange(int(np.ceil(xs[0])), int(xs[-1]) + 1)
        if len(columns) < SHADE_MIN_COLUMNS:
            continue
        rows = np.clip(np.rint(np.interp(columns, xs, ys)).astype(int), 0, gray.shape[0] - 1)
        shade = gray[rows, np.clip(columns, 0, gray.shape[1] - 1)]
        half = len(shade) // 2
        changes.append(abs(float(np.median(shade[:half])) - float(np.median(shade[half:]))))
    return changes


def _run_line(item: tuple[Path, str, dict]) -> dict[str, Any]:
    data, name, truth = item
    image = load_image(data / "images" / name)
    stage = analyze_ocr_cv(image, _ocr(data, name, image), "line_chart")
    series = stage.series or ([stage.line_series] if stage.line_series and stage.line_series.points else [])
    ends = [
        one.end_label if one.end_label is not None else one.points[-1].value
        for one in series
        if one.points or one.end_label is not None
    ]
    limits = stage.calibration.visible_labeled_range
    span = limits[1] - limits[0] if limits else 0.0
    printed = truth["ends"] or []
    return {
        "name": name,
        "hard": truth.get("hard"),
        "series_true": truth["n"],
        "series": len(series),
        "ends_true": truth["ends"],
        "ends": sorted(ends, reverse=True),
        "ends_matched": matched_ends(printed, ends, END_TOLERANCE * span) if span else 0,
        "agreement": [
            abs(one.end_label - one.diagnostics["end_measured"]) / span
            for one in series
            if span and one.end_label is not None and "end_measured" in one.diagnostics
        ],
        "names": [one.name for one in series],
        "shade_changes": shade_changes(image, series) if len(series) > 1 else [],
        "verified": series_verified(stage),
        "milliseconds": stage.stage_runtime_ms.get("total_without_ocr", 0.0),
    }


def _run_pie(item: tuple[Path, str, list[str]]) -> dict[str, Any]:
    data, name, hints = item
    image = load_image(data / "images" / name)
    pie = analyze_ocr_cv(image, _ocr(data, name, image), "pie_chart", hints=hints).pie
    assert pie is not None
    return {"name": name, **pie.model_dump(mode="json")}


def _run_bars(item: tuple[Path, str]) -> dict[str, Any]:
    data, name = item
    image = load_image(data / "images" / name)
    bars = analyze_ocr_cv(image, _ocr(data, name, image), "bar_chart").labelled_bars
    return {"name": name, "read": bars is not None, "verified": bool(bars and bars.verified)}


def _share(rows: list, test: Callable[[Any], bool]) -> float | None:
    return float(np.mean([bool(test(row)) for row in rows])) if rows else None


def summarize_lines(rows: list[dict]) -> dict[str, float | int | None]:
    def count_ok(row: dict) -> bool:
        return row["series"] == row["series_true"]

    def ends_ok(row: dict) -> bool:
        return row["ends_matched"] == len(row["ends_true"] or [])

    with_ends = [row for row in rows if row["ends_true"]]
    agreement = [value for row in rows for value in row["agreement"]]
    names = [name for row in rows for name in row["names"]]
    shades = [value for row in rows for value in row["shade_changes"]]
    verified = [row for row in rows if row["verified"]]
    return {
        "charts": len(rows),
        "count_ok": _share(rows, count_ok),
        "charts_with_end_values": len(with_ends),
        "ends_ok": _share(with_ends, ends_ok),
        "full_ok": _share(with_ends, lambda row: count_ok(row) and ends_ok(row)),
        "end_values_matched": (
            sum(row["ends_matched"] for row in with_ends) / sum(len(row["ends_true"]) for row in with_ends)
            if with_ends
            else None
        ),
        "series_with_printed_end": len(agreement),
        "end_agreement": _share(agreement, lambda value: value <= AGREEMENT_TOLERANCE),
        "end_agreement_median": float(np.median(agreement)) if agreement else None,
        "grey_series": len(shades),
        "shade_kept": _share(shades, lambda value: value <= SHADE_KEPT),
        "named": _share(names, bool),
        "verified": _share(rows, lambda row: row["verified"]),
        "verified_full_ok": _share(verified, lambda row: count_ok(row) and ends_ok(row)),
        "median_ms": float(np.median([row["milliseconds"] for row in rows])) if rows else None,
    }


def summarize_pies(rows: list[dict]) -> dict[str, float | int | None]:
    return {
        "charts": len(rows),
        "with_entries": _share(rows, lambda row: len(row["slices"]) >= 2),
        "total_is_100": _share(rows, lambda row: abs(row["total"] - 100.0) <= PIE_TOTAL_TOLERANCE),
        "pie_measured": _share(rows, lambda row: row["drawn_slices"] is not None),
        "verified": _share(rows, lambda row: row["verified"]),
    }


def format_summary(title: str, summary: dict) -> str:
    lines = [title]
    for key, value in summary.items():
        shown = "-" if value is None else f"{value:.1%}" if isinstance(value, float) and value <= 1 else value
        lines.append(f"  {key:26} {shown if not isinstance(shown, float) else round(shown, 1)}")
    return "\n".join(lines)


def run_benchmark(
    data: Path,
    out: Path,
    jobs: int,
    det_model_dir: Path | None = None,
    det_unclip_ratio: float | None = None,
    rec_model_dir: Path | None = None,
    rec_reread: bool = False,
) -> dict[str, Any]:
    records = [json.loads(line) for line in (data / "meta.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = {record["name"]: record["label"] for record in records}
    # the text the filing has just before and after the image, where the sample kept it
    around = {
        record["name"]: [text for text in (record.get("before"), record.get("after")) if text]
        for record in records
    }
    truth_path = data / "truth_lines.json"
    truths = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else {}
    lines = [
        (data, name, truth)
        for name, truth in truths.items()
        if not name.startswith("_") and "skip" not in truth
    ]
    pies = [(data, name, around[name]) for name, label in labels.items() if label == "pie_chart"]
    bars = [(data, name) for name, label in labels.items() if label == "bar_chart"]
    with ProcessPoolExecutor(
        jobs,
        initializer=_init_worker,
        initargs=(det_model_dir, det_unclip_ratio, rec_model_dir, rec_reread),
    ) as pool:
        line_rows = list(pool.map(_run_line, lines))
        pie_rows = list(pool.map(_run_pie, pies))
        bar_rows = list(pool.map(_run_bars, bars))
    results = {
        "det_model_dir": str(det_model_dir) if det_model_dir is not None else None,
        "det_unclip_ratio": det_unclip_ratio,
        "rec_model_dir": str(rec_model_dir) if rec_model_dir is not None else None,
        "rec_reread": rec_reread,
        "lines": summarize_lines(line_rows),
        "lines_not_hard": summarize_lines([row for row in line_rows if not row["hard"]]),
        "pies": summarize_pies(pie_rows),
        "bars": {
            "charts": len(bar_rows),
            "rows_read": sum(row["read"] for row in bar_rows),
            "verified": sum(row["verified"] for row in bar_rows),
        },
        "line_charts": line_rows,
        "pie_charts": pie_rows,
        "bar_charts": bar_rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    cache_name = _cache_name(det_model_dir, det_unclip_ratio, rec_model_dir)
    suffix = "" if cache_name == "ocr" else "_" + cache_name.removeprefix("ocr_")
    (out / f"results_{data.name}{suffix}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("train_data/mf_filings/dev"))
    parser.add_argument("--out", type=Path, default=Path("reports/funds"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--det-model-dir",
        type=Path,
        default=None,
        help="exported text detection model to use instead of the stock one",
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
        help="exported text recognition model to use instead of the stock one",
    )
    parser.add_argument(
        "--rec-reread",
        action="store_true",
        help="re-read every token from a neighbour-limited padded crop and keep the more "
        "confident read (see benchmark/rec_reread.py)",
    )
    arguments = parser.parse_args()
    results = run_benchmark(
        arguments.data,
        arguments.out,
        arguments.jobs,
        det_model_dir=arguments.det_model_dir,
        det_unclip_ratio=arguments.det_unclip_ratio,
        rec_model_dir=arguments.rec_model_dir,
        rec_reread=arguments.rec_reread,
    )
    print(format_summary("line charts", results["lines"]))
    print(format_summary("line charts, not marked hard", results["lines_not_hard"]))
    print(format_summary("pie charts", results["pies"]))
    print(format_summary("bar charts", results["bars"]))


if __name__ == "__main__":
    main()
