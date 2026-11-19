from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from sci_fi_parser.benchmark import coverage
from sci_fi_parser.object_detection.models import OcrOutput


def make_image(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((height, width, 3), dtype="uint8"))


def make_sample(tmp_path: Path, rows: list[dict], ocr_for: set[str] | None = None) -> Path:
    """A tiny mf sample dir: images, classes.jsonl, and ocr caches for chosen names."""

    cached = ocr_for or set()
    for row in rows:
        make_image(tmp_path / "images" / row["name"], 30, 30)
        if row["name"] in cached:
            cache = tmp_path / "ocr" / f"{row['name']}.json"
            cache.parent.mkdir(exist_ok=True)
            cache.write_text(OcrOutput(tokens=[]).model_dump_json(), encoding="utf-8")
    (tmp_path / "classes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return tmp_path


def test_image_min_side_reads_the_header_and_tolerates_garbage(tmp_path: Path):
    make_image(tmp_path / "a.png", 120, 400)
    make_image(tmp_path / "b.png", 150, 150)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert coverage.image_min_side(tmp_path / "a.png") == 120
    assert coverage.image_min_side(tmp_path / "b.png") == 150
    assert coverage.image_min_side(tmp_path / "missing.png") is None
    assert coverage.image_min_side(tmp_path / "broken.png") is None


def test_class_distribution_splits_at_min_side(tmp_path: Path):
    make_image(tmp_path / "a.jpg", 150, 150)
    make_image(tmp_path / "b.jpg", 149, 400)
    make_image(tmp_path / "c.jpg", 160, 160)
    rows = [
        {"name": "a.jpg", "label": "line_chart"},
        {"name": "b.jpg", "label": "line_chart"},
        {"name": "c.jpg", "label": "logo"},
    ]
    assert coverage.class_distribution(rows, tmp_path) == {
        "line_chart": {"total": 2, "min_side_ge_150": 1, "small_or_unreadable": 1},
        "logo": {"total": 1, "min_side_ge_150": 1, "small_or_unreadable": 0},
    }


def test_class_distribution_counts_unreadable_as_small(tmp_path: Path):
    rows = [{"name": "gone.jpg", "label": "icon"}]
    assert coverage.class_distribution(rows, tmp_path) == {
        "icon": {"total": 1, "min_side_ge_150": 0, "small_or_unreadable": 1}
    }


def test_read_chart_without_a_cache_is_no_ocr_and_writes_nothing(tmp_path: Path):
    sample = make_sample(tmp_path, [{"name": "a.jpg", "label": "pie_chart"}])
    assert coverage.read_chart(sample, "a.jpg", "pie_chart")["outcome"] == "no_ocr"
    assert not (sample / "ocr").exists()


def test_read_chart_logs_a_reader_crash_as_error(tmp_path: Path):
    sample = make_sample(tmp_path, [{"name": "a.jpg", "label": "line_chart"}], ocr_for={"a.jpg"})
    (sample / "images" / "a.jpg").write_bytes(b"garbage")
    row = coverage.read_chart(sample, "a.jpg", "line_chart")
    assert row["outcome"] == "error"
    assert row["detail"]["error"]


def make_stage(series, line_series=None):
    return SimpleNamespace(series=series, line_series=line_series)


def test_line_outcome_segments(monkeypatch):
    series = [SimpleNamespace(points=[1])]
    traced_single = make_stage([], SimpleNamespace(points=[1]))
    nothing = make_stage([])
    monkeypatch.setattr(coverage, "series_verified", lambda stage: True)
    assert coverage._line_outcome(make_stage(series))[0] == "ok"
    monkeypatch.setattr(coverage, "series_verified", lambda stage: False)
    assert coverage._line_outcome(make_stage(series))[0] == "readable_but_unverified"
    assert coverage._line_outcome(traced_single)[0] == "readable_but_unverified"
    assert coverage._line_outcome(nothing)[0] == "not_read"


def test_pie_outcome_segments():
    empty = SimpleNamespace(slices=[], total=0.0, from_hints=False, verified=False)
    read = SimpleNamespace(
        slices=[SimpleNamespace(), SimpleNamespace()], total=50.0, from_hints=False, verified=False
    )
    from_hints = SimpleNamespace(slices=[SimpleNamespace()], total=100.0, from_hints=True, verified=False)
    ok = SimpleNamespace(slices=[SimpleNamespace()], total=100.0, from_hints=False, verified=True)
    for pie, outcome in (
        (None, "not_read"),
        (empty, "not_read"),
        (read, "readable_but_unverified"),
        (from_hints, "readable_but_unverified"),
        (ok, "ok"),
    ):
        assert coverage._pie_outcome(pie)[0] == outcome


def test_bars_outcome_segments():
    ok = SimpleNamespace(bars=[SimpleNamespace()], agreement=1.0, vertical=True, verified=True)
    read = SimpleNamespace(bars=[SimpleNamespace()], agreement=0.5, vertical=False, verified=False)
    empty = SimpleNamespace(bars=[], agreement=0.0, vertical=False, verified=False)
    for bars, outcome in (
        (None, "not_read"),
        (ok, "ok"),
        (read, "readable_but_unverified"),
        (empty, "not_read"),
    ):
        assert coverage._bars_outcome(bars)[0] == outcome


def test_scan_sample_segments_pass_pie_hints_and_never_write(tmp_path: Path, monkeypatch):
    sample = make_sample(
        tmp_path,
        [
            {"name": "l1.jpg", "label": "line_chart"},
            {"name": "l2.jpg", "label": "line_chart"},  # no cache: no_ocr
            {"name": "p1.jpg", "label": "pie_chart"},
            {"name": "b1.jpg", "label": "bar_chart"},
            {"name": "x1.jpg", "label": "logo"},  # unsupported class: out of `supported`
        ],
        ocr_for={"l1.jpg", "p1.jpg", "b1.jpg"},
    )
    (sample / "meta.jsonl").write_text(
        json.dumps({"name": "p1.jpg", "before": "allocations", "after": "next"}) + "\n", encoding="utf-8"
    )
    seen: list[tuple] = []

    def fake_analyze(image, ocr, chart_type, hints=()):
        seen.append((chart_type, tuple(hints)))
        if chart_type == "line_chart":
            return SimpleNamespace(series=[SimpleNamespace(points=[1])], line_series=None)
        if chart_type == "pie_chart":
            return SimpleNamespace(
                pie=SimpleNamespace(slices=[SimpleNamespace()], total=100.0, from_hints=True, verified=False)
            )
        return SimpleNamespace(
            labelled_bars=SimpleNamespace(
                bars=[SimpleNamespace()], agreement=0.0, vertical=True, verified=False
            )
        )

    monkeypatch.setattr(coverage, "analyze_ocr_cv", fake_analyze)
    monkeypatch.setattr(coverage, "series_verified", lambda stage: False)
    report = coverage.scan_sample(sample, jobs=1)
    assert seen == [("line_chart", ()), ("pie_chart", ("allocations", "next")), ("bar_chart", ())]
    expected_segments = {
        "ok": 0, "readable_but_unverified": 1, "not_read": 0, "table_page": 0,
        "no_ocr": 0, "error": 0, "charts": 1, "has_ocr": 1,
    }
    supported = report["supported"]
    # the table gate ran over every cached chart without flagging any of it
    for chart in supported.values():
        assert "table_page" in chart["segments"]
    line = dict(expected_segments, charts=2, no_ocr=1, has_ocr=1)
    assert supported["line_chart"]["segments"] == line
    assert supported["pie_chart"]["segments"] == expected_segments
    assert supported["bar_chart"]["segments"] == expected_segments
    assert report["class_distribution"]["logo"]["total"] == 1
    assert len(supported["line_chart"]["charts"]) == 2
    # the scan only reads: nothing new appears in the sample dir
    assert sorted(path.name for path in (sample / "ocr").iterdir()) == [
        "b1.jpg.json", "l1.jpg.json", "p1.jpg.json",
    ]


def test_format_report_makes_a_markdown_table_per_sample():
    segments = {
        "ok": 1, "readable_but_unverified": 2, "not_read": 3, "no_ocr": 4, "error": 0,
        "charts": 6, "has_ocr": 2,
    }
    report = {
        "samples": {
            "dev": {
                "sample": "dev",
                "images": 2,
                "class_distribution": {
                    "line_chart": {"total": 1, "min_side_ge_150": 1, "small_or_unreadable": 0}
                },
                "supported": {label: {"segments": dict(segments)} for label in coverage.SUPPORTED_CLASSES},
            }
        }
    }
    text = coverage.format_report(report)
    assert "## dev (2 images)" in text
    assert "| line_chart | 1 | 1 | 0 |" in text  # class distribution row
    assert "| line_chart | 6 | 2 | 1 | 2 | 3 | 4 | 0 |" in text  # supported row
    assert "no_ocr" in text


def test_run_scan_keys_reports_by_sample_name(tmp_path: Path, monkeypatch):
    make_sample(tmp_path / "one", [{"name": "a.jpg", "label": "line_chart"}])
    make_sample(tmp_path / "two", [{"name": "a.jpg", "label": "logo"}])
    monkeypatch.setattr(coverage, "class_distribution", lambda rows, images: {})
    report = coverage.run_scan([tmp_path / "one", tmp_path / "two"], jobs=1)
    assert set(report["samples"]) == {"one", "two"}
    assert report["samples"]["one"]["images"] == 1
    assert report["samples"]["two"]["supported"]["bar_chart"]["segments"]["charts"] == 0
def test_read_chart_counts_table_gate_routed_pages_as_table_page(tmp_path: Path, monkeypatch):
    sample = make_sample(tmp_path, [{"name": "t1.jpg", "label": "line_chart"}], ocr_for={"t1.jpg"})

    class FakeDecision:
        is_table = True
        confidence = 0.87
        reasons = ["rules", "row_grid"]

    def fake_gate(image, tokens=None, threshold=0.45):
        assert tokens is not None, "the gate sees the cached OCR tokens"
        return FakeDecision()

    monkeypatch.setattr(coverage, "detect_table_page", fake_gate)
    row = coverage.read_chart(sample, "t1.jpg", "line_chart")
    assert row["outcome"] == "table_page"
    assert row["detail"] == {"confidence": 0.87, "reasons": ["rules", "row_grid"]}
