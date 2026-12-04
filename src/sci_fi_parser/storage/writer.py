from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def save_image_set(image_set, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw"
    table_dir = output_dir / "tables"

    raw_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "image_set.jsonl"

    with raw_path.open("a", encoding="utf-8", newline="\n") as f:
        for image_id, image_record in image_set.items():
            record = {"image_id": image_id, **_record_to_dict(image_record)}
            f.write(json.dumps(record, default=_json_default, ensure_ascii=False) + "\n")

    _rebuild_tables(raw_path, table_dir)


def _rebuild_tables(raw_path: Path, table_dir: Path) -> None:
    """Rebuild charts/series/points parquet from the full accumulated JSONL."""
    charts, series_rows, points = [], [], []

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = record["image_id"]

            metadata = record.get("metadata", {})
            extraction = metadata.get("extraction", {})
            output = record.get("output", {})
            vlm = record.get("vlm", {})
            vlm_result = vlm.get("result", {}) or {}
            vlm_raw = vlm.get("raw", {}) or {}

            # a page of several charts gives one chart row per panel ("<image>#<k>")
            panels = vlm_result.get("panels") or []
            readings = list(enumerate(panels)) if panels else [(None, vlm_result)]
            for panel_index, reading in readings:
                reading = reading or {}
                chart_id = str(image_id) if panel_index is None else f"{image_id}#{panel_index}"
                charts.append(
                    {
                        "chart_id": chart_id,
                        "image_id": str(image_id),
                        "panel_index": panel_index,
                        "pdf_id": extraction.get("pdf_id"),
                        "page_number": _safe_int(extraction.get("page_number")),
                        "source_type": extraction.get("source_type"),
                        "image_path": str(output.get("path")) if output.get("path") is not None else None,
                        "chart_type": reading.get("chart_type"),
                        # the model's judgment whether the image can be read; None for CV readings
                        "information": reading.get("information"),
                        "missing_information": reading.get("missing_information"),
                        **_evidence(vlm_raw, panel_index),
                        "model": vlm_raw.get("model"),
                        "created_at": vlm_raw.get("created_at"),
                        "total_duration": vlm_raw.get("total_duration"),
                        "load_duration": vlm_raw.get("load_duration"),
                        "eval_count": vlm_raw.get("eval_count"),
                        "eval_duration": vlm_raw.get("eval_duration"),
                    }
                )
                _add_series(reading, chart_id, series_rows, points)

    pd.DataFrame(charts).to_parquet(table_dir / "charts.parquet", index=False)
    pd.DataFrame(series_rows).to_parquet(table_dir / "series.parquet", index=False)
    pd.DataFrame(points).to_parquet(table_dir / "points.parquet", index=False)


def _evidence(vlm_raw: dict, panel_index: int | None) -> dict:
    """Where a chart's reading came from and how far it was checked.

    ``source`` is "cv" or "vlm" (the fallback model read it); ``cv_reader`` the CV reader that
    made the reading, or for a VLM reading what CV had made of the chart; ``verified`` whether
    the values were checked against independent evidence on the chart (printed values matching
    the drawing, or several series checking out together); a VLM reading is not. ``vlm_failed``
    marks a CV reading kept because the fallback request failed.
    """

    def pick(key: str, panel_key: str):
        values = vlm_raw.get(panel_key)
        if panel_index is not None and isinstance(values, list) and panel_index < len(values):
            return values[panel_index]
        return vlm_raw.get(key)

    source = pick("source", "panel_sources")
    if source == "vlm":
        reader = vlm_raw.get("cv_reader") if panel_index is None else pick("reader", "panel_readers")
        return {"source": "vlm", "cv_reader": reader, "verified": False, "vlm_failed": False}
    return {
        "source": source,
        "cv_reader": pick("reader", "panel_readers"),
        "verified": bool(pick("verified", "panel_verified")),
        "vlm_failed": "vlm_error" in vlm_raw,
    }


def _add_series(reading: dict, chart_id: str, series_rows: list, points: list) -> None:
    """Append one chart reading's series and points rows."""

    for series_index, s in enumerate(reading.get("series", []) or []):
        series_id = str(uuid4())
        series_rows.append(
            {
                "series_id": series_id,
                "chart_id": chart_id,
                "series_index": series_index,
                "series_name": s.get("name"),
            }
        )
        for point_index, p in enumerate(s.get("points", []) or []):
            x_raw = p.get("x")
            points.append(
                {
                    "point_id": str(uuid4()),
                    "chart_id": chart_id,
                    "series_id": series_id,
                    "point_index": point_index,
                    "x_raw": str(x_raw) if x_raw is not None else None,
                    "x_numeric": _safe_float(x_raw),
                    "x_type": _infer_x_type(x_raw),
                    "y": _safe_float(p.get("y")),
                    "y_unit": p.get("y_unit"),
                }
            )


def _record_to_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, dict):
        return record
    if hasattr(record, "model_dump"):
        return record.model_dump()
    if hasattr(record, "__dict__"):
        return record.__dict__
    raise TypeError(f"Cannot serialize record of type {type(record)}")


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _infer_x_type(value: Any) -> str:
    if value is None:
        return "unknown"

    value_str = str(value)

    if value_str.isdigit() and len(value_str) == 4:
        return "year"

    try:
        float(value_str)
        return "numeric"
    except ValueError:
        return "category"


def save_pdf_set(pdf_set, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw"
    table_dir = output_dir / "tables"

    raw_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "pdf_set.jsonl"

    with raw_path.open("a", encoding="utf-8", newline="\n") as f:
        for pdf_id, pdf_record in pdf_set.items():
            record = {"pdf_id": pdf_id, **_record_to_dict(pdf_record)}
            f.write(json.dumps(record, default=_json_default, ensure_ascii=False) + "\n")

    _rebuild_pdfs_table(raw_path, table_dir)


def _rebuild_pdfs_table(raw_path: Path, table_dir: Path) -> None:
    """Rebuild pdfs.parquet from the full accumulated pdf_set.jsonl."""
    rows = []

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    pd.DataFrame(rows).to_parquet(table_dir / "pdfs.parquet", index=False)
