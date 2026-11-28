"""Tests for the detector training-dataset exporter (spec 4.5 and the 5.2 data half)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.labelling import export
from sci_fi_parser.labelling.export import (
    IGNORE_TRANSCRIPTION,
    LabelBox,
    View,
    build_dataset,
    chart_views,
    load_done_charts,
    main,
    map_points,
    scatter_auto_charts,
    scatter_label_boxes,
    view_boxes,
)
from sci_fi_parser.object_detection import ocr
from sci_fi_parser.object_detection.models import OcrBox, OcrOutput, OcrToken
from sci_fi_parser.object_detection.ocr import _MAX_UPSCALE, _UPSCALED_LONG_SIDE

_IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _write_image(path: Path, width: int = 240, height: int = 160) -> np.ndarray:
    image = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(image, "Jan", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return image


def _box(points, text: str, ignore: bool = False) -> dict:
    return {"points": points, "text": text, "ignore": ignore, "origin": "manual", "edited": False}


def _small_box(text: str) -> dict:
    return _box([[5, 5], [20, 5], [20, 12], [5, 12]], text)


def _queue_chart(
    tmp_path: Path, source: str, name: str, boxes: list[dict], status: str = "done"
) -> dict:
    image_path = tmp_path / "images" / f"{name}.png"
    _write_image(image_path)
    labels_root = tmp_path / "labels"
    label_path = labels_root / source / f"{name}.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "chart_id": f"{source}/{name}",
        "image": str(image_path),
        "width": 240,
        "height": 160,
        "status": status,
        "guideline_version": 1,
        "seconds_spent": 0.0,
        "updated": "2026-11-19T00:00:00+00:00",
        "boxes": boxes,
    }
    label_path.write_text(json.dumps(payload), encoding="utf-8")
    return {"chart_id": f"{source}/{name}", "source": source, "name": name, "image": str(image_path)}


def _write_queue(tmp_path: Path, entries: list[dict]) -> Path:
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"version": 1, "charts": entries}), encoding="utf-8")
    return queue_path


def _read_lines(path: Path) -> list[tuple[str, list[dict]]]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        image, payload = line.split("\t", 1)
        lines.append((image, json.loads(payload)))
    return lines


def _chart_of_view(image_ref: str) -> str:
    stem = image_ref.removeprefix("views/").removesuffix(".png")
    for view in ("rot-90", "rot-45", "upscaled", "native"):
        if stem.endswith(f"_{view}"):
            return stem[: -(len(view) + 1)]
    raise AssertionError(f"unexpected view image {image_ref}")


def _tall_boxes() -> list[LabelBox]:
    return [
        LabelBox([[x, 40], [x + 10, 40], [x + 10, 95], [x, 95]], f"t{x}", False) for x in (5, 25, 45)
    ]


# --------------------------------------------------------------------------- views


def test_round_trip_of_points_through_every_view_within_half_pixel():
    image = np.full((120, 200, 3), 255, np.uint8)
    cv2.putText(image, "x", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    boxes = [
        LabelBox([[10, 10], [60, 10], [60, 22], [10, 22]], "abc", False),
        # A box rotated by 30 degrees.
        LabelBox(
            [
                [100 - 20 * np.cos(np.radians(30)) + 5 * np.sin(np.radians(30)),
                 80 - 20 * np.sin(np.radians(30)) - 5 * np.cos(np.radians(30))],
                [100 + 20 * np.cos(np.radians(30)) + 5 * np.sin(np.radians(30)),
                 80 + 20 * np.sin(np.radians(30)) - 5 * np.cos(np.radians(30))],
                [100 + 20 * np.cos(np.radians(30)) - 5 * np.sin(np.radians(30)),
                 80 + 20 * np.sin(np.radians(30)) + 5 * np.cos(np.radians(30))],
                [100 - 20 * np.cos(np.radians(30)) - 5 * np.sin(np.radians(30)),
                 80 - 20 * np.sin(np.radians(30)) + 5 * np.cos(np.radians(30))],
            ],
            "rot",
            False,
        ),
        *_tall_boxes(),
    ]
    views = chart_views(image, boxes)
    assert [view.name for view in views] == ["native", "upscaled", "rot-45", "rot-90"]
    for view in views:
        back = cv2.invertAffineTransform(view.matrix)
        for box in boxes:
            mapped = map_points(box.points, view.matrix)
            recovered = map_points(mapped, back)
            error = float(np.max(np.abs(recovered - np.asarray(box.points))))
            assert error < 0.5, f"{view.name}: round-trip error {error}"


def test_views_when_pipeline_does_not_enlarge():
    image = np.full((1600, 2000, 3), 255, np.uint8)
    boxes = [LabelBox([[10, 10], [60, 10], [60, 22], [10, 22]], "abc", False)]
    views = chart_views(image, boxes)
    assert [view.name for view in views] == ["native", "rot-45"]
    assert views[0].image.shape == (1600, 2000, 3)
    for view in views:
        back = cv2.invertAffineTransform(view.matrix)
        recovered = map_points(map_points(boxes[0].points, view.matrix), back)
        assert float(np.max(np.abs(recovered - np.asarray(boxes[0].points)))) < 0.5


def test_rotated_views_call_ocr_rotate_image_on_the_enlarged_image(monkeypatch):
    calls: list[tuple[tuple, float]] = []
    real = ocr._rotate_image

    def spy(image, angle):
        calls.append((image.shape, angle))
        return real(image, angle)

    monkeypatch.setattr(ocr, "_rotate_image", spy)
    image = np.full((120, 200, 3), 255, np.uint8)

    views = chart_views(image, _tall_boxes())
    assert [view.name for view in views] == ["native", "upscaled", "rot-45", "rot-90"]
    assert [angle for _, angle in calls] == [ocr._DIAGONAL_ANGLE, ocr._VERTICAL_ANGLE]
    scale = min(_MAX_UPSCALE, _UPSCALED_LONG_SIDE / 200)
    assert calls[0][0] == (int(round(120 * scale)), int(round(200 * scale)), 3)

    calls.clear()
    views = chart_views(image, [LabelBox([[10, 10], [50, 10], [50, 20], [10, 20]], "a", False)])
    assert [view.name for view in views] == ["native", "upscaled", "rot-45"]
    assert [angle for _, angle in calls] == [ocr._DIAGONAL_ANGLE]

    calls.clear()
    big = np.full((1600, 2000, 3), 255, np.uint8)
    chart_views(big, _tall_boxes())
    assert calls[0][0] == (1600, 2000, 3), "without enlarging, rotations run on the native image"
    assert [angle for _, angle in calls] == [ocr._DIAGONAL_ANGLE, ocr._VERTICAL_ANGLE]


def test_vertical_view_only_when_pipeline_would_run_it():
    image = np.full((120, 200, 3), 255, np.uint8)
    few_tall = _tall_boxes()[: ocr._MIN_TALL_TOKENS - 1]
    assert [view.name for view in chart_views(image, few_tall)] == ["native", "upscaled", "rot-45"]
    assert [view.name for view in chart_views(image, _tall_boxes())] == [
        "native",
        "upscaled",
        "rot-45",
        "rot-90",
    ]


# ------------------------------------------------------------------- clipping rules


def test_boxes_outside_view_dropped_or_clipped_and_ignored():
    view = View("native", np.zeros((100, 100, 3), np.uint8), _IDENTITY.copy())
    boxes = [
        LabelBox([[10, 10], [50, 10], [50, 30], [10, 30]], "in", False),
        LabelBox([[10, 10], [50, 10], [50, 30], [10, 30]], "ign", True),
        LabelBox([[40, 40], [140, 40], [140, 60], [40, 60]], "part", False),
        LabelBox([[80, 70], [140, 70], [140, 90], [80, 90]], "out", False),
        LabelBox([[50, 10], [150, 10], [150, 30], [50, 30]], "half", False),
    ]
    result = {box.text: box for box in view_boxes(boxes, view)}
    assert set(result) == {"in", "ign", "part", "half"}
    assert result["in"].points == [[10.0, 10.0], [50.0, 10.0], [50.0, 30.0], [10.0, 30.0]]
    assert result["in"].ignore is False
    assert result["ign"].ignore is True
    assert result["part"].ignore is True
    assert result["part"].points == [[40.0, 40.0], [100.0, 40.0], [100.0, 60.0], [40.0, 60.0]]
    # Exactly 50 % outside is not "more than 50 % outside": clipped and ignored.
    assert result["half"].ignore is True
    assert result["half"].points == [[50.0, 10.0], [100.0, 10.0], [100.0, 30.0], [50.0, 30.0]]


def test_rotated_box_partly_outside_is_clipped_to_its_bounds():
    view = View("native", np.zeros((100, 100, 3), np.uint8), _IDENTITY.copy())
    box = LabelBox([[80, 45], [110, 45], [110, 55], [80, 55]], "edge", False)
    (result,) = view_boxes([box], view)
    assert result.ignore is True
    assert result.points == [[80.0, 45.0], [100.0, 45.0], [100.0, 55.0], [80.0, 55.0]]


# ------------------------------------------------------------------- end-to-end export


def test_build_dataset_ignore_boxes_export_as_hash_and_points_scale(tmp_path):
    points = [[10.5, 10.25], [50.5, 10.25], [50.5, 20.25], [10.5, 20.25]]
    entry = _queue_chart(
        tmp_path,
        "funds",
        "f0",
        [_box(points, "hello"), _box([[60, 30], [90, 30], [90, 40], [60, 40]], "junk", ignore=True)],
    )
    queue = _write_queue(tmp_path, [entry])
    stats = build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        run_name="run1",
        val_share=0.0,
    )
    run_dir = tmp_path / "export" / "run1"
    assert stats["charts"] == 1 and stats["train_lines"] == 3 and stats["val_lines"] == 0
    lines = _read_lines(run_dir / "train.txt")
    assert {image for image, _ in lines} == {
        "views/funds_f0_native.png",
        "views/funds_f0_upscaled.png",
        "views/funds_f0_rot-45.png",
    }
    assert (run_dir / "views" / "funds_f0_native.png").exists()
    for image, records in lines:
        transcriptions = {record["transcription"] for record in records}
        assert IGNORE_TRANSCRIPTION in transcriptions and "hello" in transcriptions
        hello = next(record for record in records if record["transcription"] == "hello")
        if image.endswith("_native.png"):
            expected = points
        else:
            scale = min(_MAX_UPSCALE, _UPSCALED_LONG_SIDE / 240)
            if image.endswith("_upscaled.png"):
                expected = [[x * scale, y * scale] for x, y in points]
            else:
                continue
        error = float(np.max(np.abs(np.asarray(hello["points"]) - np.asarray(expected))))
        assert error < 0.5, f"{image}: {error}"


def test_first_n_limits_to_first_done_charts_in_queue_order(tmp_path):
    entries = [
        _queue_chart(tmp_path, "funds", "todo", [_small_box("t")], status="todo"),
        _queue_chart(tmp_path, "funds", "d1", [_small_box("a")]),
        _queue_chart(tmp_path, "funds", "d2", [_small_box("b")]),
        _queue_chart(tmp_path, "funds", "d3", [_small_box("c")]),
    ]
    queue = _write_queue(tmp_path, entries)
    charts = load_done_charts(json.loads(queue.read_text())["charts"], tmp_path / "labels", queue, first=2)
    assert [chart.chart_id for chart in charts] == ["funds/d1", "funds/d2"]
    stats = build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        first=2,
        val_share=0.0,
    )
    train_lines = _read_lines(tmp_path / "export" / "run1" / "train.txt")
    charts_in_file = {_chart_of_view(image) for image, _ in train_lines}
    assert charts_in_file == {"funds_d1", "funds_d2"}
    assert stats["charts"] == 2


def test_val_split_is_per_chart_stratified_by_source_and_deterministic(tmp_path):
    entries = []
    for index in range(5):
        entries.append(_queue_chart(tmp_path, "funds", f"f{index}", [_small_box("x")]))
        entries.append(_queue_chart(tmp_path, "benetech", f"b{index}", [_small_box("x")]))
    queue = _write_queue(tmp_path, entries)

    def run(export_root: Path) -> tuple[set[str], set[str]]:
        build_dataset(
            queue_path=queue,
            labels_root=tmp_path / "labels",
            export_root=export_root,
            val_share=0.4,
        )
        train = {_chart_of_view(image) for image, _ in _read_lines(export_root / "run1" / "train.txt")}
        val = {_chart_of_view(image) for image, _ in _read_lines(export_root / "run1" / "val.txt")}
        return train, val

    train, val = run(tmp_path / "export1")
    assert not (train & val), "no chart may contribute views to both train and val"
    assert len(val) == 4  # round(0.4 * 5) per source, two sources
    assert sum(chart.startswith("funds_") for chart in val) == 2
    assert sum(chart.startswith("benetech_") for chart in val) == 2
    # Every view of a chart lands in the same file: 3 views per chart, none split.
    counts: dict[str, int] = {}
    for path_name in ("train.txt", "val.txt"):
        for image, _ in _read_lines(tmp_path / "export1" / "run1" / path_name):
            counts[_chart_of_view(image)] = counts.get(_chart_of_view(image), 0) + 1
    assert set(counts.values()) == {3}
    train2, val2 = run(tmp_path / "export2")
    assert (train, val) == (train2, val2), "seed 0 makes the split deterministic"


# ------------------------------------------------------------------- scatter auto labels


def _poly(x0, y0, x1, y1, x2, y2, x3, y3) -> dict:
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3}


def _entry(identifier: int, text: str, role: str, polygon: dict) -> dict:
    return {"id": identifier, "text": text, "role": role, "polygon": polygon}


def _scatter_record() -> dict:
    return {
        "source": "extracted",
        "chart-type": "scatter",
        "text": [
            _entry(0, "Title", "chart_title", _poly(100, 10, 200, 10, 200, 20, 100, 20)),
            _entry(1, "5", "tick_label", _poly(10, 50, 20, 50, 20, 58, 10, 58)),
            _entry(2, "10", "tick_label", _poly(10, 70, 24, 70, 24, 78, 10, 78)),
            _entry(3, "15", "tick_label", _poly(10, 90, 24, 90, 24, 98, 10, 98)),
            # Newline in the text -> ignore.
            _entry(4, "line1\nline2", "other", _poly(30, 100, 60, 100, 60, 110, 30, 110)),
            # Short side 20 > 1.6 * median tick short side (8) -> ignore.
            _entry(5, "BIG", "other", _poly(100, 100, 140, 100, 140, 120, 100, 120)),
            _entry(6, "ok", "other", _poly(150, 100, 170, 100, 170, 108, 150, 108)),
        ],
    }


def _token(text: str, points: list[list[float]]) -> OcrToken:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return OcrToken(
        token_id=f"ocr-{text}",
        original_text=text,
        normalized_text=text,
        confidence=0.9,
        box=OcrBox(left=min(xs), top=min(ys), right=max(xs), bottom=max(ys)),
        polygon=points,
    )


def _fake_ocr_factory(tokens: list[OcrToken]):
    class _Fake:
        def __init__(self, path):
            self.path = path

        def run_ocr(self) -> OcrOutput:
            return OcrOutput(tokens=tokens)

    return _Fake


def test_scatter_auto_label_rules(tmp_path):
    image_path = tmp_path / "images" / "s1.jpg"
    _write_image(image_path, width=200, height=150)
    record = _scatter_record()
    tokens = [
        # Overlaps the annotated "5" polygon (IoU 1.0 >= 0.3): not added.
        _token("TICK", [[10, 50], [20, 50], [20, 58], [10, 58]]),
        # Overlaps no annotated polygon: becomes an ignore region.
        _token("LEGEND", [[150, 130], [185, 130], [185, 140], [150, 140]]),
    ]
    auto_ocr_root = tmp_path / "auto_ocr"
    boxes = scatter_label_boxes(record, image_path, auto_ocr_root, ocr_factory=_fake_ocr_factory(tokens))

    assert len(boxes) == 8  # 7 annotated polygons + 1 unmatched OCR token
    by_text = {box.text: box for box in boxes}
    assert by_text["line1\nline2"].ignore is True
    assert by_text["BIG"].ignore is True
    assert by_text["ok"].ignore is False
    assert by_text["Title"].ignore is False
    assert by_text["5"].ignore is False
    assert "TICK" not in by_text
    assert by_text["LEGEND"].ignore is True

    # The production OCR run is disk-cached and reused.
    cache = auto_ocr_root / "s1.json"
    assert cache.exists()

    def failing_factory(path):  # pragma: no cover - must not be called
        raise AssertionError("cache miss")

    cached = scatter_label_boxes(record, image_path, auto_ocr_root, ocr_factory=failing_factory)
    assert [(box.text, box.ignore) for box in cached] == [(box.text, box.ignore) for box in boxes]


def test_scatter_auto_charts_only_extracted_scatter_and_get_views(tmp_path):
    benetech = tmp_path / "benetech"
    annotations = benetech / "annotations"
    annotations.mkdir(parents=True)
    _write_image(benetech / "images" / "s1.jpg", width=240, height=160)
    _write_image(benetech / "images" / "l1.jpg", width=240, height=160)
    _write_image(benetech / "images" / "g1.jpg", width=240, height=160)
    record = _scatter_record()
    (annotations / "s1.json").write_text(json.dumps(record), encoding="utf-8")
    (annotations / "l1.json").write_text(
        json.dumps({**record, "chart-type": "line"}), encoding="utf-8"
    )
    (annotations / "g1.json").write_text(
        json.dumps({**record, "source": "generated"}), encoding="utf-8"
    )
    entry = _queue_chart(tmp_path, "funds", "f0", [_small_box("x")])
    queue = _write_queue(tmp_path, [entry])
    tokens = [_token("LEGEND", [[150, 130], [185, 130], [185, 140], [150, 140]])]

    charts = scatter_auto_charts(benetech, tmp_path / "auto_ocr", ocr_factory=_fake_ocr_factory(tokens))
    assert [chart.chart_id for chart in charts] == ["scatter/s1"]

    stats = build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        val_share=0.0,
        extra_auto=["scatter"],
        benetech_root=benetech,
        auto_ocr_root=tmp_path / "auto_ocr",
        ocr_factory=_fake_ocr_factory(tokens),
    )
    assert stats["charts"] == 2
    lines = _read_lines(tmp_path / "export" / "run1" / "train.txt")
    charts_in_file = {_chart_of_view(image) for image, _ in lines}
    assert charts_in_file == {"funds_f0", "scatter_s1"}
    scatter_views = [image for image, _ in lines if _chart_of_view(image) == "scatter_s1"]
    assert {view.rsplit("_", 1)[1] for view in scatter_views} == {"native.png", "upscaled.png", "rot-45.png"}
    # The unmatched OCR token is exported as an ignore region in every scatter view.
    for image, records in lines:
        if _chart_of_view(image) == "scatter_s1":
            assert IGNORE_TRANSCRIPTION in {record["transcription"] for record in records}


def test_pad_box_expands_every_side_in_the_boxs_own_axes():
    from sci_fi_parser.labelling.export import _pad_box

    points = [[5, 5], [20, 5], [20, 12], [5, 12]]
    padded = _pad_box(points, 2.0)
    assert padded == [[3, 3], [22, 3], [22, 14], [3, 14]]

    # A rotated box (45 degrees) grows along its own axes; the centre is unchanged.
    angle = np.deg2rad(45)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    base = np.array([[0, -4], [8, 4], [0, 12], [-8, 4]], dtype=float)  # 16 x 8 rect
    rotated = (rot @ base.T).T
    centre = rotated.mean(axis=0)
    out = np.asarray(_pad_box(rotated.tolist(), 2.0))
    assert np.allclose(out.mean(axis=0), centre, atol=1e-9)
    # Each corner moved outward by exactly 2*sqrt(2) along the diagonal.
    moved = out - rotated
    assert np.allclose(np.linalg.norm(moved, axis=1), 2 * np.sqrt(2), atol=1e-9)

    assert _pad_box(points, 0.0) == [[5.0, 5.0], [20.0, 5.0], [20.0, 12.0], [5.0, 12.0]]


def test_build_dataset_pad_native_scales_exported_points(tmp_path):
    entry = _queue_chart(tmp_path, "funds", "p0", [_box([[10, 10], [30, 10], [30, 20], [10, 20]], "Jan")])
    queue = _write_queue(tmp_path, [entry])
    build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        run_name="pad",
        val_share=0.0,
        pad_native=4.0,
    )
    lines = _read_lines(tmp_path / "export" / "pad" / "train.txt")
    native = next(
        record for image, records in lines if image.endswith("funds_p0_native.png")
        for record in records if record["transcription"] == "Jan"
    )
    # The native view exports points unchanged apart from the 4 px pad per side.
    assert native["points"] == [[6, 6], [34, 6], [34, 24], [6, 24]]


def test_cli_main_writes_the_run_directory(tmp_path):
    entry = _queue_chart(tmp_path, "funds", "f0", [_small_box("x")])
    queue = _write_queue(tmp_path, [entry])
    exit_code = main(
        [
            "myrun",
            "--queue",
            str(queue),
            "--labels-root",
            str(tmp_path / "labels"),
            "--export-root",
            str(tmp_path / "export"),
            "--val-share",
            "0",
        ]
    )
    assert exit_code == 0
    run_dir = tmp_path / "export" / "myrun"
    assert (run_dir / "train.txt").exists()
    assert (run_dir / "val.txt").exists()
    assert list((run_dir / "views").glob("*.png"))


def test_export_module_reuses_ocr_geometry_not_a_reimplementation():
    # The view geometry must come from ocr.py's own helpers, not a reimplementation.
    source = Path(export.__file__).read_text(encoding="utf-8")
    assert "ocr._rotate_image(" in source
    assert "ocr._is_tall(" in source
    assert "ocr._MIN_TALL_TOKENS" in source
    assert "_UPSCALED_LONG_SIDE" in source and "_MAX_UPSCALE" in source and "_MIN_UPSCALE" in source
    assert "cv2.invertAffineTransform(inverse)" in source


def test_build_dataset_reads_gif_chart_images(tmp_path):
    """Fund charts can be GIFs; OpenCV cannot read those, production goes via PIL."""
    from PIL import Image

    image_path = tmp_path / "images" / "g0.gif"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((160, 240, 3), 255, np.uint8)).save(image_path, format="GIF")
    label_path = tmp_path / "labels" / "funds" / "g0.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(
        json.dumps(
            {
                "chart_id": "funds/g0",
                "image": str(image_path),
                "width": 240,
                "height": 160,
                "status": "done",
                "guideline_version": 1,
                "seconds_spent": 0.0,
                "updated": "2026-11-19T00:00:00+00:00",
                "boxes": [_box([[5, 5], [20, 5], [20, 12], [5, 12]], "Jan")],
            }
        ),
        encoding="utf-8",
    )
    queue = _write_queue(
        tmp_path,
        [{"chart_id": "funds/g0", "source": "funds", "name": "g0", "image": str(image_path)}],
    )
    stats = build_dataset(
        queue_path=queue,
        labels_root=tmp_path / "labels",
        export_root=tmp_path / "export",
        run_name="run1",
        val_share=0.0,
    )
    assert stats["charts"] == 1
    lines = _read_lines(tmp_path / "export" / "run1" / "train.txt")
    assert any(image.endswith("funds_g0_native.png") for image, _ in lines)


if __name__ == "__main__":
    pytest.main([__file__])
