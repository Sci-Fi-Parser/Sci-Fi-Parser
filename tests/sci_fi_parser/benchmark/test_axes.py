from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sci_fi_parser.benchmark import axes
from sci_fi_parser.benchmark.axes import (
    Chart,
    Tick,
    _axis_aligned_boxes,
    _chart_polygons,
    _oracle_det_ocr,
    _oracle_ocr,
    format_table,
    label_matches,
    pipeline_cropper,
    polygon_text_angle,
    rec_sanity,
    rotated_text_samples,
)
from sci_fi_parser.object_detection.models import ValueBar, ValueBars


def _text_entry(identifier: int, text: str, polygon: list[list[float]], role: str = "tick_label") -> dict:
    return {
        "id": identifier,
        "text": text,
        "role": role,
        "polygon": {f"{axis}{i}": polygon[i]["xy".index(axis)] for i in range(4) for axis in "xy"},
    }


def _chart(texts: list[dict], image_path: Path, chart_type: str = "line") -> Chart:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    return Chart(
        stem=image_path.stem,
        chart_type=chart_type,
        image_path=image_path,
        labels=[Tick(text="A", polygon=square, point=(5.0, 90.0))],
        values=[Tick(text="0", polygon=square, point=(0.0, 90.0))],
        value_axis="y",
        text=texts,
        plot_box=None,
    )


def _fake_rec_model(label: str = "READ", score: float = 0.5):
    def rec_model(crops, return_word_box: bool = False):
        return [{"rec_text": (label, []), "rec_score": score} for _ in crops]

    return rec_model


def test_chart_polygons_and_boxes_match_oracle_ocr(tmp_path: Path):
    polygon = [[10, 20], [50, 22], [49, 32], [9, 30]]
    chart = _chart([_text_entry(0, "Jan", polygon)], tmp_path / "c1.jpg")
    polygons = _chart_polygons(chart)
    assert len(polygons) == 1
    np.testing.assert_allclose(polygons[0], np.array(polygon, dtype=np.float32))
    boxes = _axis_aligned_boxes(polygons)
    assert boxes[0] == [9.0, 20.0, 50.0, 32.0]
    output = _oracle_ocr(chart)
    assert [t.original_text for t in output.tokens] == ["Jan"]
    assert output.tokens[0].box.left == pytest.approx(9.0)
    assert output.tokens[0].text_height == pytest.approx(min(cv2.minAreaRect(polygons[0])[1]))


def test_oracle_det_ocr_uses_recogniser_text_and_annotated_boxes(tmp_path: Path):
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Hello", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    polygon = [[18, 40], [120, 40], [120, 70], [18, 70]]
    chart = _chart([_text_entry(0, "annotated", polygon)], tmp_path / "c1.jpg")
    image_path = tmp_path / "c1.jpg"
    cv2.imwrite(str(image_path), image)
    chart.image_path = image_path

    output, per_text = _oracle_det_ocr(
        chart, image, rec_model=_fake_rec_model("Hello", 0.9), cropper=pipeline_cropper()
    )

    assert [t.original_text for t in output.tokens] == ["Hello"]
    assert output.tokens[0].confidence == pytest.approx(0.9)
    assert output.tokens[0].box.left == pytest.approx(18.0)
    assert output.tokens[0].box.right == pytest.approx(120.0)
    assert output.tokens[0].text_height == pytest.approx(min(cv2.minAreaRect(_chart_polygons(chart)[0])[1]))
    assert per_text == [
        {"id": 0, "role": "tick_label", "annotated": "annotated", "recognised": "Hello", "score": 0.9}
    ]


def _rotated_polygon(center, length: float, height: float, degrees: float) -> np.ndarray:
    """A rectangle whose long side runs at ``degrees`` (image coords, y down)."""

    angle = np.radians(degrees)
    along = np.array([np.cos(angle), np.sin(angle)])
    down = np.array([-along[1], along[0]])  # 90° clockwise from the reading direction
    half_l, half_h = length / 2, height / 2
    centre = np.array(center, dtype=np.float64)
    return np.array(
        [
            centre - half_l * along - half_h * down,
            centre + half_l * along - half_h * down,
            centre + half_l * along + half_h * down,
            centre - half_l * along + half_h * down,
        ],
        dtype=np.float32,
    )


@pytest.mark.parametrize("degrees", [-45.0, 45.0, 90.0, -90.0])
def test_pipeline_crop_makes_rotated_polygons_wide(degrees: float):
    image = np.full((240, 240, 3), 255, dtype=np.uint8)
    polygon = _rotated_polygon((120, 120), length=120.0, height=16.0, degrees=degrees)
    crop = pipeline_cropper()(image, [polygon])[0]
    # After the pipeline's own orientation fix the crop is wider than tall.
    assert crop.shape[1] >= crop.shape[0]
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_polygon_text_angle_and_rotated_samples():
    horizontal = _rotated_polygon((50, 50), 40.0, 8.0, 0.0)
    diagonal = _rotated_polygon((50, 50), 40.0, 8.0, -45.0)
    vertical = _rotated_polygon((50, 50), 40.0, 8.0, -90.0)
    assert polygon_text_angle(horizontal) == pytest.approx(0.0, abs=1.0)
    assert polygon_text_angle(diagonal) == pytest.approx(135.0, abs=1.0)
    assert polygon_text_angle(vertical) == pytest.approx(90.0, abs=1.0)

    texts = [
        _text_entry(0, "h", horizontal.tolist()),
        _text_entry(1, "d", diagonal.tolist()),
        _text_entry(2, "v", vertical.tolist()),
    ]
    chart = _chart(texts, Path("c.jpg"))
    samples = rotated_text_samples([chart], per_angle=10)
    assert [text["text"] for _, text in samples] == ["d", "v"]  # the horizontal one is skipped


def test_rec_sanity_counts_exact_tick_label_matches():
    records = [
        {
            "oracle_det_texts": [
                {"role": "tick_label", "annotated": "Jan", "recognised": "Jan"},
                {"role": "tick_label", "annotated": "Feb", "recognised": "Fob"},
                {"role": "chart_title", "annotated": "Title", "recognised": "Wrong"},
            ]
        }
    ]
    assert label_matches("Jan", "Jan", tolerant=False)
    sanity = rec_sanity(records)
    assert sanity["tick_label_total"] == 2
    assert sanity["tick_label_exact"] == 1
    assert sanity["tick_label_exact_share"] == pytest.approx(0.5)


def test_format_table_renders_milliseconds(tmp_path: Path):
    summaries = {"all": {"charts": 2, "ocr_ms_median": 123.456, "both_clean": 0.5}}
    table = format_table(summaries)
    assert "123.5 ms" in table
    assert "50.0%" in table


def test_run_chart_oracle_records_no_ocr_time(tmp_path: Path, monkeypatch):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image_path = tmp_path / "c1.jpg"
    cv2.imwrite(str(image_path), image)
    chart = _chart([_text_entry(0, "A", [[40, 88], [50, 88], [50, 98], [40, 98]])], image_path)
    record = axes._run_chart(chart, "oracle")
    assert record["ocr_ms"] is None
    assert "oracle_det_texts" not in record


def test_run_chart_oracle_det_uses_rec_model_and_times(tmp_path: Path, monkeypatch):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image_path = tmp_path / "c1.jpg"
    cv2.imwrite(str(image_path), image)
    chart = _chart([_text_entry(0, "A", [[40, 88], [50, 88], [50, 98], [40, 98]])], image_path)
    monkeypatch.setattr(axes, "_rec_model", _fake_rec_model("A", 0.7))
    monkeypatch.setattr(axes, "_cropper", pipeline_cropper())
    record = axes._run_chart(chart, "oracle-det")
    assert isinstance(record["ocr_ms"], float)
    assert record["oracle_det_texts"][0]["recognised"] == "A"
    assert record["oracle_det_texts"][0]["score"] == pytest.approx(0.7)


def test_render_rotated_crops_writes_pngs_and_report(tmp_path: Path, monkeypatch):
    # One chart with a 45° and a 90° annotated text.
    image = np.full((240, 240, 3), 255, dtype=np.uint8)
    image_path = tmp_path / "charts" / "c1.jpg"
    image_path.parent.mkdir(parents=True)
    cv2.imwrite(str(image_path), image)
    texts = [
        _text_entry(0, "diag", _rotated_polygon((120, 120), 100.0, 14.0, -45.0).tolist()),
        _text_entry(1, "vert", _rotated_polygon((60, 120), 100.0, 14.0, -90.0).tolist()),
        _text_entry(2, "flat", _rotated_polygon((120, 30), 60.0, 10.0, 0.0).tolist()),
    ]
    chart = _chart(texts, image_path)
    monkeypatch.setattr(axes, "load_charts", lambda data, split: [chart])
    out = tmp_path / "crops"
    report = axes.render_rotated_crops(
        tmp_path, out, per_angle=10, rec_model=_fake_rec_model("X", 0.5), cropper=pipeline_cropper()
    )
    assert report["count"] == 2  # the horizontal text is not sampled
    files = sorted(p.name for p in out.glob("*.png"))
    assert len(files) == 2
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["count"] == 2
    assert all(entry["crop_shape"][1] >= entry["crop_shape"][0] for entry in saved["entries"])


def test_cached_paddle_cache_misses_when_settings_change(tmp_path: Path, monkeypatch):
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    class FakeEngine:
        def __init__(self, **settings):
            self.settings = settings

        def predict(self, img):
            return [{"rec_texts": ["x"], "rec_scores": [1.0], "rec_boxes": [[0, 0, 1, 1]]}]

    monkeypatch.setattr(axes, "_REAL_PADDLE", FakeEngine)
    first = axes._CachedPaddle(tmp_path / "c", 1, lang="en")
    second = axes._CachedPaddle(tmp_path / "c", 1, lang="en", text_detection_model_dir="/m")
    first.predict(image)
    second.predict(image)
    first_again = axes._CachedPaddle(tmp_path / "c", 1, lang="en")
    first_again.predict(image)  # cache hit: no engine is built
    assert first_again.engine is None
    cached = list((tmp_path / "c").rglob("*.pkl"))
    assert len(cached) == 2  # the new model produced a cache miss, not a hit


def _annotation(stem: str) -> dict:
    polygon = {"x0": 0, "y0": 0, "x1": 10, "y1": 0, "x2": 10, "y2": 10, "x3": 0, "y3": 10}
    return {
        "source": "extracted",
        "chart-type": "line",
        "text": [{"id": 0, "text": "A", "role": "tick_label", "polygon": polygon}],
        "axes": {
            "x-axis": {"ticks": [{"id": 0, "tick_pt": {"x": 5, "y": 90}}]},
            "y-axis": {"ticks": [{"id": 0, "tick_pt": {"x": 0, "y": 90}}]},
        },
    }


def test_load_charts_exclude(tmp_path: Path):
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    for stem in ("aaa", "bbb"):
        (annotations / f"{stem}.json").write_text(json.dumps(_annotation(stem)), encoding="utf-8")
    assert len(axes.load_charts(tmp_path, "all")) == 2
    assert [c.stem for c in axes.load_charts(tmp_path, "all", exclude={"aaa"})] == ["bbb"]


def test_load_exclude_file_accepts_list_and_object(tmp_path: Path):
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(["aaa", "bbb"]), encoding="utf-8")
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps({"stems": ["ccc"]}), encoding="utf-8")
    assert axes.load_exclude_file(plain) == {"aaa", "bbb"}
    assert axes.load_exclude_file(obj) == {"ccc"}


def _bar_chart(points: list[dict]) -> Chart:
    return Chart(
        stem="bars",
        chart_type="vertical_bar",
        image_path=Path("bars.png"),
        labels=[],
        values=[],
        value_axis="y",
        text=[],
        plot_box=None,
        series=points,
    )


def _read(*bars: tuple[str, float]):
    bar_list = [ValueBar(label=label, value=value, pixel_x=0.0, pixel_top=0.0) for label, value in bars]
    return SimpleNamespace(value_bars=ValueBars(bars=bar_list))


def test_bars_are_scored_by_label_against_the_range_from_zero():
    chart = _bar_chart([{"x": "A", "y": 10.0}, {"x": "B", "y": 20.0}])

    scores = axes._bar_scores(chart, _read(("A", 11.0), ("B", 20.0)))

    assert scores["series_exact_x"] and scores["series_matched"] == 2
    assert scores["series_max_error"] == pytest.approx(0.05)  # 1 of the 0..20 range


def test_a_nan_truth_bar_is_matched_but_not_scored():
    chart = _bar_chart([{"x": "A", "y": 10.0}, {"x": "B", "y": float("nan")}])

    scores = axes._bar_scores(chart, _read(("A", 10.0), ("B", 3.0)))

    assert scores["series_exact_x"]
    assert scores["series_errors"] == [0.0]
    assert scores["series_ok_5"]


def test_line_charts_get_no_bar_scores():
    chart = _bar_chart([{"x": "A", "y": 1.0}])
    chart.chart_type = "line"

    assert axes._bar_scores(chart, _read(("A", 1.0))) == {}
