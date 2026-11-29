from __future__ import annotations

from pathlib import Path

from sci_fi_parser.benchmark import funds
from sci_fi_parser.object_detection.models import OcrOutput


def test_ocr_cache_dir_is_ocr_by_default(tmp_path: Path):
    funds._det_model_dir = None
    assert funds._ocr_cache_dir(tmp_path) == tmp_path / "ocr"


def test_ocr_cache_dir_is_per_model_and_never_ocr(tmp_path: Path):
    funds._det_model_dir = Path("/models/chart_det_pilot")
    assert funds._ocr_cache_dir(tmp_path) == tmp_path / "ocr_chart_det_pilot"
    funds._det_model_dir = None


def test_ocr_cache_dir_keys_on_unclip_ratio_and_rec_model(tmp_path: Path):
    try:
        funds._det_model_dir = Path("/models/chart_det_n300auto")
        funds._det_unclip_ratio = 2.4
        funds._rec_model_dir = Path("/models/chart_rec_tuned")
        assert funds._ocr_cache_dir(tmp_path) == tmp_path / "ocr_chart_det_n300auto_u2.4_chart_rec_tuned"
        funds._rec_model_dir = None
        assert funds._ocr_cache_dir(tmp_path) == tmp_path / "ocr_chart_det_n300auto_u2.4"
        funds._det_model_dir = None
        assert funds._ocr_cache_dir(tmp_path) == tmp_path / "ocr_stock_u2.4"
    finally:
        funds._det_model_dir = None
        funds._det_unclip_ratio = None
        funds._rec_model_dir = None


class _FakeEngine:
    def __init__(self):
        self.images = []

    def read_image(self, image):
        self.images.append(image)

    def run_ocr(self):
        return OcrOutput(tokens=[])


def test_ocr_writes_to_model_cache_and_leaves_ocr_alone(tmp_path: Path, monkeypatch):
    import numpy as np

    stock = tmp_path / "ocr"
    stock.mkdir()
    sentinel = stock / "keep.json"
    sentinel.write_text("{}", encoding="utf-8")
    engine = _FakeEngine()
    monkeypatch.setattr(funds, "_det_model_dir", Path("/models/chart_det_n001"))
    monkeypatch.setattr(funds, "_engine", engine)
    try:
        output = funds._ocr(tmp_path, "img.jpg", np.zeros((4, 4, 3), dtype=np.uint8))
        assert output.tokens == []
        assert (tmp_path / "ocr_chart_det_n001" / "img.jpg.json").exists()
        assert list(stock.iterdir()) == [sentinel]  # the stock cache was not touched
        funds._ocr(tmp_path, "img.jpg", np.zeros((4, 4, 3), dtype=np.uint8))
        assert len(engine.images) == 1  # second call was a cache hit
    finally:
        monkeypatch.setattr(funds, "_det_model_dir", None)
