"""Tests for the label-text HTTP server, against an ephemeral port and a tmp queue."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from sci_fi_parser.labelling.server import create_server
from sci_fi_parser.object_detection.models import OcrBox, OcrOutput, OcrToken


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_image(path: Path, with_text: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((48, 64, 3), 255, np.uint8)
    if with_text:
        cv2.putText(image, "Jan", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_8)
    cv2.imwrite(str(path), image)


def _get(base: str, path: str) -> tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as res:
            return res.status, res.read(), res.headers.get("Content-Type", "")
    except urllib.error.HTTPError as err:
        return err.code, err.read(), err.headers.get("Content-Type", "")


def _get_json(base: str, path: str) -> tuple[int, dict]:
    status, body, _ = _get(base, path)
    return status, json.loads(body)


def _post(base: str, path: str, obj: object) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + path,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


@pytest.fixture
def server(tmp_path: Path):
    """A labelling server on an ephemeral port with a two-chart tmp queue."""

    _write_image(tmp_path / "images" / "f1.jpg", with_text=True)
    _write_image(tmp_path / "images" / "b1.jpg")
    _write_json(
        tmp_path / "mf" / "f1" / "ocr" / "f1.jpg.json",
        {
            "schema_version": "ocr-token-v1",
            "tokens": [
                {
                    "token_id": "ocr-0",
                    "original_text": "Jan",
                    "normalized_text": "Jan",
                    "confidence": 0.99,
                    "box": {"left": 10.0, "top": 22.0, "right": 34.0, "bottom": 34.0},
                    "polygon": None,
                }
            ],
        },
    )
    _write_json(
        tmp_path / "ann" / "b1.json",
        {
            "text": [
                {
                    "id": 0,
                    "polygon": {"x0": 0, "x1": 20, "x2": 20, "x3": 0, "y0": 0, "y1": 0, "y2": 10, "y3": 10},
                    "text": "Feb",
                    "role": "tick_label",
                }
            ]
        },
    )
    queue = {
        "version": 1,
        "charts": [
            {
                "chart_id": "funds/f1.jpg",
                "source": "funds",
                "name": "f1.jpg",
                "image": "images/f1.jpg",
                "data_dir": "mf/f1",
                "tier": "A",
                "context": {"self_check": "series_verified false"},
            },
            {
                "chart_id": "benetech/b1",
                "source": "benetech",
                "name": "b1",
                "image": "images/b1.jpg",
                "annotation": "ann/b1.json",
                "tier": "B",
                "split": "dev",
                "context": {"missed_ticks": ["Feb"]},
            },
        ],
    }
    queue_path = tmp_path / "text_labels" / "queue_train.json"
    _write_json(queue_path, queue)

    ocr_calls: list[str] = []

    def fake_ocr(image_path: str) -> OcrOutput:
        ocr_calls.append(image_path)
        return OcrOutput(
            tokens=[
                # IoU 1 with the annotation: not a suggestion.
                OcrToken(
                    token_id="o0",
                    original_text="dup",
                    normalized_text="dup",
                    confidence=0.9,
                    box=OcrBox(left=0, top=0, right=20, bottom=10),
                ),
                # Disjoint: an "ocr" suggestion.
                OcrToken(
                    token_id="o1",
                    original_text="extra",
                    normalized_text="extra",
                    confidence=0.9,
                    box=OcrBox(left=40, top=30, right=60, bottom=40),
                ),
            ]
        )

    httpd = create_server(queue_path, host="127.0.0.1", port=0, root=tmp_path)
    httpd.labelling_state.ocr_fn = fake_ocr  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield httpd, base, tmp_path, ocr_calls
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def test_index_and_static_files(server) -> None:
    _, base, _, _ = server
    status, body, content_type = _get(base, "/")
    assert status == 200
    assert "text/html" in content_type
    assert b"<canvas" in body
    for name in ("app.js", "style.css"):
        status, body, _ = _get(base, f"/static/{name}")
        assert status == 200 and body
    status, _, _ = _get(base, "/static/../server.py")
    assert status in (403, 404)
    status, _, _ = _get(base, "/nope")
    assert status == 404


def test_queue_endpoint_reports_progress_and_resume(server) -> None:
    _, base, _, _ = server
    status, data = _get_json(base, "/api/queue")
    assert status == 200
    assert data["version"] == 1
    assert data["guideline_version"] == 1
    assert [c["chart_id"] for c in data["charts"]] == ["funds/f1.jpg", "benetech/b1"]
    assert data["resume_index"] == 0
    expected = {"todo": 1, "done": 0, "skipped": 0, "unsure": 0, "median_seconds": None}
    assert data["progress"]["funds"] == expected
    assert data["progress"]["benetech"]["todo"] == 1


def test_chart_endpoint_prefills_funds_from_ocr_cache(server) -> None:
    _, base, _, _ = server
    status, data = _get_json(base, "/api/chart?index=0")
    assert status == 200
    assert data["chart_id"] == "funds/f1.jpg"
    assert (data["width"], data["height"]) == (64, 48)
    assert data["status"] == "todo"
    assert data["context"] == {"self_check": "series_verified false"}
    assert len(data["boxes"]) == 1
    box = data["boxes"][0]
    assert box["points"] == [[10.0, 22.0], [34.0, 22.0], [34.0, 34.0], [10.0, 34.0]]
    assert box["text"] == "Jan" and box["origin"] == "ocr"


def test_chart_endpoint_prefills_benetech_with_suggestions(server) -> None:
    _, base, tmp_path, ocr_calls = server
    status, data = _get_json(base, "/api/chart?index=1")
    assert status == 200
    origins = [(b["origin"], b["text"]) for b in data["boxes"]]
    assert origins == [("benetech", "Feb"), ("ocr", "extra")]
    assert ocr_calls == [str(tmp_path / "images" / "b1.jpg")]
    # The prefill and the OCR run are cached under the label root.
    assert (tmp_path / "text_labels" / "prefill" / "benetech" / "b1.json").exists()
    assert (tmp_path / "text_labels" / "prefill_ocr" / "b1.json").exists()


def test_image_endpoint_serves_bytes(server) -> None:
    _, base, tmp_path, _ = server
    status, body, content_type = _get(base, "/api/image?index=0")
    assert status == 200
    assert "image/jpeg" in content_type
    assert body == (tmp_path / "images" / "f1.jpg").read_bytes()


def _label_body(chart_id: str, image: str, status: str, boxes: list) -> dict:
    return {
        "chart_id": chart_id,
        "image": image,
        "width": 64,
        "height": 48,
        "status": status,
        "guideline_version": 1,
        "seconds_spent": 12.5,
        "updated": "2026-11-19T12:00:00+00:00",
        "boxes": boxes,
    }


def test_save_writes_atomically_and_updates_progress(server) -> None:
    httpd, base, tmp_path, _ = server
    body = _label_body(
        "funds/f1.jpg",
        "images/f1.jpg",
        "done",
        [
            {
                "points": [[1, 2], [3, 2], [3, 4], [1, 4]],
                "text": "Jan", "ignore": False, "origin": "ocr", "edited": True,
            }
        ],
    )
    status, response = _post(base, "/api/save", body)
    assert status == 200 and response["ok"] is True
    path = tmp_path / "text_labels" / "charts" / "funds" / "f1.jpg.json"
    assert json.loads(path.read_text(encoding="utf-8")) == body
    # Atomic write: no temporary files are left behind.
    assert list(path.parent.iterdir()) == [path]
    status, data = _get_json(base, "/api/queue")
    assert data["progress"]["funds"]["done"] == 1
    assert data["progress"]["funds"]["median_seconds"] == 12.5
    assert data["resume_index"] == 1  # first chart finished, resume at the second
    status, data = _get_json(base, "/api/chart?index=0")
    assert data["status"] == "done"
    assert data["boxes"] == body["boxes"]
    assert data["seconds_spent"] == 12.5
    # Finish the queue: resume index moves past the end.
    _post(base, "/api/save", _label_body("benetech/b1", "images/b1.jpg", "skipped", []))
    _, data = _get_json(base, "/api/queue")
    assert data["progress"]["benetech"]["skipped"] == 1
    assert data["resume_index"] == 2


def test_save_requires_chart_id(server) -> None:
    _, base, _, _ = server
    status, response = _post(base, "/api/save", {"status": "done"})
    assert status == 400
    assert "chart_id" in response["error"]


def test_tighten_endpoint(server) -> None:
    _, base, tmp_path, _ = server
    image = cv2.imread(str(tmp_path / "images" / "f1.jpg"), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(image < 128)
    box = np.array(
        [
            [xs.min(), ys.min()],
            [xs.max() + 1, ys.min()],
            [xs.max() + 1, ys.max() + 1],
            [xs.min(), ys.max() + 1],
        ]
    )
    grown = box + np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]])
    status, response = _post(base, "/api/tighten", {"index": 0, "points": grown.tolist()})
    assert status == 200
    out = np.asarray(response["points"])
    expected = box + np.array([[-1, -1], [2, -1], [2, 2], [-1, 2]])
    assert np.abs(out - expected).max() <= 1.0


def test_bad_requests(server) -> None:
    _, base, _, _ = server
    assert _get_json(base, "/api/chart?index=99")[0] == 400
    assert _get_json(base, "/api/image?index=99")[0] == 400
    assert _post(base, "/api/tighten", {"index": 99, "points": [[0, 0], [1, 0], [1, 1], [0, 1]]})[0] == 400
    assert _post(base, "/api/save", {"chart_id": "funds/f1.jpg"})[0] == 200  # minimal body still saves
    assert _get_json(base, "/api/unknown")[0] == 404


def test_guidelines_endpoint(server) -> None:
    _, base, _, _ = server
    status, data = _get_json(base, "/api/guidelines")
    assert status == 200
    assert data["version"] == 1
    assert "One box per text line" in data["text"]
    assert len([line for line in data["text"].splitlines() if line.strip()]) == 7
