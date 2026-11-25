"""HTTP server of the hand-labelling tool (console script ``label-text``).

Stdlib-only HTTP layer (``http.server.ThreadingHTTPServer``); OpenCV is used only to
read image pixels for sizes and the tighten endpoint. Usage::

    uv run label-text --queue train_data/text_labels/queue_train.json

serves http://127.0.0.1:8765. Endpoints:

- ``GET /`` -> ``static/index.html``; ``GET /static/<file>`` -> static assets.
- ``GET /api/queue`` -> the queue, progress (done/skipped/unsure per source) and the
  resume index (the first chart whose status is not done/skipped/unsure).
- ``GET /api/chart?index=N`` -> queue entry, prefill (or saved) boxes, image size, context.
- ``GET /api/image?index=N`` -> image bytes.
- ``GET /api/guidelines`` -> the guideline version and text.
- ``POST /api/save`` -> body is the full per-chart JSON, written atomically to
  ``charts/<source>/<name>.json`` under the label root.
- ``POST /api/tighten`` -> ``{"index", "points"}`` -> tightened points.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from sci_fi_parser.labelling.guidelines import GUIDELINE_VERSION, guidelines_payload
from sci_fi_parser.labelling.prefill import OcrFn, atomic_write_json, prefill_entry
from sci_fi_parser.labelling.tighten import tighten_box

STATIC_DIR = Path(__file__).resolve().parent / "static"
FINISHED_STATUSES = {"done", "skipped", "unsure"}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


class LabellingState:
    """Queue, paths and caches shared by the request handlers."""

    def __init__(self, queue_path: str | Path, root: str | Path = ".", ocr_fn: OcrFn | None = None):
        self.queue_path = Path(queue_path)
        self.label_root = self.queue_path.parent
        self.root = Path(root)
        self.queue = json.loads(self.queue_path.read_text(encoding="utf-8"))
        self.ocr_fn = ocr_fn
        self.lock = threading.Lock()

    def resolve(self, path: str) -> Path:
        """Resolve an entry path against the root (absolute paths pass through)."""

        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.root / candidate

    def chart_label_path(self, chart_id: str) -> Path:
        source, name = chart_id.split("/", 1)
        return self.label_root / "charts" / source / f"{name}.json"

    def load_label(self, chart_id: str) -> dict | None:
        path = self.chart_label_path(chart_id)
        if not path.exists():
            return None
        try:
            return dict(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            return None

    def chart_entry(self, index: int) -> dict:
        charts = self.queue["charts"]
        if not 0 <= index < len(charts):
            raise IndexError(f"queue index {index} out of range (0..{len(charts) - 1})")
        return dict(charts[index])

    def status_of(self, entry: dict) -> str:
        label = self.load_label(entry["chart_id"])
        return str(label.get("status", "todo")) if label else "todo"

    def progress(self) -> dict:
        """Per-source status counts, median seconds per chart and the resume index."""

        per_source: dict[str, dict] = {}
        resume_index = len(self.queue["charts"])
        for index, entry in enumerate(self.queue["charts"]):
            source = str(entry.get("source", "unknown"))
            status = self.status_of(entry)
            stats = per_source.setdefault(
                source, {"todo": 0, "done": 0, "skipped": 0, "unsure": 0, "seconds": []}
            )
            stats[status] = stats.get(status, 0) + 1
            label = self.load_label(entry["chart_id"])
            if label and isinstance(label.get("seconds_spent"), (int, float)):
                stats["seconds"].append(float(label["seconds_spent"]))
            if status not in FINISHED_STATUSES and index < resume_index:
                resume_index = index
        progress = {}
        for source, stats in per_source.items():
            seconds = stats.pop("seconds")
            progress[source] = {
                "todo": stats["todo"],
                "done": stats["done"],
                "skipped": stats["skipped"],
                "unsure": stats["unsure"],
                "median_seconds": statistics.median(seconds) if seconds else None,
            }
        return {"progress": progress, "resume_index": resume_index}


def make_handler(state: LabellingState) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class bound to ``state``."""

    class LabellingHandler(BaseHTTPRequestHandler):
        server_version = "label-text/1.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass  # keep the console clean while labelling

        # -- response helpers -------------------------------------------------

        def _send_json(self, obj: object, status: int = 200) -> None:
            self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json", status)

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._send_json({"error": message}, status)

        # -- routing ----------------------------------------------------------

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/":
                    return self._serve_static("index.html")
                if parsed.path.startswith("/static/"):
                    return self._serve_static(parsed.path[len("/static/") :])
                if parsed.path == "/api/queue":
                    return self._api_queue()
                if parsed.path == "/api/chart":
                    return self._api_chart(parse_qs(parsed.query))
                if parsed.path == "/api/image":
                    return self._api_image(parse_qs(parsed.query))
                if parsed.path == "/api/guidelines":
                    return self._send_json(guidelines_payload())
                return self._error(404, f"unknown path {parsed.path}")
            except IndexError as exc:
                return self._error(400, str(exc))
            except (FileNotFoundError, ValueError) as exc:
                return self._error(404, str(exc))
            except Exception as exc:  # pragma: no cover - defensive
                return self._error(500, f"{type(exc).__name__}: {exc}")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    return self._error(400, "request body is not valid JSON")
                if parsed.path == "/api/save":
                    return self._api_save(body)
                if parsed.path == "/api/tighten":
                    return self._api_tighten(body)
                return self._error(404, f"unknown path {parsed.path}")
            except IndexError as exc:
                return self._error(400, str(exc))
            except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
                return self._error(400, str(exc))
            except Exception as exc:  # pragma: no cover - defensive
                return self._error(500, f"{type(exc).__name__}: {exc}")

        # -- endpoints --------------------------------------------------------

        def _serve_static(self, name: str) -> None:
            target = (STATIC_DIR / name).resolve()
            if target != STATIC_DIR and STATIC_DIR not in target.parents:
                return self._error(403, "path outside static dir")
            if not target.is_file():
                return self._error(404, f"no such static file: {name}")
            fallback = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            content_type = CONTENT_TYPES.get(target.suffix, fallback)
            self._send_bytes(target.read_bytes(), content_type)

        def _api_queue(self) -> None:
            self._send_json(
                {
                    "version": state.queue.get("version", 1),
                    "charts": state.queue["charts"],
                    "guideline_version": GUIDELINE_VERSION,
                    **state.progress(),
                }
            )

        def _api_chart(self, query: dict) -> None:
            index = int(query["index"][0])
            entry = state.chart_entry(index)
            label = state.load_label(entry["chart_id"])
            if label is not None:
                boxes = label.get("boxes", [])
                status = str(label.get("status", "todo"))
                seconds_spent = float(label.get("seconds_spent", 0.0))
            else:
                boxes = prefill_entry(entry, state.label_root, state.root, ocr_fn=state.ocr_fn)
                status = "todo"
                seconds_spent = 0.0
            image_path = state.resolve(entry["image"])
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"image not readable: {image_path}")
            height, width = image.shape[:2]
            self._send_json(
                {
                    "index": index,
                    "chart_id": entry["chart_id"],
                    "entry": entry,
                    "context": entry.get("context", {}),
                    "status": status,
                    "seconds_spent": seconds_spent,
                    "guideline_version": GUIDELINE_VERSION,
                    "width": int(width),
                    "height": int(height),
                    "boxes": boxes,
                }
            )

        def _api_image(self, query: dict) -> None:
            index = int(query["index"][0])
            entry = state.chart_entry(index)
            image_path = state.resolve(entry["image"])
            if not image_path.is_file():
                raise FileNotFoundError(f"no such image: {image_path}")
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            self._send_bytes(image_path.read_bytes(), content_type)

        def _api_save(self, body: dict) -> None:
            chart_id = body.get("chart_id")
            if not isinstance(chart_id, str) or "/" not in chart_id:
                raise ValueError("body must carry a 'chart_id' of the form <source>/<name>")
            with state.lock:
                path = state.chart_label_path(chart_id)
                atomic_write_json(path, body)
            self._send_json({"ok": True, "path": str(path), "status": body.get("status")})

        def _api_tighten(self, body: dict) -> None:
            index = int(body["index"])
            points = body["points"]
            entry = state.chart_entry(index)
            image = cv2.imread(str(state.resolve(entry["image"])))
            if image is None:
                raise FileNotFoundError(f"image not readable: {state.resolve(entry['image'])}")
            self._send_json({"points": tighten_box(image, points)})

    return LabellingHandler


def create_server(
    queue_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    root: str | Path = ".",
    ocr_fn: OcrFn | None = None,
) -> ThreadingHTTPServer:
    """Create the labelling HTTP server (not yet serving).

    Tests can bind port 0 for an ephemeral port and reach the queue state through
    ``server.labelling_state``.
    """

    state = LabellingState(queue_path, root=root, ocr_fn=ocr_fn)
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    httpd.labelling_state = state  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="label-text", description="Hand-labelling tool for chart text boxes."
    )
    parser.add_argument(
        "--queue", required=True, help="queue file, e.g. train_data/text_labels/queue_train.json"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--root", default=".", help="root that relative image/data paths in the queue resolve against"
    )
    args = parser.parse_args(argv)

    httpd = create_server(args.queue, host=args.host, port=args.port, root=args.root)
    state = httpd.labelling_state  # type: ignore[attr-defined]
    url = f"http://{args.host}:{httpd.server_address[1]}"
    resume = state.progress()["resume_index"]
    print(f"labelling {len(state.queue['charts'])} charts from {args.queue}")
    print(f"resuming at chart {resume} (first not done/skipped/unsure)")
    print(f"serving on {url} — Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
