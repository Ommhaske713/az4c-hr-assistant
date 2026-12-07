"""Lightweight local web server for the Tarangini Softworks HR Policy Assistant UI.

Run:
    .venv/bin/python app.py
Then open http://localhost:8000 in your browser.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time

from assistant import answer
from assistant.chunker import chunk_by_heading
from assistant.qa import load_handbook

ROOT = Path(__file__).resolve().parent
UI_FILE = ROOT / "ui" / "index.html"


def _load_dotenv() -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class AssistantHandler(BaseHTTPRequestHandler):
    """Serves the single-page UI and the /api/ask JSON endpoint."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path == "/api/health":
            self._send_json(200, {"ok": True})
            return
        if self.path == "/api/chapters":
            chunks = chunk_by_heading(load_handbook())
            active = [c for c in chunks if not c.is_superseded]
            superseded = [c for c in chunks if c.is_superseded]
            chapters: list[str] = []
            for c in active:
                if c.chapter and c.chapter not in chapters:
                    chapters.append(c.chapter)
            self._send_json(
                200,
                {
                    "chapters": chapters,
                    "active_sections": len(active),
                    "excluded_sections": len(superseded),
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            question = str(data.get("question") or "").strip()
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON payload"})
            return

        if not question:
            self._send_json(400, {"error": "Question cannot be empty"})
            return

        started = time.perf_counter()
        try:
            result = answer(question)
        except Exception as exc:  # pragma: no cover - surfaced cleanly in UI
            self._send_json(500, {"error": str(exc)})
            return
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        self._send_json(200, {**result, "latency_ms": elapsed_ms})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def main() -> None:
    _load_dotenv()
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), AssistantHandler)
    print(f"HR Policy Assistant UI running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
