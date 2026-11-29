"""Minimal dependency-free HTTP server for the integration dashboard.

Uses only the Python standard library plus the pandas/scikit-learn/joblib
already installed for the existing Random Forest module.
"""

import argparse
import json
import mimetypes
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import orchestrator, preservation, service
from .config import STATIC_DIR

MAX_BODY_BYTES = 1024 * 1024


class IntegrationHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FraudIntegration/1.0"

    # ---------- response helpers ----------

    def _send_bytes(self, payload: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, payload, status: int = 200) -> None:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        self._send_bytes(text.encode("utf-8"), "application/json; charset=utf-8", status)

    def _send_error(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status=status)

    def _static(self, relative: str) -> None:
        name = Path(relative).name
        if not name:
            self._send_error("Static file not found", status=404)
            return
        target = (STATIC_DIR / name).resolve()
        static_root = STATIC_DIR.resolve()
        if static_root not in target.parents or not target.is_file():
            self._send_error("Static file not found", status=404)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        self._send_bytes(target.read_bytes(), content_type)

    # ---------- routing ----------

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        try:
            if path == "/":
                self._static("index.html")
            elif path.startswith("/static/"):
                self._static(path[len("/static/") :])
            elif path == "/api/health":
                self._send_json({"status": "ok"})
            elif path == "/api/summary":
                self._send_json(service.build_summary())
            elif path == "/api/orchestrator/status":
                self._send_json(orchestrator.build_status())
            elif path == "/api/preservation":
                self._send_json(preservation.check())
            elif path == "/api/rf/fields":
                self._send_json(service.rf_fields())
            elif path == "/api/nlp/rows":
                self._send_json(
                    service.nlp_rows(
                        search=query.get("search", ""),
                        split=query.get("split"),
                        label=query.get("label"),
                        limit=query.get("limit"),
                        offset=query.get("offset"),
                    )
                )
            elif path == "/api/cnn/rows":
                self._send_json(
                    service.cnn_rows(
                        search=query.get("search", ""),
                        damage=query.get("damage"),
                        exact=query.get("exact"),
                        limit=query.get("limit"),
                        offset=query.get("offset"),
                    )
                )
            else:
                self._send_error("Not found", status=404)
        except Exception as exc:
            traceback.print_exc()
            self._send_error(f"Server error: {exc}", status=500)

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path != "/api/rf/predict":
            self._send_error("Not found", status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_error("Invalid request body size", status=400)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self._send_json(service.rf_predict(payload))
        except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_error(f"Invalid request: {exc}", status=400)
        except Exception as exc:
            traceback.print_exc()
            self._send_error(f"Server error: {exc}", status=500)

    def log_message(self, fmt: str, *args) -> None:
        super().log_message(fmt, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Insurance fraud integration dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), IntegrationHandler)
    print(f"Dashboard ready: http://{args.host}:{args.port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
