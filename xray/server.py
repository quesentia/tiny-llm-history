"""Lightweight local web server for the interactive Model X-Ray Debugger UI.

Zero extra dependencies (stdlib http.server + PyTorch). Opens a clean browser
debugger where you can step through MiniDeepSeekFlash layer-by-layer and inspect
every tensor shape, attention matrix, Engram lookup, MoE router, and prediction.

Usage:
    uv run python xray/server.py
    uv run python xray/server.py --port 8765 --open
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

from xray.tracer import DEFAULT_CKPT, DEFAULT_TOK, ModelXRayEngine

INDEX_HTML = Path(__file__).parent / "index.html"


def make_handler(engine: ModelXRayEngine):
    class XRayHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = INDEX_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/status":
                self._send_json(engine.status())
                return
            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            if self.path == "/api/trace":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    prompt = str(req.get("prompt", "Once upon a time"))
                    mode = str(req.get("mode", "trained"))
                    temperature = float(req.get("temperature", 0.0))
                    trace_data = engine.trace(prompt=prompt, mode=mode, temperature=temperature)
                    self._send_json(trace_data)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return
            self.send_error(404, "Not found")

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # Keep terminal output tidy during live class demos
            pass

    return XRayHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the interactive Model X-Ray Debugger UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--tok-path", type=Path, default=DEFAULT_TOK)
    parser.add_argument("--open", action="store_true", help="Automatically open the UI in your default browser")
    args = parser.parse_args()

    print("Loading Model X-Ray Engine (Glass-Box + Trained MiniDeepSeekFlash)...")
    engine = ModelXRayEngine(ckpt_path=args.ckpt, tok_path=args.tok_path)
    st = engine.status()
    print(f"  Trained Era 4 loaded : {'YES' if st['has_trained'] else 'NO (Glass-Box mode only)'}")
    url = f"http://{args.host}:{args.port}"
    print(f"\nModel X-Ray Debugger live at: {url}")
    print("Press Ctrl+C to stop.\n")

    if args.open:
        webbrowser.open(url)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped Model X-Ray server.")


if __name__ == "__main__":
    main()
