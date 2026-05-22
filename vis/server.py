"""CCD shots viewer web server.

Usage:
    python server.py
    python server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from stack_utils import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_RAW_DATA_ROOT,
    bundle_info,
    list_configs,
    list_datasets,
    load_bundle,
    load_config_display,
    resolve_dataset_dir,
    shot_png,
    summary_png,
)

VIS_DIR = Path(__file__).resolve().parent
STATIC_DIR = VIS_DIR / "static"


class DatasetCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, object] = {}

    def get(self, raw_root: Path, name: str):
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None:
                return cached
        bundle = load_bundle(resolve_dataset_dir(raw_root, name))
        with self._lock:
            self._cache[name] = bundle
        return bundle


CACHE = DatasetCache()


def _json_response(handler: BaseHTTPRequestHandler, payload: object, *, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _bytes_response(handler: BaseHTTPRequestHandler, body: bytes, *, content_type: str) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    handler.wfile.write(body)


def _error(handler: BaseHTTPRequestHandler, message: str, *, status: int = 400) -> None:
    _json_response(handler, {"error": message}, status=status)


class ViewerHandler(BaseHTTPRequestHandler):
    raw_root: Path = DEFAULT_RAW_DATA_ROOT
    config_dir: Path = DEFAULT_CONFIG_DIR
    default_config: str = ""

    def log_message(self, fmt: str, *args) -> None:
        print(f"[viewer] {self.address_string()} {fmt % args}", flush=True)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
                return
            if path == "/api/datasets":
                _json_response(self, {"datasets": list_datasets(self.raw_root)})
                return
            if path == "/api/configs":
                configs = list_configs(self.config_dir)
                _json_response(
                    self,
                    {
                        "configs": configs,
                        "default": self.default_config or (configs[0]["name"] if configs else ""),
                    },
                )
                return
            if path.startswith("/api/dataset/"):
                self._handle_dataset(path, query)
                return
            _error(self, "not found", status=404)
        except FileNotFoundError as exc:
            _error(self, str(exc), status=404)
        except (ValueError, IndexError) as exc:
            _error(self, str(exc), status=400)
        except Exception as exc:
            _error(self, f"{type(exc).__name__}: {exc}", status=500)

    def _config_name(self, query: dict) -> str:
        name = (query.get("config") or [""])[0].strip()
        if name:
            return name
        if self.default_config:
            return self.default_config
        configs = list_configs(self.config_dir)
        if not configs:
            raise FileNotFoundError("no config json found")
        return configs[0]["name"]

    def _serve_static(self, rel: str) -> None:
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            _error(self, "invalid static path", status=400)
            return
        file_path = (STATIC_DIR / rel_path).resolve()
        if not str(file_path).startswith(str(STATIC_DIR.resolve())):
            _error(self, "invalid static path", status=400)
            return
        if not file_path.is_file():
            raise FileNotFoundError(f"missing static file: {rel}")
        content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        _bytes_response(self, file_path.read_bytes(), content_type=content_type)

    def _handle_dataset(self, path: str, query: dict) -> None:
        parts = [p for p in path.split("/") if p]
        if len(parts) < 4 or parts[0] != "api" or parts[1] != "dataset":
            _error(self, "invalid dataset path", status=400)
            return

        name = parts[2]
        action = parts[3]
        config_name = self._config_name(query)
        display = load_config_display(self.config_dir, config_name)
        bundle = CACHE.get(self.raw_root, name)

        if action == "info":
            _json_response(self, bundle_info(bundle, display))
            return

        if action == "shot" and len(parts) >= 5:
            shot_part = parts[4][:-4] if parts[4].endswith(".png") else parts[4]
            body = shot_png(bundle, int(shot_part), display)
            _bytes_response(self, body, content_type="image/png")
            return

        if action == "summary" and len(parts) >= 5:
            kind = parts[4][:-4] if parts[4].endswith(".png") else parts[4]
            body = summary_png(bundle, kind, display)
            _bytes_response(self, body, content_type="image/png")
            return

        _error(self, "invalid dataset endpoint", status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="CCD shots viewer web server")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_RAW_DATA_ROOT)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--default-config", default="", help="default config json name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    raw_root = args.data_root.resolve()
    config_dir = args.config_dir.resolve()
    if not raw_root.is_dir():
        raise SystemExit(f"data root not found: {raw_root}")
    if not config_dir.is_dir():
        raise SystemExit(f"config dir not found: {config_dir}")

    ViewerHandler.raw_root = raw_root
    ViewerHandler.config_dir = config_dir
    ViewerHandler.default_config = args.default_config

    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"CCD viewer running at {url}", flush=True)
    print(f"raw_data: {raw_root}", flush=True)
    print(f"config:   {config_dir}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
