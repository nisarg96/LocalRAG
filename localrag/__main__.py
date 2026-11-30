"""Entry point: `python -m localrag`. Starts the server on loopback and opens the browser."""
from __future__ import annotations

import argparse
import logging
import socket
import threading
import time
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler

import uvicorn

from localrag.api.app import create_app
from localrag.config import DATA_DIR, load_settings
from localrag.offline import apply_offline_env
from localrag.security import new_token


def _setup_logging() -> None:
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])


def _pick_port(preferred: int, host: str) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port in {preferred}..{preferred + 19}")


def _open_when_ready(url: str, health: str, token: str) -> None:
    for _ in range(100):
        try:
            req = urllib.request.Request(health, headers={"X-LocalRAG-Token": token})
            with urllib.request.urlopen(req, timeout=1):
                webbrowser.open(url)
                return
        except Exception:  # noqa: BLE001
            time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser(prog="localrag")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    _setup_logging()
    settings = load_settings()
    # Must run before any huggingface_hub import (it reads HF_HUB_OFFLINE once).
    if apply_offline_env(settings.data_dir, settings.model.id, settings.embedding.id):
        print("Offline mode: models already cached; no network access.")
    host = settings.server.host
    port = _pick_port(args.port or settings.server.port, host)
    settings.server.port = port
    token = new_token()
    app = create_app(settings, token)

    url = f"http://{host}:{port}/#t={token}"
    if settings.server.open_browser and not args.no_browser:
        threading.Thread(
            target=_open_when_ready, args=(url, f"http://{host}:{port}/api/health", token), daemon=True
        ).start()
    print(f"LocalRAG running at {url}")
    uvicorn.run(app, host=host, port=port, workers=1, reload=False, access_log=False, log_level="info")


if __name__ == "__main__":
    main()
