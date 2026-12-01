"""Static checks for the download-progress web module, CSS and their static serving."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
JS_PATH = ROOT / "web" / "js" / "download-progress.js"
CSS_PATH = ROOT / "web" / "css" / "progress.css"


def _js() -> str:
    return JS_PATH.read_text(encoding="utf-8")


def test_no_html_injection_sinks():
    src = _js()
    assert not re.search(r"\.innerHTML\s*=", src)
    assert not re.search(r"\.outerHTML\s*=", src)
    assert "insertAdjacentHTML" not in src
    assert "document.write" not in src
    assert not re.search(r"\+=\s*.*innerHTML", src)
    assert "innerHTML" not in src


def test_uses_text_content_and_aria():
    src = _js()
    for token in (
        "textContent",
        "role",
        "progressbar",
        "aria-valuenow",
        "aria-valuetext",
        "aria-live",
        'removeAttribute("aria-valuenow")',
    ):
        assert token in src, token


def test_polling_contract():
    src = _js()
    assert "POLL_ACTIVE_MS = 1000" in src
    assert "POLL_IDLE_MS = 5000" in src
    assert "document.hidden" in src
    assert "visibilitychange" in src


def test_exports_present():
    src = _js()
    for name in (
        "initDownloadProgress",
        "renderProgress",
        "nextDelay",
        "formatBytes",
        "statusText",
    ):
        assert re.search(rf"export\s+(function|const)\s+{name}\b", src), name


def test_endpoint_paths():
    src = _js()
    assert "/models/progress" in src
    assert "/models/progress/retry" in src


def test_css_reduced_motion_and_tokens():
    css = CSS_PATH.read_text(encoding="utf-8")
    assert "prefers-reduced-motion" in css
    assert ":root" not in css


def test_static_serves_new_assets(client):
    for path in ("/static/js/download-progress.js", "/static/css/progress.css"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("cache-control") == "no-cache", path


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_pure_functions_in_node():
    script = f"""
import {{ nextDelay, formatBytes, statusText }} from {json.dumps(JS_PATH.as_uri())};
const err = statusText({{ state: "error", error: "disk full", percent: null, message: "" }});
const out = {{
  downloading: nextDelay({{ state: "downloading" }}, false),
  ready: nextDelay({{ state: "ready" }}, false),
  error: nextDelay({{ state: "error" }}, false),
  hiddenDownloading: nextDelay({{ state: "downloading" }}, true),
  zero: formatBytes(0),
  gb: formatBytes(1740000000),
  errStart: err.startsWith("Model download failed: "),
}};
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["downloading"] == 1000
    assert out["ready"] == 5000
    assert out["error"] == 5000
    assert out["hiddenDownloading"] is None
    assert out["zero"] == "0 B"
    assert out["gb"] == "1.74 GB"
    assert out["errStart"] is True
