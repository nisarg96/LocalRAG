"""Formats that need macOS helpers: legacy Word/RTF/ODT (textutil) and HEIC images (sips -> PNG).
Both helpers need a file on disk, so the bytes are written to a temporary file under data/tmp and removed."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from localrag.ingest.loaders import LoadOptions, LoadSkip, Segment
from localrag.ingest.loaders.ocr import ocr_bytes

TMP_DIR = Path(__file__).resolve().parents[3] / "data" / "tmp"


def _tmp_file(data: bytes, suffix: str) -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=TMP_DIR, suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return Path(name)


def load_legacy(data: bytes, suffix: str) -> list[Segment]:
    path = _tmp_file(data, suffix)
    try:
        out = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(path)],
                             capture_output=True, timeout=120)
        if out.returncode != 0:
            raise LoadSkip("textutil could not read this file")
        text = out.stdout.decode("utf-8", errors="replace").strip()
    finally:
        path.unlink(missing_ok=True)
    if not text:
        raise LoadSkip("no text in document")
    return [Segment(text=text)]


def load_heic(data: bytes, opts: LoadOptions) -> list[Segment]:
    if not opts.ocr_enabled:
        raise LoadSkip("OCR disabled")
    src = _tmp_file(data, ".heic")
    dst = src.with_suffix(".png")
    try:
        out = subprocess.run(["sips", "-s", "format", "png", str(src), "--out", str(dst)],
                             capture_output=True, timeout=120)
        if out.returncode != 0 or not dst.exists():
            raise LoadSkip("sips could not convert this HEIC image")
        text = ocr_bytes(dst.read_bytes()).strip()
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
    if not text:
        raise LoadSkip("no text recognized in image")
    return [Segment(text=text, ocr=True)]
