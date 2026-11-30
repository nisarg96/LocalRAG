"""Native folder/file chooser. The browser cannot give a real absolute path from its own picker, so the
server (this Mac) opens the macOS dialog and returns the chosen path. Fixed AppleScript only."""
from __future__ import annotations

import asyncio
import subprocess
from typing import Any

from fastapi import APIRouter, Query

from localrag.errors import AppError

router = APIRouter()

SCRIPTS = {
    "folder": 'POSIX path of (choose folder with prompt "Choose a folder to index in LocalRAG")',
    "file": 'POSIX path of (choose file with prompt "Choose a file to index in LocalRAG")',
}


def run_chooser(kind: str) -> str | None:
    proc = subprocess.run(["osascript", "-e", SCRIPTS[kind]], capture_output=True, text=True)
    if proc.returncode != 0:
        if "User canceled" in proc.stderr or "(-128)" in proc.stderr:
            return None
        raise AppError("PICKER_FAILED", 500, "could not open the file chooser")
    path = proc.stdout.strip()
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path or None


@router.post("/pick")
async def pick(kind: str = Query(pattern="^(folder|file)$")) -> dict[str, Any]:
    path = await asyncio.to_thread(run_chooser, kind)
    return {"path": path}
