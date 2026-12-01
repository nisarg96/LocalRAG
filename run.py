#!/usr/bin/env python3
"""Bootstrap launcher. Standard library only (runs on any Python 3.9+).

Ensures `uv` is available, syncs the pinned environment, then hands off to
`python -m localrag` inside that environment.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ensure_uv() -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    print("uv not found; installing it into the user site (one time)...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "uv"])
    except (OSError, subprocess.CalledProcessError):
        # e.g. an externally managed Python (PEP 668) refuses --user installs.
        uv = None
    else:
        uv = shutil.which("uv")
    if not uv:
        sys.exit("Could not install uv. Install it manually: https://docs.astral.sh/uv/")
    return uv


def main() -> None:
    uv = ensure_uv()
    subprocess.check_call([uv, "sync", "--frozen"] if (ROOT / "uv.lock").exists() else [uv, "sync"], cwd=ROOT)
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Large model downloads stalled at 0 bytes with the Xet transfer backend; the plain HTTP backend completes.
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    os.chdir(ROOT)
    os.execvpe(uv, [uv, "run", "--no-sync", "python", "-m", "localrag", *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
