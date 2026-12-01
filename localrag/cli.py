"""Command-line entry point: `localrag`. Stdlib only, so `--version` stays light."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import MutableMapping
from pathlib import Path

from localrag import __version__

_INFO_FLAGS = ("--version", "-V", "-h", "--help")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localrag",
        description="Private, offline document chat. Run `localrag start` (or just `localrag`) to start the server.",
    )
    parser.add_argument("--version", "-V", action="store_true", help="print the version and exit")
    sub = parser.add_subparsers(dest="command")
    start = sub.add_parser("start", help="start the server (default)")
    start.add_argument("--no-browser", action="store_true", help="do not open the browser")
    start.add_argument("--port", type=int, default=None, help="preferred port (the next free one is used)")
    return parser


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_data_dir(root: Path | None = None) -> Path | None:
    """Homebrew installs (under .../Cellar/) keep data outside the keg; a source checkout keeps ROOT/data."""
    if root is None:
        root = package_root()
    if "/Cellar/" in str(root):
        return Path.home() / "Library" / "Application Support" / "LocalRAG"
    return None


def prepare_env(environ: MutableMapping[str, str] = os.environ, root: Path | None = None) -> None:
    environ.setdefault("HF_HUB_DISABLE_XET", "1")
    environ.setdefault("PYTHONUNBUFFERED", "1")
    data_dir = default_data_dir(root)
    if data_dir is not None:
        environ.setdefault("LOCALRAG_DATA_DIR", str(data_dir))


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in _INFO_FLAGS):
        argv.insert(0, "start")

    args = build_parser().parse_args(argv)
    if args.version:
        print(f"localrag {__version__}")
        return 0

    prepare_env()
    import localrag.__main__ as server

    server.serve(no_browser=args.no_browser, port=args.port)
    return 0
