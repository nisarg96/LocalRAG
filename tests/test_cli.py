from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import localrag
from localrag import cli

REPO = Path(__file__).resolve().parents[1]


def test_version_flag(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == "localrag 0.1.0\n"
    assert cli.main(["-V"]) == 0
    assert capsys.readouterr().out == "localrag 0.1.0\n"


def test_version_matches_pyproject():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == localrag.__version__


def test_pyproject_console_script():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["localrag"] == "localrag.cli:main"


def test_version_is_light_and_writes_nothing(tmp_path):
    never = tmp_path / "never"
    env = dict(os.environ, LOCALRAG_DATA_DIR=str(never))
    code = (
        "import sys; from localrag import cli; cli.main(['--version']); "
        "print(sorted(m for m in ('fastapi','huggingface_hub','mlx','localrag.config') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env, cwd=REPO, timeout=60
    )
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "localrag 0.1.0"
    assert lines[-1] == "[]"
    assert not never.exists()


def test_python_m_version():
    out = subprocess.run(
        [sys.executable, "-m", "localrag", "--version"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
        timeout=120,
    )
    assert out.returncode == 0
    assert out.stdout.strip() == "localrag 0.1.0"


def test_start_flags_parse():
    args = cli.build_parser().parse_args(["start", "--no-browser", "--port", "9000"])
    assert args.command == "start"
    assert args.no_browser is True
    assert args.port == 9000


def test_bare_and_legacy_mean_start(monkeypatch):
    import localrag.__main__ as server

    calls: list[tuple[bool, int | None]] = []
    monkeypatch.setattr(server, "serve", lambda no_browser=False, port=None: calls.append((no_browser, port)))
    monkeypatch.setattr(cli, "prepare_env", lambda *a, **k: None)

    assert cli.main([]) == 0
    assert cli.main(["--no-browser"]) == 0
    assert cli.main(["start", "--port", "9001"]) == 0
    assert calls == [(False, None), (True, None), (False, 9001)]


def test_prepare_env_defaults(monkeypatch):
    cellar_root = Path("/opt/homebrew/Cellar/localrag/0.1.0/libexec")
    env: dict[str, str] = {}
    cli.prepare_env(env, root=cellar_root)
    assert env["HF_HUB_DISABLE_XET"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["LOCALRAG_DATA_DIR"].endswith(os.path.join("Library", "Application Support", "LocalRAG"))

    checkout: dict[str, str] = {}
    cli.prepare_env(checkout, root=Path("/Users/dev/src/LocalRAG"))
    assert "LOCALRAG_DATA_DIR" not in checkout

    kept = {"HF_HUB_DISABLE_XET": "0"}
    cli.prepare_env(kept, root=Path("/Users/dev/src/LocalRAG"))
    assert kept["HF_HUB_DISABLE_XET"] == "0"
