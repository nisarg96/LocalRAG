from __future__ import annotations

import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "release.sh"

FIXTURE_FORMULA = """class Localrag < Formula
  desc "Fixture formula"
  homepage "https://github.com/nisarg96/LocalRAG"
  url "https://example.invalid/old.tar.gz"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "MIT"
end
"""


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=100,
    )


def test_script_syntax():
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_check_rejects_wrong_version():
    result = _run("check", "9.9.9", "--allow-dirty")
    assert result.returncode != 0
    assert "version mismatch" in result.stderr
    assert "9.9.9" in result.stderr


def test_formula_rewrite(tmp_path: Path):
    formula = tmp_path / "localrag.rb"
    formula.write_text(FIXTURE_FORMULA, encoding="utf-8")
    sha = "a" * 64

    result = _run("formula", "0.1.0", sha, str(formula))

    assert result.returncode == 0, result.stderr
    text = formula.read_text(encoding="utf-8")
    assert (
        '  url "https://github.com/nisarg96/LocalRAG/archive/refs/tags/v0.1.0.tar.gz"'
        in text.splitlines()
    )
    assert f'  sha256 "{sha}"' in text.splitlines()
    assert "example.invalid" not in text
    assert "0000000000" not in text


def test_local_tarball_layout(tmp_path: Path):
    result = _run("local-tarball", "0.1.0", str(tmp_path))

    assert result.returncode == 0, result.stderr
    tarball = tmp_path / "localrag-0.1.0.tar.gz"
    assert tarball.is_file()
    with tarfile.open(tarball, "r:gz") as tar:
        names = tar.getnames()
    assert names[0].startswith("localrag-0.1.0")
    assert "localrag-0.1.0/web/index.html" in names
    assert "localrag-0.1.0/uv.lock" in names
    assert not any(n == "localrag-0.1.0/.venv" or n.startswith("localrag-0.1.0/.venv/") for n in names)
    assert not any(n == "localrag-0.1.0/data" or n.startswith("localrag-0.1.0/data/") for n in names)
    assert not any("__pycache__" in n for n in names)


def test_no_outward_commands():
    text = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("git push", "git tag", "gh ", "git commit"):
        assert not re.search(re.escape(forbidden), text), forbidden
