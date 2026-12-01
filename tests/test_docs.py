from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOCS = ROOT / "docs"
FIXTURE = ROOT / "tests" / "fixtures" / "readme_v0_lines.txt"

# Heading (as it appears in the destination file) -> destination file.
MAPPING = {
    "## Features": "docs/index.md",
    "## Overview": "docs/index.md",
    "## Requirements": "docs/install.md",
    "## Run from source": "docs/install.md",
    "## The window": "docs/usage.md",
    "## Adding sources": "docs/usage.md",
    "## Feedback and training": "docs/training.md",
    "### Training": "docs/training.md",
    "## Web lookup": "docs/web-lookup.md",
    "## Token usage": "docs/usage.md",
    "## Data and reset": "docs/configuration.md",
    "## Configuration": "docs/configuration.md",
    "## Security model": "docs/security.md",
    "## Known limits": "docs/troubleshooting.md",
    "## Tests": "docs/development.md",
    "## Project layout": "docs/architecture.md",
    "## Measured memory": "docs/architecture.md",
    "## In-app agent": "docs/agents.md",
}

REQUIRED_COMMANDS = [
    "brew tap nisarg96/localrag",
    "brew trust --formula nisarg96/localrag/localrag",
    "brew install nisarg96/localrag/localrag",
    "localrag start",
    "localrag start --no-browser",
]


def _fenced_blocks(text: str) -> list[str]:
    return re.findall(r"```bash\n(.*?)```", text, re.S)


def _docs_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md")))


def _normalise(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^(- |\d+\. )", "", s)
    s = s.replace("(#web-lookup)", "(web-lookup.md)")
    s = s.replace("(#training)", "(training.md#training)")
    s = s.replace("docs/screenshots/", "screenshots/")
    return s


def test_readme_under_80_lines():
    assert len(README.read_text(encoding="utf-8").splitlines()) < 80


def test_readme_has_required_parts():
    text = README.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0].startswith("# ")
    assert any("Agents: read [docs/llms.txt]" in line for line in lines[:10])
    assert "![" not in text
    for keyword in ["local RAG", "private document chat", "offline", "Apple Silicon", "MLX", "Homebrew"]:
        assert keyword in text, keyword
    blocks = [block.strip() for block in _fenced_blocks(text)]
    for command in REQUIRED_COMMANDS:
        assert command in blocks, command


def test_every_fenced_block_has_one_command():
    for block in _fenced_blocks(README.read_text(encoding="utf-8")):
        lines = [line for line in block.splitlines() if line.strip()]
        assert len(lines) == 1, block


def test_moved_sections_exist_in_docs():
    for heading, rel in MAPPING.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert heading in text, f"{heading} missing from {rel}"


def test_readme_facts_preserved():
    docs = _docs_text()
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        normalised = _normalise(line)
        assert normalised in docs, normalised


def test_llms_txt_format():
    text = (DOCS / "llms.txt").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "# LocalRAG"
    assert any(line.startswith("> ") for line in lines)
    assert "## Docs" in lines
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if "://" in target:
            continue
        assert (DOCS / target.split("#", 1)[0]).resolve().exists(), target


def test_docs_links_resolve():
    for path in [README, *sorted(DOCS.glob("*.md"))]:
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("#"):
                continue
            file_part = target.split("#", 1)[0]
            if file_part.endswith((".md", ".png")):
                assert (path.parent / file_part).resolve().exists(), f"{path.name} -> {target}"
