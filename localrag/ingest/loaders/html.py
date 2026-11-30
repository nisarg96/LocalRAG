"""HTML loader: visible text only (scripts, styles and templates removed)."""
from __future__ import annotations

from localrag.ingest.loaders import LoadSkip, Segment


def load_html(data: bytes) -> list[Segment]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    if not text:
        raise LoadSkip("no visible text")
    return [Segment(text=text)]
