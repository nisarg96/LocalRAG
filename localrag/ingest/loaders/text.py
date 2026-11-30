"""Plain text and source code loader."""
from __future__ import annotations

from localrag.ingest.loaders import LoadSkip, Segment, decode_text


def load_text(data: bytes, *, is_code: bool) -> list[Segment]:
    text = decode_text(data)
    if not text.strip():
        raise LoadSkip("empty file")
    return [Segment(text=text, line_start=1, kind="code" if is_code else "prose")]
