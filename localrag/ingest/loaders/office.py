"""DOCX loader (python-docx): all paragraphs, then all table rows (tables are not interleaved in place)."""
from __future__ import annotations

import io

from localrag.ingest.loaders import LoadSkip, Segment


def load_docx(data: bytes) -> list[Segment]:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    if not text.strip():
        raise LoadSkip("no text in document")
    return [Segment(text=text)]
