"""Image loader: OCR the whole image."""
from __future__ import annotations

from localrag.ingest.loaders import LoadOptions, LoadSkip, Segment
from localrag.ingest.loaders.ocr import ocr_bytes


def load_image(data: bytes, opts: LoadOptions) -> list[Segment]:
    if not opts.ocr_enabled:
        raise LoadSkip("OCR disabled")
    text = ocr_bytes(data).strip()
    if not text:
        raise LoadSkip("no text recognized in image")
    return [Segment(text=text, ocr=True)]
