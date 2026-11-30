"""PDF loader (PyMuPDF). Pages with little or no text layer are rendered and OCR'd when OCR is enabled."""
from __future__ import annotations

from localrag.ingest.loaders import LoadOptions, LoadSkip, Segment
from localrag.ingest.loaders.ocr import ocr_bytes


def load_pdf(data: bytes, opts: LoadOptions) -> list[Segment]:
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        if doc.needs_pass:
            raise LoadSkip("encrypted PDF")
        segments: list[Segment] = []
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if len(text) >= opts.min_page_chars or not opts.ocr_enabled:
                if text:
                    segments.append(Segment(text=text, page=number))
                continue
            try:
                scanned = ocr_bytes(page.get_pixmap(dpi=200).tobytes("png")).strip()
            except LoadSkip:
                scanned = ""
            best = scanned if len(scanned) > len(text) else text
            if best:
                segments.append(Segment(text=best, page=number, ocr=best is scanned))
        if not segments:
            raise LoadSkip("no text found (scanned pages and OCR found nothing)")
        return segments
    finally:
        doc.close()
