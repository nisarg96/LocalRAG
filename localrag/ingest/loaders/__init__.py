"""Loader registry. Each loader turns file bytes into Segments; the pipeline chunks them.

Loaders take bytes (not paths) so archive members use the same code. They raise LoadSkip for
expected, per-document skips (binary, encrypted, empty, OCR unavailable). Any other exception
marks the document as an error without failing the job.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass
from pathlib import Path

CODE_EXT = {
    ".py", ".swift", ".m", ".mm", ".h", ".c", ".cc", ".cpp", ".hpp", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".kt", ".go", ".rs", ".rb", ".php", ".cs", ".sh", ".sql", ".scala", ".r", ".lua",
}
TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".log", ".toml", ".ini", ".cfg"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

LOADERS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".html": "html", ".htm": "html",
    ".csv": "csv", ".tsv": "csv",
    ".xlsx": "xlsx",
    ".json": "structured", ".jsonl": "structured", ".yaml": "structured", ".yml": "structured",
    **{e: "image" for e in IMAGE_EXT},
    ".heic": "heic", ".heif": "heic",
    ".doc": "legacy", ".rtf": "legacy", ".odt": "legacy",
    **{e: "text" for e in CODE_EXT | TEXT_EXT},
}


@dataclass
class Segment:
    text: str
    kind: str = "prose"          # prose | code | table
    page: int | None = None
    line_start: int | None = None
    row_start: int | None = None
    row_end: int | None = None
    sheet: str | None = None
    ocr: bool = False


@dataclass
class LoadOptions:
    ocr_enabled: bool = True
    min_page_chars: int = 20
    table_rows: int = 25
    max_rows: int = 50000


class LoadSkip(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def supported(ext: str) -> bool:
    return ext in LOADERS


def load_segments(name: str, data: bytes, opts: LoadOptions) -> tuple[list[Segment], str]:
    ext = Path(name).suffix.lower()
    kind = LOADERS.get(ext)
    if kind is None:
        raise LoadSkip("unsupported file type")
    if kind == "pdf":
        from localrag.ingest.loaders.pdf import load_pdf
        return load_pdf(data, opts), "pdf"
    if kind == "docx":
        from localrag.ingest.loaders.office import load_docx
        return load_docx(data), "docx"
    if kind == "html":
        from localrag.ingest.loaders.html import load_html
        return load_html(data), "html"
    if kind == "csv":
        from localrag.ingest.loaders.tabular import load_csv
        return load_csv(data, opts, delimiter="\t" if ext == ".tsv" else ","), "csv"
    if kind == "xlsx":
        from localrag.ingest.loaders.tabular import load_xlsx
        return load_xlsx(data, opts), "xlsx"
    if kind == "structured":
        from localrag.ingest.loaders.jsonish import load_structured
        return load_structured(ext, data), ext[1:]
    if kind == "image":
        from localrag.ingest.loaders.image import load_image
        return load_image(data, opts), "image"
    if kind == "heic":
        from localrag.ingest.loaders.macos import load_heic
        return load_heic(data, opts), "heic"
    if kind == "legacy":
        from localrag.ingest.loaders.macos import load_legacy
        return load_legacy(data, ext), "textutil"
    from localrag.ingest.loaders.text import load_text
    return load_text(data, is_code=ext in CODE_EXT), "text"


def decode_text(data: bytes) -> str:
    """UTF-8 first, then charset detection. Binary content is rejected."""
    for bom, enc in ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
                     (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
        if data.startswith(bom):          # UTF-32 first: its LE BOM starts with the UTF-16 LE BOM
            try:
                text = data.decode(enc)
            except UnicodeDecodeError:
                raise LoadSkip("undecodable text")
            if "\x00" in text[:4096]:
                raise LoadSkip("binary file")
            return text
    if b"\x00" in data[:8192]:
        raise LoadSkip("binary file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

        best = from_bytes(data).best()
        if best is None:
            raise LoadSkip("undecodable text")
        return str(best)
