"""Text chunking. Sizes are token estimates (about 4 chars per token) for the default model."""
from __future__ import annotations

import re
from dataclasses import dataclass

CHARS_PER_TOKEN = 4
_UNITS = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Conservative token estimate. Prose is about 4 chars per token; symbol-heavy code is about one token per symbol."""
    if not text:
        return 1
    by_chars = (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN
    return max(by_chars, len(_UNITS.findall(text)), 1)


@dataclass
class Piece:
    text: str
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    row_start: int | None = None
    row_end: int | None = None
    sheet: str | None = None
    ocr: bool = False
    tokens: int | None = None   # estimate_tokens(text) when already computed by the chunker


def split_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split prose into windows of about max_tokens, preferring whitespace breaks."""
    if overlap_tokens >= max_tokens:
        raise ValueError(f"overlap_tokens ({overlap_tokens}) must be smaller than chunk_tokens ({max_tokens})")
    text = text.strip()
    if not text:
        return []
    if estimate_tokens(text) <= max_tokens:
        return [text]
    overlap_c = overlap_tokens * CHARS_PER_TOKEN
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_tokens * CHARS_PER_TOKEN, len(text))
        # Shrink until the window fits the estimate (symbol-heavy text counts more than 4 chars per token).
        while end - start > 1 and estimate_tokens(text[start:end]) > max_tokens:
            end = start + (end - start) * 3 // 4
        if end < len(text):
            lo = start + (end - start) // 2
            cut = max(text.rfind("\n", lo, end), text.rfind(" ", lo, end))
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            out.append(chunk)
        if end >= len(text):
            break
        # Overlap never exceeds half the window: a window shrunk by dense symbols (or cut early at whitespace)
        # would otherwise advance by one character per chunk and multiply the chunk count.
        start = max(end - overlap_c, start + (end - start) // 2, start + 1)
    return out


def window_lines(lines: list[str], size: int, overlap: int) -> list[Piece]:
    """Line windows for source code. Line numbers are 1-based and inclusive."""
    if overlap >= size:
        raise ValueError(f"code_overlap ({overlap}) must be smaller than code_lines ({size})")
    out: list[Piece] = []
    total = len(lines)
    step = max(1, size - overlap)
    i = 0
    while i < total:
        j = min(i + size, total)
        body = "\n".join(lines[i:j])
        if body.strip():
            out.append(Piece(text=body, line_start=i + 1, line_end=j))
        if j >= total:
            break
        i += step
    return out
