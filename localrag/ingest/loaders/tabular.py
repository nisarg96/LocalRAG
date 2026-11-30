"""CSV/TSV and XLSX loaders. Rows are grouped; every group keeps the header and its source row numbers."""
from __future__ import annotations

import csv
import io

from localrag.ingest.loaders import LoadOptions, LoadSkip, Segment, decode_text


def _group(header: list[str], rows, opts: LoadOptions, sheet: str | None) -> list[Segment]:
    segments: list[Segment] = []
    chunk: list[tuple[int, list[str]]] = []
    columns = " | ".join(header)

    def flush() -> None:
        if not chunk:
            return
        lines = [f"Columns: {columns}"] + [f"row {n}: {' | '.join(vals)}" for n, vals in chunk]
        segments.append(Segment(text="\n".join(lines), kind="table", row_start=chunk[0][0],
                                row_end=chunk[-1][0], sheet=sheet))
        chunk.clear()

    for number, row in enumerate(rows, start=1):
        if number > opts.max_rows:
            break
        values = ["" if v is None else str(v).strip() for v in row]
        if not any(values):
            continue
        chunk.append((number, values))
        if len(chunk) >= opts.table_rows:
            flush()
    flush()
    return segments


def load_csv(data: bytes, opts: LoadOptions, *, delimiter: str = ",") -> list[Segment]:
    text = decode_text(data)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = next(reader, None)
    if not header or not any(h.strip() for h in header):
        raise LoadSkip("no header row")
    header = [h.strip() for h in header]
    segments = _group(header, reader, opts, sheet=None)
    if not segments:
        raise LoadSkip("no data rows")
    return segments


def load_xlsx(data: bytes, opts: LoadOptions) -> list[Segment]:
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        segments: list[Segment] = []
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            header = next(rows, None)
            if not header or not any(h not in (None, "") for h in header):
                continue
            head = ["" if h is None else str(h).strip() for h in header]
            segments.extend(_group(head, rows, opts, sheet=ws.title))
        if not segments:
            raise LoadSkip("no data rows in any sheet")
        return segments
    finally:
        wb.close()
