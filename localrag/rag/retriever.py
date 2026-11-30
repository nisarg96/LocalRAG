"""Hybrid retrieval: sqlite-vec KNN + FTS5 keyword search, merged with reciprocal rank fusion."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np
import sqlite_vec


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    source_id: int
    uri: str
    rel_path: str
    text: str
    page: int | None
    line_start: int | None
    line_end: int | None
    score: float
    row_start: int | None = None
    row_end: int | None = None
    sheet: str | None = None
    ocr: bool = False

    @property
    def label(self) -> str:
        parts = [self.rel_path]
        if self.sheet:
            parts.append(f"sheet {self.sheet}")
        if self.page:
            parts.append(f"p. {self.page}")
        if self.line_start:
            parts.append(f"lines {self.line_start}-{self.line_end}")
        if self.row_start:
            parts.append(f"rows {self.row_start}-{self.row_end}")
        if self.ocr:
            parts.append("OCR")
        return ", ".join(parts)


def fts_query(text: str) -> str | None:
    tokens = re.findall(r"\w+", text)[:32]
    if not tokens:
        return None
    # Quote each token so FTS5 operators in user text cannot break the query.
    return " OR ".join(f'"{t}"' for t in tokens)


def search(
    conn: sqlite3.Connection,
    qvec: np.ndarray | None,
    query: str,
    *,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    source_ids: list[int] | None = None,
) -> list[Hit]:
    scores: dict[int, float] = {}
    # With a source filter, rank only the chunks of those sources. Filtering after a global top-k would
    # return nothing for a small source.
    scope = ""
    scope_args: list = []
    if source_ids:
        marks = ",".join("?" * len(source_ids))
        scope = f"chunk_id IN (SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.source_id IN ({marks}))"
        scope_args = list(source_ids)

    if qvec is not None:
        blob = sqlite_vec.serialize_float32([float(x) for x in qvec])
        if source_ids:
            rows = conn.execute(
                "SELECT v.chunk_id FROM chunks_vec v WHERE " + scope.replace("chunk_id IN", "v.chunk_id IN") +
                " ORDER BY vec_distance_cosine(v.embedding, ?) LIMIT ?",
                (*scope_args, blob, candidate_k),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT chunk_id FROM chunks_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (blob, candidate_k),
            ).fetchall()
        for rank, row in enumerate(rows):
            scores[row[0]] = scores.get(row[0], 0.0) + 1.0 / (rrf_k + rank + 1)

    fq = fts_query(query)
    if fq:
        fts_scope = (" AND chunks_fts.rowid IN (SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id "
                     f"WHERE d.source_id IN ({','.join('?' * len(source_ids))}))") if source_ids else ""
        try:
            rows = conn.execute(
                "SELECT chunks_fts.rowid FROM chunks_fts WHERE chunks_fts MATCH ?" + fts_scope +
                " ORDER BY rank LIMIT ?",
                (fq, *(source_ids or []), candidate_k),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        for rank, row in enumerate(rows):
            scores[row[0]] = scores.get(row[0], 0.0) + 1.0 / (rrf_k + rank + 1)

    hits: list[Hit] = []
    for cid in sorted(scores, key=lambda k: -scores[k]):
        row = conn.execute(
            "SELECT c.id, c.text, c.doc_id, c.page, c.line_start, c.line_end, c.row_start, c.row_end, "
            "c.sheet, c.ocr, d.source_id, d.uri, d.rel_path FROM chunks c JOIN documents d ON d.id = c.doc_id "
            "WHERE c.id = ?",
            (cid,),
        ).fetchone()
        if row is None:
            continue
        if source_ids and row["source_id"] not in source_ids:
            continue
        hits.append(
            Hit(
                chunk_id=row["id"], doc_id=row["doc_id"], source_id=row["source_id"],
                uri=row["uri"], rel_path=row["rel_path"], text=row["text"],
                page=row["page"], line_start=row["line_start"], line_end=row["line_end"],
                row_start=row["row_start"], row_end=row["row_end"], sheet=row["sheet"], ocr=bool(row["ocr"]),
                score=round(scores[cid], 6),
            )
        )
        if len(hits) >= top_k:
            break
    return hits
