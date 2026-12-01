"""Code search for the agent: hybrid index search when the project is indexed, otherwise a text scan.

Implements contracts.CodeSearch. Every path returned is checked against the Workspace sandbox.
"""
from __future__ import annotations

import ast
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from localrag import db
from localrag.agent.sandbox import SandboxError, Workspace, is_binary
from localrag.agent.tools import _truncate
from localrag.rag import retriever

LEXICAL_EXTS: frozenset[str] = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".md", ".yaml", ".yml", ".toml", ".json",
    ".sql", ".sh", ".txt", ".cfg", ".ini",
})
JS_EXTS: frozenset[str] = frozenset({".js", ".ts", ".tsx", ".jsx"})
MAX_FILE_BYTES = 300_000
MAX_SCAN_FILES = 2000
WINDOW_LINES = 40
PREVIEW_LINES = 4
MAX_TOKENS = 16
SYMBOL_KINDS = ("any", "function", "class", "variable")


class CodeSearcher:  # implements contracts.CodeSearch
    def __init__(self, workspace: Workspace, *, db_path: Path | None = None,
                 embed_query: Callable[[str], Any] | None = None,
                 top_k_default: int = 8, candidate_k: int = 30, rrf_k: int = 60):
        self.workspace = workspace
        self.db_path = db_path
        self.embed_query = embed_query
        self.top_k_default = top_k_default
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def source_ids(self) -> list[int]:
        """Ids of enabled, ready sources whose real path is the workspace root or inside it."""
        if self.db_path is None:
            return []
        conn = db.connect(self.db_path)  # thread-local and shared: never closed here
        rows = conn.execute("SELECT id, path FROM sources WHERE enabled = 1 AND state = 'ready'").fetchall()
        ids: list[int] = []
        for row in rows:
            real = Path(os.path.realpath(row["path"]))
            if real == self.workspace.root or self.workspace.root in real.parents:
                ids.append(row["id"])
        return ids

    def search_code(self, query: str, top_k: int = 8) -> str:
        top_k = top_k or self.top_k_default
        ids = self.source_ids()
        if ids:
            return self._hybrid(query, top_k, ids)
        return self._lexical(query, top_k)

    # ----- indexed search -----

    def _hybrid(self, query: str, top_k: int, ids: list[int]) -> str:
        qvec = self.embed_query(query) if self.embed_query else None
        conn = db.connect(self.db_path)  # thread-local and shared: never closed here
        hits = retriever.search(conn, qvec, query, top_k=top_k * 2, candidate_k=self.candidate_k,
                                rrf_k=self.rrf_k, source_ids=ids)
        sources = {r["id"]: r for r in conn.execute("SELECT id, path, kind FROM sources").fetchall()}
        blocks: list[str] = []
        for hit in hits:
            parent = conn.execute("SELECT parent_id FROM documents WHERE id = ?", (hit.doc_id,)).fetchone()
            if parent is None or parent["parent_id"] is not None:
                continue  # archive members are not searched directly
            source = sources.get(hit.source_id)
            if source is None:
                continue
            base = Path(source["path"])
            path = Path(os.path.realpath(base if source["kind"] == "file" else base / hit.rel_path))
            if not self.workspace.allows(path):
                continue
            rel = self.workspace.rel(path)
            blocks.append(_format_block(rel, hit.line_start or 1, hit.line_end or hit.line_start or 1,
                                        hit.score, hit.text))
            if len(blocks) >= top_k:
                break
        if not blocks:
            return "[hybrid index]\nno matches"
        return _truncate("[hybrid index]\n" + "\n".join(blocks))

    # ----- text scan fallback -----

    def _lexical(self, query: str, top_k: int) -> str:
        tokens = re.findall(r"\w+", query.lower())[:MAX_TOKENS]
        header = "[text scan; the project is not indexed]"
        if not tokens:
            return f"{header}\nno matches"
        wanted = Counter(tokens)
        best: list[tuple[int, str, int, int, list[str]]] = []
        scanned = 0
        for path in self.workspace.walk_files(self.workspace.root):
            if scanned >= MAX_SCAN_FILES:
                break
            if path.suffix.lower() not in LEXICAL_EXTS or not self.workspace.allows(path):
                continue
            text = _read_text(path)
            if text is None:
                continue
            scanned += 1
            lines = text.splitlines()
            file_score = 0
            file_best: tuple[int, int, int] | None = None  # score, start, end (1-based, inclusive)
            for start in range(0, max(len(lines), 1), WINDOW_LINES):
                window = lines[start:start + WINDOW_LINES]
                score = _window_score(window, wanted)
                if score <= 0:
                    continue
                file_score += score
                if file_best is None or score > file_best[0]:
                    file_best = (score, start + 1, start + len(window))
            if file_best is not None:
                score, first, last = file_best
                snippet = lines[first - 1:first - 1 + PREVIEW_LINES]
                best.append((file_score, self.workspace.rel(path), first, last, snippet))
        if not best:
            return f"{header}\nno matches"
        best.sort(key=lambda item: (-item[0], item[1]))
        blocks = [_format_block(rel, first, last, float(score), "\n".join(snippet))
                  for score, rel, first, last, snippet in best[:top_k]]
        return _truncate(header + "\n" + "\n".join(blocks))

    # ----- symbols -----

    def find_symbol(self, name: str, kind: str = "any", path: str = ".") -> str:
        if kind not in SYMBOL_KINDS:
            return f"kind must be one of {', '.join(SYMBOL_KINDS)}"
        try:
            start = self.workspace.resolve(path or ".")
        except SandboxError as exc:  # the message is safe to show to the model
            return str(exc)
        if start.is_file():
            files: list[Path] = [start]
        else:
            files = list(self.workspace.walk_files(start))
        lines_out: list[str] = []
        scanned = 0
        for file in files:
            if scanned >= MAX_SCAN_FILES:
                break
            if file.suffix.lower() not in LEXICAL_EXTS or not self.workspace.allows(file):
                continue
            text = _read_text(file)
            if text is None:
                continue
            scanned += 1
            rel = self.workspace.rel(file)
            if file.suffix.lower() == ".py":
                found = _python_symbols(text, name)
            elif file.suffix.lower() in JS_EXTS:
                found = _js_symbols(text, name)
            else:
                continue
            for lineno, sym_kind, qualified, signature in found:
                if kind != "any" and sym_kind != kind:
                    continue
                lines_out.append(f"{rel}:{lineno}: {sym_kind} {qualified}\n    {signature}")
        if not lines_out:
            return f"no symbol named {name}"
        return _truncate("\n".join(lines_out))


# ----- helpers -----

def _format_block(rel: str, start: int, end: int, score: float, text: str) -> str:
    preview = "\n".join("    " + line for line in text.splitlines()[:PREVIEW_LINES])
    return f"{rel}:{start}-{end} (score {score:.3f})\n{preview}"


def _read_text(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if is_binary(data):
        return None
    return data.decode("utf-8", errors="replace")


def _window_score(window: list[str], wanted: Counter) -> int:
    counts = Counter(re.findall(r"\w+", "\n".join(window).lower()))
    return sum(counts[tok] * n for tok, n in wanted.items())


def _python_symbols(text: str, name: str) -> list[tuple[int, str, str, str]]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    lines = text.splitlines()

    def sig(lineno: int) -> str:
        return lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""

    found: list[tuple[int, str, str, str]] = []

    def visit(body: list[ast.stmt], prefix: str, in_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == name:
                    found.append((node.lineno, "function", prefix + node.name, sig(node.lineno)))
            elif isinstance(node, ast.ClassDef):
                if node.name == name:
                    found.append((node.lineno, "class", prefix + node.name, sig(node.lineno)))
                visit(node.body, prefix + node.name + ".", True)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        found.append((node.lineno, "variable", prefix + name, sig(node.lineno)))

    visit(tree.body, "", False)
    return found


_JS_KIND = {"function": "function", "class": "class", "const": "variable", "let": "variable", "var": "variable"}


def _js_symbols(text: str, name: str) -> list[tuple[int, str, str, str]]:
    pattern = re.compile(r"^\s*(export\s+)?(default\s+)?(async\s+)?(function\*?|class|const|let|var)\s+"
                         + re.escape(name) + r"\b")
    found: list[tuple[int, str, str, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = pattern.match(line)
        if match:
            keyword = match.group(4).rstrip("*")
            found.append((lineno, _JS_KIND.get(keyword, "function"), name, line.strip()))
    return found
