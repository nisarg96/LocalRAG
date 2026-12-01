from __future__ import annotations

from localrag import db
from localrag.agent.sandbox import Workspace
from localrag.agent.search import CodeSearcher


def _project(tmp_path_factory, files: dict[str, str]):
    root = tmp_path_factory.mktemp("searchproj")
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_lexical_search_ranks_matching_file(tmp_path_factory):
    root = _project(tmp_path_factory, {
        "a.py": "def unrelated():\n    return 1\n",
        "b.py": "def load_config(path):\n    config = read(path)\n    return config\n\nconfig = load_config('x')\n",
        "c.txt": "nothing to see here\n",
    })
    out = CodeSearcher(Workspace(root)).search_code("load config path")
    assert out.startswith("[text scan; the project is not indexed]")
    first_hit = out.splitlines()[1]
    assert first_hit.startswith("b.py:1-")


def test_lexical_search_skips_secrets_and_data(tmp_path_factory):
    root = _project(tmp_path_factory, {
        ".env": "API_KEY=needle needle needle\n",
        "data/notes.txt": "needle needle\n",
        "bin.txt": "needle\x00needle\n",
        "ok.txt": "a single needle here\n",
    })
    out = CodeSearcher(Workspace(root)).search_code("needle")
    assert "ok.txt" in out
    assert ".env" not in out
    assert "data/notes.txt" not in out
    assert "bin.txt" not in out


def _index_project(settings, root):
    conn = db.connect(settings.db_path)
    cur = conn.execute("INSERT INTO sources(path, kind, created_at, state) VALUES (?, 'dir', 'now', 'ready')",
                       (str(root),))
    source_id = cur.lastrowid
    return conn, source_id


def test_hybrid_used_when_project_is_indexed_source(tmp_path_factory, settings):
    root = _project(tmp_path_factory, {"src/app.py": "def handler():\n    return 'alpha beta'\n"})
    conn, source_id = _index_project(settings, root)
    doc = conn.execute(
        "INSERT INTO documents(source_id, uri, rel_path, status, pipeline_version) "
        "VALUES (?, 'file:src/app.py', 'src/app.py', 'indexed', 1)", (source_id,)).lastrowid
    conn.execute(
        "INSERT INTO chunks(doc_id, ord, text, token_count, content_hash, line_start, line_end) "
        "VALUES (?, 0, 'def handler(): return alpha beta', 5, 'h', 1, 2)", (doc,))
    conn.commit()

    searcher = CodeSearcher(Workspace(root), db_path=settings.db_path, embed_query=None)
    out = searcher.search_code("alpha beta")
    assert out.startswith("[hybrid index]")
    assert "src/app.py:1-2" in out


def test_hybrid_hits_outside_workspace_filtered(tmp_path_factory, settings):
    root = _project(tmp_path_factory, {"keep.txt": "x\n"})
    (root / ".env").write_text("SECRET=zebra\n", encoding="utf-8")
    conn, source_id = _index_project(settings, root)
    for rel in (".env", "keep.txt"):
        doc = conn.execute(
            "INSERT INTO documents(source_id, uri, rel_path, status, pipeline_version) "
            "VALUES (?, ?, ?, 'indexed', 1)", (source_id, f"file:{rel}", rel)).lastrowid
        conn.execute(
            "INSERT INTO chunks(doc_id, ord, text, token_count, content_hash, line_start, line_end) "
            "VALUES (?, 0, 'zebra stripes', 2, ?, 1, 1)", (doc, rel))
    conn.commit()

    out = CodeSearcher(Workspace(root), db_path=settings.db_path).search_code("zebra")
    assert out.startswith("[hybrid index]")
    assert ".env" not in out
    assert "keep.txt" in out


def test_find_symbol_python_function_class_variable(tmp_path_factory):
    root = _project(tmp_path_factory, {
        "mod.py": "LIMIT: int = 5\n\nclass Store:\n    LIMIT = 3\n\n    def load(self):\n        return 1\n\n"
                  "def load(x):\n    return x\n",
    })
    searcher = CodeSearcher(Workspace(root))
    fn = searcher.find_symbol("load", kind="function")
    assert "mod.py:9: function load" in fn
    assert "def load(x):" in fn
    cls = searcher.find_symbol("Store")
    assert "mod.py:3: class Store" in cls
    var = searcher.find_symbol("LIMIT", kind="variable")
    assert "mod.py:1: variable LIMIT" in var
    assert "mod.py:4: variable Store.LIMIT" in var


def test_find_symbol_js(tmp_path_factory):
    root = _project(tmp_path_factory, {
        "web/app.js": "export async function render(x) {\n  return x;\n}\nconst render2 = 1;\nclass Box {}\n",
    })
    searcher = CodeSearcher(Workspace(root))
    out = searcher.find_symbol("render")
    assert "web/app.js:1: function render" in out
    assert "export async function render(x) {" in out
    assert "web/app.js:5: class Box" in searcher.find_symbol("Box")


def test_find_symbol_syntax_error_skipped(tmp_path_factory):
    root = _project(tmp_path_factory, {"broken.py": "def load(:\n", "fine.py": "def other():\n    pass\n"})
    out = CodeSearcher(Workspace(root)).find_symbol("load")
    assert out == "no symbol named load"


def test_no_matches_messages(tmp_path_factory):
    root = _project(tmp_path_factory, {"a.txt": "hello\n"})
    searcher = CodeSearcher(Workspace(root))
    assert searcher.search_code("zzzqqq") == "[text scan; the project is not indexed]\nno matches"
    assert searcher.find_symbol("missing") == "no symbol named missing"
