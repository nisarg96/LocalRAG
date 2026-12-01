import os

import pytest

from localrag.agent.sandbox import SandboxError, Workspace
from localrag.agent.tools import ReadFileArgs, ToolError, run_tool


@pytest.fixture()
def ws(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("def hello():\n    return 'hi'\n\nVALUE = 3\n")
    (root / "README.md").write_text("# Title\nsome text\n")
    (root / ".env").write_text("TOKEN=secret\n")
    (root / "keys.pem").write_text("-----BEGIN-----\n")
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("db")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_text("hello")
    (root / "blob.bin").write_bytes(b"\x00\x01binary")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside secret")
    os.symlink(outside, root / "link.txt")
    return Workspace(root)


@pytest.mark.parametrize("bad", ["../outside.txt", "/etc/passwd", "~/x", "pkg/../../outside.txt",
                                 "link.txt", ".env", "data/app.db", ".git/config", "keys.pem", "a\x00b"])
def test_resolve_refuses(ws, bad):
    with pytest.raises(SandboxError):
        ws.resolve(bad)


def test_resolve_allows_project_files(ws):
    assert ws.resolve("pkg/mod.py") == ws.root / "pkg" / "mod.py"
    assert ws.resolve(".") == ws.root


def test_read_file_numbers_lines_and_range(ws):
    out = run_tool("read_file", {"path": "pkg/mod.py", "start": 2, "end": 4}, ws)
    assert "lines 2-4 of 4" in out
    assert "    2|     return 'hi'" in out
    assert "def hello" not in out


def test_read_file_refuses_binary_and_secret(ws):
    with pytest.raises(ToolError, match="binary"):
        run_tool("read_file", {"path": "blob.bin"}, ws)
    with pytest.raises(ToolError):
        run_tool("read_file", {"path": ".env"}, ws)


def test_read_file_past_end(ws):
    with pytest.raises(ToolError, match="past the end"):
        run_tool("read_file", {"path": "README.md", "start": 50}, ws)


def test_list_dir_skips_secrets_data_git_and_deps(ws):
    out = run_tool("list_dir", {"path": "."}, ws)
    assert "pkg/" in out and "README.md" in out
    for hidden in (".env", "keys.pem", "data", ".git", "node_modules", "link.txt"):
        assert hidden not in out.split("\n")[1:] and f"{hidden}/" not in out


def test_grep_finds_matches_and_skips_hidden_trees(ws):
    out = run_tool("grep", {"pattern": "hello"}, ws)
    assert "pkg/mod.py:1: def hello():" in out
    assert "node_modules" not in out and "outside" not in out


def test_grep_glob_and_no_match(ws):
    assert run_tool("grep", {"pattern": "text", "glob": "*.md"}, ws).startswith("README.md:2")
    assert run_tool("grep", {"pattern": "zzz"}, ws) == "no matches"


def test_grep_bad_regex_is_tool_error(ws):
    with pytest.raises(ToolError, match="invalid regular expression"):
        run_tool("grep", {"pattern": "("}, ws)


def test_unknown_tool_and_extra_args_are_rejected(ws):
    with pytest.raises(ToolError, match="unknown tool"):
        run_tool("delete_file", {}, ws)
    with pytest.raises(ToolError, match="bad arguments"):
        run_tool("read_file", {"path": "README.md", "write": True}, ws)


def test_output_is_capped(tmp_path):
    root = tmp_path / "big"
    root.mkdir()
    (root / "long.txt").write_text("x" * 100 + "\n" * 0 + "\n".join("line %d" % i for i in range(2000)))
    ws = Workspace(root)
    out = run_tool("read_file", {"path": "long.txt", "start": 1, "end": 400}, ws)
    assert len(out) <= 6000 + 200


def test_grep_and_list_dir_skip_links_to_refused_files(ws):
    os.symlink(ws.root / ".env", ws.root / "notes_link")
    os.symlink(ws.root / "data" / "app.db", ws.root / "cache_link")
    assert run_tool("grep", {"pattern": "TOKEN|db"}, ws) == "no matches"
    out = run_tool("list_dir", {"path": "."}, ws)
    assert "notes_link" not in out and "cache_link" not in out


def test_resolve_refuses_case_variants_of_refused_dirs(ws):
    if not (ws.root / "DATA").exists():
        pytest.skip("case-sensitive filesystem")
    for bad in ("DATA/app.db", "Data/app.db", ".GIT/config"):
        with pytest.raises(SandboxError):
            ws.resolve(bad)
    with pytest.raises(ToolError):
        run_tool("grep", {"pattern": "db", "path": "DATA"}, ws)


@pytest.mark.parametrize("bad", [".netrc", ".npmrc", ".pypirc", ".pgpass", ".git-credentials",
                                 "app.sqlite", "cache.db", ".aws/credentials", ".ssh/config"])
def test_resolve_refuses_more_credential_files(ws, bad):
    path = ws.root / bad
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    with pytest.raises(SandboxError):
        ws.resolve(bad)


def test_tokenizer_named_files_stay_readable(ws):
    (ws.root / "tokenizer.py").write_text("VOCAB = 1\n")
    assert "VOCAB = 1" in run_tool("read_file", {"path": "tokenizer.py"}, ws)
