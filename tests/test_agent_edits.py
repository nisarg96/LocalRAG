import os
import stat

import pytest

from localrag.agent.contracts import AgentError, EditBlock, EditProposal
from localrag.agent.edits import EditEngine, EditRejected, sha256_bytes
from localrag.agent.sandbox import Workspace


@pytest.fixture()
def proj(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "app.py").write_text("def main():\n    return 1\n\nprint(main())\n")
    (root / "pkg" / "mod.py").write_text("VALUE = 1\nOTHER = 2\n")
    (root / ".env").write_text("TOKEN=x\n")
    (root / "data").mkdir()
    (root / "data" / "x.db").write_text("db")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "a.js").write_text("a")
    return root


@pytest.fixture()
def engine(proj):
    return EditEngine(Workspace(proj))


def prop(path, *pairs):
    return EditProposal(path=path, blocks=tuple(EditBlock(search=s, replace=r) for s, r in pairs))


def test_single_block_exact_match_applies(engine, proj):
    prepared = engine.prepare(prop("app.py", ("return 1", "return 2")))
    applied = engine.apply(prepared)
    data = (proj / "app.py").read_bytes()
    assert b"return 2" in data and b"return 1" not in data
    assert applied.sha_after == sha256_bytes(data)


def test_not_found_reports_closest_line(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("app.py", ("retrun 1", "x")))
    assert info.value.code == "EDIT_NOT_FOUND"
    assert "closest line" in info.value.message
    assert "line 2" in info.value.message


def test_ambiguous_match_rejected(engine, proj):
    (proj / "pkg" / "dup.py").write_text("x = 1\nx = 1\n")
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("pkg/dup.py", ("x = 1", "x = 2")))
    assert info.value.code == "EDIT_AMBIGUOUS"
    assert "2 times" in info.value.message


def test_whitespace_difference_is_not_a_match(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("app.py", ("\treturn 1", "\treturn 2")))
    assert info.value.code == "EDIT_NOT_FOUND"


def test_overlapping_blocks_rejected(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("app.py", ("def main():\n    return 1", "a"), ("return 1", "b")))
    assert info.value.code == "EDIT_OVERLAP"


def test_noop_rejected(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("app.py", ("return 1", "return 1")))
    assert info.value.code == "EDIT_NOOP"


def test_new_file_with_empty_search(engine, proj):
    engine.apply(engine.prepare(prop("pkg/new/thing.py", ("", "X = 1\n"))))
    target = proj / "pkg" / "new" / "thing.py"
    assert target.read_text() == "X = 1\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_empty_search_on_existing_file_rejected(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("app.py", ("", "x = 1\n")))
    assert info.value.code == "EDIT_EXISTS"


def test_missing_file_with_search_rejected(engine):
    with pytest.raises(EditRejected) as info:
        engine.prepare(prop("missing.py", ("a", "b")))
    assert info.value.code == "EDIT_MISSING"


def test_hunk_subset_applies_only_selected(engine, proj):
    (proj / "three.txt").write_text("one\ntwo\nthree\n")
    prepared = engine.prepare(prop("three.txt", ("one", "ONE"), ("two", "TWO"), ("three", "THREE")))
    applied = engine.apply(prepared, [0, 2])
    assert (proj / "three.txt").read_text() == "ONE\ntwo\nTHREE\n"
    assert applied.applied_hunks == (0, 2)


@pytest.mark.parametrize("hunks", [[5], [0, 0], []])
def test_bad_hunk_indices_rejected(engine, proj, hunks):
    (proj / "three.txt").write_text("one\ntwo\nthree\n")
    prepared = engine.prepare(prop("three.txt", ("one", "ONE"), ("two", "TWO"), ("three", "THREE")))
    with pytest.raises(AgentError) as info:
        engine.apply(prepared, hunks)
    assert info.value.code == "BAD_HUNKS"


def test_stale_file_rejected(engine, proj):
    prepared = engine.prepare(prop("app.py", ("return 1", "return 2")))
    (proj / "app.py").write_text("changed\n")
    with pytest.raises(EditRejected) as info:
        engine.apply(prepared)
    assert info.value.code == "EDIT_STALE"
    assert (proj / "app.py").read_text() == "changed\n"


def test_crlf_file_keeps_crlf(engine, proj):
    (proj / "f.txt").write_bytes(b"a\r\nb\r\nc\r\n")
    engine.apply(engine.prepare(prop("f.txt", ("b\nc", "B\nC"))))
    data = (proj / "f.txt").read_bytes()
    assert data == b"a\r\nB\r\nC\r\n"
    assert data.count(b"\n") == data.count(b"\r\n")


def test_file_mode_preserved(engine, proj):
    target = proj / "run.sh"
    target.write_text("echo one\n")
    os.chmod(target, 0o755)
    engine.apply(engine.prepare(prop("run.sh", ("one", "two"))))
    assert target.read_text() == "echo two\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


def test_binary_or_non_utf8_rejected(engine, proj):
    (proj / "bad.txt").write_bytes(b"hello \xff\xfe world")
    (proj / "zero.bin").write_bytes(b"hello\x00world")
    for path in ("bad.txt", "zero.bin"):
        with pytest.raises(EditRejected) as info:
            engine.prepare(prop(path, ("hello", "bye")))
        assert info.value.code == "EDIT_ENCODING"


def test_hunks_are_unified_diffs_per_block(engine, proj):
    (proj / "three.txt").write_text("one\ntwo\nthree\n")
    prepared = engine.prepare(prop("three.txt", ("one", "ONE"), ("two", "TWO"), ("three", "THREE")))
    assert len(prepared.hunks) == 3
    for index, hunk in enumerate(prepared.hunks):
        assert hunk.startswith("--- a/")
        removed = [ln for ln in hunk.splitlines() if ln.startswith("-") and not ln.startswith("---")]
        added = [ln for ln in hunk.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        assert len(removed) == 1 and len(added) == 1
        assert removed[0][1:] == ["one", "two", "three"][index]
        assert added[0][1:] == ["ONE", "TWO", "THREE"][index]
