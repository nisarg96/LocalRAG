from localrag.rag.chunker import estimate_tokens, split_text, window_lines


def test_short_text_single_chunk():
    assert split_text("hello world", 400, 60) == ["hello world"]


def test_long_text_chunks_bounded_and_cover_text():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = split_text(text, 50, 10)
    assert len(chunks) > 1
    assert all(len(c) <= 50 * 4 for c in chunks)
    joined = " ".join(chunks)
    assert "word0 " in joined and "word1999" in joined


def test_overlap_repeats_text_between_neighbours():
    text = " ".join(f"tok{i}" for i in range(500))
    chunks = split_text(text, 40, 10)
    assert any(tok in chunks[1] for tok in chunks[0].split()[-3:])


def test_empty_text_gives_no_chunks():
    assert split_text("   \n  ", 400, 60) == []


def test_window_lines_numbers_are_inclusive_and_1_based():
    lines = [f"line {i}" for i in range(1, 11)]
    pieces = window_lines(lines, size=4, overlap=1)
    assert pieces[0].line_start == 1 and pieces[0].line_end == 4
    assert pieces[-1].line_end == 10
    assert all(p.line_start <= p.line_end for p in pieces)


def test_estimate_tokens_minimum_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_estimate_counts_symbol_heavy_text_higher_than_chars_per_4():
    dense = "{}[]();,." * 50  # 500 chars, roughly 500 symbol tokens
    assert estimate_tokens(dense) >= 400
    assert estimate_tokens(dense) > len(dense) // 4


def test_long_symbol_text_respects_token_limit():
    text = "a(b)[c]{d};" * 200
    chunks = split_text(text, 100, 10)
    assert len(chunks) > 1
    assert all(estimate_tokens(c) <= 100 for c in chunks)


def test_code_pieces_fit_chunk_tokens_with_line_numbers():
    from localrag.config import IngestCfg
    from localrag.ingest.loaders import Segment
    from localrag.ingest.pipeline import build_chunks

    cfg = IngestCfg()
    lines = [f"value_{i} = compute(alpha[{i}], beta({i})) * gamma_{i}  # " + "x" * 260 for i in range(60)]
    pieces = build_chunks([Segment(text="\n".join(lines), line_start=1, kind="code")], cfg)
    assert pieces
    assert all(estimate_tokens(p.text) <= cfg.chunk_tokens for p in pieces)
    assert pieces[0].line_start == 1 and pieces[-1].line_end == 60


def test_overlap_not_smaller_than_window_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        split_text("word " * 500, 100, 100)
    with pytest.raises(ValueError):
        window_lines([f"x{i}" for i in range(200)], 60, 60)
    assert isinstance(split_text("word " * 500, 100, 99), list)


def test_symbol_dense_text_does_not_explode_into_tiny_steps():
    from localrag.rag.chunker import estimate_tokens, split_text

    row = ",".join(str(i % 10) for i in range(200)) + " "
    text = row * 400  # ~160 KB where every character is a token unit
    out = split_text(text, 400, 60)
    assert all(estimate_tokens(c) <= 400 for c in out)
    # Windows here are ~200-400 chars; each step must stay a sizeable share of one (was 1 char: ~22k chunks).
    assert len(out) < len(text) / 100
    # Nothing is lost: every row value still appears in some chunk's coverage.
    assert out[0].startswith("0,1,2") and text.strip().endswith(out[-1][-20:])
