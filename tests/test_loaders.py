import gzip
import io
import json
import os
import tarfile
import zipfile

import pytest

from localrag import db
from localrag.config import Settings
from localrag.ingest.loaders import LoadOptions, LoadSkip, load_segments
from localrag.ingest.pipeline import index_source
from localrag.rag.embedder import HashEmbedder
from localrag.rag.retriever import search


def _add_source(settings, root):
    conn = db.connect(settings.db_path)
    return conn.execute("INSERT INTO sources(path, kind, created_at) VALUES (?, 'dir', 'now')",
                        (str(root.resolve()),)).lastrowid


def _docs(settings):
    conn = db.connect(settings.db_path)
    return {r["rel_path"]: (r["status"], r["reason"]) for r in conn.execute("SELECT rel_path, status, reason FROM documents")}


OPTS = LoadOptions(ocr_enabled=True, min_page_chars=20, table_rows=2, max_rows=100)


def test_docx_paragraphs_and_tables(tmp_path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("Warranty covers two years.")
    t = doc.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "Plan"
    t.cell(0, 1).text = "Term"
    t.cell(1, 0).text = "Gold"
    t.cell(1, 1).text = "3 years"
    buf = io.BytesIO()
    doc.save(buf)
    segs, loader = load_segments("contract.docx", buf.getvalue(), OPTS)
    assert loader == "docx"
    assert "Warranty covers two years." in segs[0].text and "Gold | 3 years" in segs[0].text


def test_html_drops_scripts_and_styles():
    html = b"<html><head><style>p{color:red}</style></head><body><h1>Returns</h1><script>var x=1;</script><p>Thirty days.</p></body></html>"
    segs, loader = load_segments("page.html", html, OPTS)
    assert loader == "html"
    assert "Returns" in segs[0].text and "Thirty days." in segs[0].text
    assert "var x" not in segs[0].text and "color:red" not in segs[0].text


def test_csv_rows_grouped_with_row_numbers():
    csv_bytes = b"sku,price\nA1,10\nB2,20\nC3,30\n"
    segs, loader = load_segments("prices.csv", csv_bytes, OPTS)
    assert loader == "csv"
    assert [(s.row_start, s.row_end) for s in segs] == [(1, 2), (3, 3)]
    assert segs[0].kind == "table" and "row 1: A1 | 10" in segs[0].text
    assert segs[0].text.startswith("Columns: sku | price")


def test_xlsx_sheets_keep_sheet_name(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["region", "total"])
    ws.append(["north", 120])
    ws2 = wb.create_sheet("Costs")
    ws2.append(["item", "amount"])
    ws2.append(["rent", 900])
    buf = io.BytesIO()
    wb.save(buf)
    segs, loader = load_segments("book.xlsx", buf.getvalue(), OPTS)
    assert loader == "xlsx"
    assert {s.sheet for s in segs} == {"Sales", "Costs"}
    assert any("north | 120" in s.text for s in segs)


def test_json_and_yaml_flattened():
    segs, _ = load_segments("cfg.json", b'{"returns": {"days": 30}, "items": ["a", "b"]}', OPTS)
    assert "returns.days: 30" in segs[0].text and "items[1]: b" in segs[0].text
    segs, _ = load_segments("cfg.yaml", b"returns:\n  days: 30\n", OPTS)
    assert "returns.days: 30" in segs[0].text


def test_unknown_extension_is_skipped():
    with pytest.raises(LoadSkip):
        load_segments("file.xyz", b"data", OPTS)


def test_image_ocr_when_vision_available(tmp_path):
    pytest.importorskip("ocrmac")
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    if not os.path.exists(font_path):
        pytest.skip("no test font")
    img = Image.new("RGB", (900, 160), "white")
    ImageDraw.Draw(img).text((20, 50), "Refund within 30 days", font=ImageFont.truetype(font_path, 40), fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    segs, loader = load_segments("scan.png", buf.getvalue(), OPTS)
    assert loader == "image" and segs[0].ocr is True
    assert "refund" in segs[0].text.lower()


def test_ocr_disabled_skips_images():
    off = LoadOptions(ocr_enabled=False)
    with pytest.raises(LoadSkip):
        load_segments("scan.png", b"\x89PNG", off)


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_members_indexed_as_children_and_traversal_refused(settings, docs_dir, job_id):
    (docs_dir / "bundle.zip").write_bytes(_zip_bytes({
        "policy/returns.md": b"Returns accepted within 30 days.",
        "../escape.md": b"must not be indexed",
        "/abs.md": b"must not be indexed",
        "notes.bin": b"\x00\x01",
    }))
    sid = _add_source(settings, docs_dir)
    stats = index_source(settings, sid, HashEmbedder(384), job_id)
    assert stats["status"] == "ready"
    docs = _docs(settings)
    assert "bundle.zip" in docs and docs["bundle.zip"][0] == "indexed"
    assert "bundle.zip!/policy/returns.md" in docs
    assert all("escape" not in k and "abs.md" not in k for k in docs)
    conn = db.connect(settings.db_path)
    child = conn.execute("SELECT parent_id FROM documents WHERE rel_path = 'bundle.zip!/policy/returns.md'").fetchone()
    assert child["parent_id"] is not None
    hits = search(conn, HashEmbedder(384).embed_query("returns 30 days"), "returns 30 days",
                  top_k=2, candidate_k=10, rrf_k=60)
    assert hits and hits[0].label.startswith("bundle.zip!/policy/returns.md")


def test_archive_change_replaces_members(settings, docs_dir, job_id):
    path = docs_dir / "bundle.zip"
    path.write_bytes(_zip_bytes({"a.md": b"alpha content", "b.md": b"beta content"}))
    sid = _add_source(settings, docs_dir)
    index_source(settings, sid, HashEmbedder(384), job_id)
    assert "bundle.zip!/b.md" in _docs(settings)
    path.write_bytes(_zip_bytes({"a.md": b"alpha changed"}))
    job2 = db.connect(settings.db_path).execute(
        "INSERT INTO jobs(kind, status, created_at) VALUES ('index','running','now')").lastrowid
    index_source(settings, sid, HashEmbedder(384), job2)
    docs = _docs(settings)
    assert "bundle.zip!/a.md" in docs and "bundle.zip!/b.md" not in docs


def test_zip_bomb_rejected(settings, docs_dir, job_id):
    (docs_dir / "bomb.zip").write_bytes(_zip_bytes({"zeros.txt": b"\x00" * (20 * 1024 * 1024)}))
    sid = _add_source(settings, docs_dir)
    index_source(settings, sid, HashEmbedder(384), job_id)
    status, reason = _docs(settings)["bomb.zip"]
    assert status == "skipped" and reason.startswith("archive rejected")


def test_tar_gz_members(settings, docs_dir, job_id):
    payload = b"Shipping takes five business days."
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("ship/info.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    (docs_dir / "bundle.tar.gz").write_bytes(buf.getvalue())
    sid = _add_source(settings, docs_dir)
    index_source(settings, sid, HashEmbedder(384), job_id)
    assert "bundle.tar.gz!/ship/info.txt" in _docs(settings)


def test_scanned_pdf_page_is_ocr_ed(tmp_path):
    pytest.importorskip("ocrmac")
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    if not os.path.exists(font_path):
        pytest.skip("no test font")
    img = Image.new("RGB", (1000, 200), "white")
    ImageDraw.Draw(img).text((20, 70), "Warranty lasts two years", font=ImageFont.truetype(font_path, 44), fill="black")
    png = io.BytesIO()
    img.save(png, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=600, height=200)
    page.insert_image(page.rect, stream=png.getvalue())   # image only: no text layer
    pdf = doc.tobytes()
    doc.close()

    segs, loader = load_segments("scan.pdf", pdf, OPTS)
    assert loader == "pdf"
    assert segs[0].ocr is True and segs[0].page == 1
    assert "warranty" in segs[0].text.lower()


def test_nested_archive_expanded_to_max_depth(settings, docs_dir, job_id):
    inner = _zip_bytes({"deep.md": b"Nested archives are expanded one level."})
    (docs_dir / "outer.zip").write_bytes(_zip_bytes({"inner.zip": inner}))
    sid = _add_source(settings, docs_dir)
    index_source(settings, sid, HashEmbedder(384), job_id)
    docs = _docs(settings)
    assert "outer.zip!/inner.zip!/deep.md" in docs  # max_depth = 2 allows one nested level


def test_nested_archive_members_survive_an_unchanged_reindex(settings, docs_dir, job_id):
    inner = _zip_bytes({"deep.md": b"Nested archives are expanded one level."})
    (docs_dir / "outer.zip").write_bytes(_zip_bytes({"inner.zip": inner}))
    sid = _add_source(settings, docs_dir)
    index_source(settings, sid, HashEmbedder(384), job_id)
    conn = db.connect(settings.db_path)
    second = conn.execute("INSERT INTO jobs(kind, status, created_at) VALUES ('index', 'running', 'now')").lastrowid
    stats = index_source(settings, sid, HashEmbedder(384), second)
    assert stats["unchanged"] == 1 and stats["pruned"] == 0
    assert "outer.zip!/inner.zip!/deep.md" in _docs(settings)


def test_heic_and_legacy_formats_are_registered():
    from localrag.ingest.loaders import LOADERS
    assert LOADERS[".heic"] == "heic" and LOADERS[".doc"] == "legacy" and LOADERS[".rtf"] == "legacy"


def test_legacy_rtf_via_textutil(tmp_path):
    rtf = rb"{\rtf1\ansi\deff0 {\fonttbl{\f0 Helvetica;}}\f0\fs24 Warranty lasts two years.}"
    segs, loader = load_segments("terms.rtf", rtf, OPTS)
    assert loader == "textutil" and "Warranty lasts two years." in segs[0].text


def test_heic_converted_with_sips_and_ocr_ed(tmp_path):
    pytest.importorskip("ocrmac")
    import subprocess as sp
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    if not os.path.exists(font_path):
        pytest.skip("no test font")
    png = tmp_path / "card.png"
    img = Image.new("RGB", (900, 160), "white")
    ImageDraw.Draw(img).text((20, 50), "Gift cards never expire", font=ImageFont.truetype(font_path, 40), fill="black")
    img.save(png)
    heic = tmp_path / "card.heic"
    out = sp.run(["sips", "-s", "format", "heic", str(png), "--out", str(heic)], capture_output=True)
    if out.returncode != 0 or not heic.exists():
        pytest.skip("sips cannot write HEIC on this system")
    segs, loader = load_segments("card.heic", heic.read_bytes(), OPTS)
    assert loader == "heic" and "gift" in segs[0].text.lower()


def test_yaml_alias_bomb_is_skipped_quickly():
    import time

    lines = ['a0: &a0 ["x"]'] + [f"a{i}: &a{i} [{', '.join([f'*a{i-1}'] * 9)}]" for i in range(1, 7)]
    data = "\n".join(lines).encode()
    t = time.monotonic()
    with pytest.raises(LoadSkip):
        load_segments("bomb.yaml", data, LoadOptions())
    assert time.monotonic() - t < 2.0


def test_zip_member_with_bad_crc_is_skipped():
    from localrag.ingest.archives import ArchiveLimits, iter_members

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("good.md", "good member text")
        z.writestr("bad.md", "hello world payload")
    data = buf.getvalue().replace(b"hello world payload", b"jello world payload")
    assert [n for n, _ in iter_members("x.zip", data, ArchiveLimits())] == ["good.md"]


def test_truncated_tar_is_rejected():
    from localrag.ingest.archives import ArchiveLimits, ArchiveRejected, iter_members

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = os.urandom(200_000)
        info = tarfile.TarInfo("big.bin")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    raw = buf.getvalue()
    with pytest.raises(ArchiveRejected):
        iter_members("x.tar.gz", raw[: len(raw) // 2], ArchiveLimits())


def test_utf16_csv_with_bom_is_loaded():
    segs, _kind = load_segments("t.csv", "name,qty\nA1,10\n".encode("utf-16"), LoadOptions())
    assert "A1" in "\n".join(s.text for s in segs)
    segs, _kind = load_segments("t.txt", "hello world".encode("utf-16"), LoadOptions())
    assert "hello world" in "\n".join(s.text for s in segs)
