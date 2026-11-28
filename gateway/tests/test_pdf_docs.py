"""PDF section trees: bookmarks become sections when they describe the document, otherwise one node per page; with
pypdfium2 installed, a real PDF round-trips through index_file. (The parser is optional: the unit tests don't need it.)"""
import importlib.util

import pytest

from brain.docs.pdf import Bookmark, Page, build_nodes

PAGES = [Page(i, f"text of page {i} " * 30) for i in range(1, 9)]


def test_bookmarks_become_nested_sections_spanning_their_pages():
    marks = [Bookmark("Intro", 0, 1), Bookmark("Method", 0, 3), Bookmark("Data", 1, 4), Bookmark("Results", 0, 7)]
    nodes = build_nodes("Paper", PAGES, marks)
    got = [(n.node_id, n.parent, n.title, n.start_line, n.end_line) for n in nodes]
    assert got == [("0001", None, "Intro", 1, 2), ("0002", None, "Method", 3, 3), ("0003", "0002", "Data", 4, 6),
                   ("0004", None, "Results", 7, 8)]
    assert nodes[1].subtree_end == 6          # Method's subtree runs through Data
    assert "text of page 5" in nodes[2].text


def test_too_few_or_out_of_order_bookmarks_fall_back_to_pages():
    titles = [n.title for n in build_nodes("Spec", PAGES, [Bookmark("Only one", 0, 1)])]
    assert titles[0].startswith("page 1: text of page 1") and titles[1].startswith("page 2:")
    jumbled = [Bookmark("A", 0, 5), Bookmark("B", 0, 2), Bookmark("C", 0, 7)]
    assert len(build_nodes("Spec", PAGES, jumbled)) == 8


def _text_pdf(path, pages):
    """A real PDF with one text line per page line (pdfium's own writer, Helvetica)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pr
    pdf = pdfium.PdfDocument.new()
    font = pr.FPDFText_LoadStandardFont(pdf.raw, b"Helvetica")
    for text in pages:
        page = pdf.new_page(612, 792)
        for i, line in enumerate(text.split("\n")):
            obj = pr.FPDFPageObj_CreateTextObj(pdf.raw, font, 12)
            buf = (line + "\0").encode("utf-16-le")
            pr.FPDFText_SetText(obj, (pr.FPDF_WCHAR * (len(buf) // 2)).from_buffer_copy(buf))
            pr.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 50, 720 - 18 * i)
            pr.FPDFPage_InsertObject(page.raw, obj)
        pr.FPDFPage_GenerateContent(page.raw)
    pdf.save(str(path))


@pytest.mark.skipif(importlib.util.find_spec("pypdfium2") is None, reason="pypdfium2 not installed (optional)")
def test_a_real_pdf_indexes_and_is_searchable(tmp_path):
    from brain.db import connect
    from brain.docs.store import index_file, read_node, search_nodes
    out = tmp_path / "gear-spec.pdf"
    _text_pdf(out, ["Gear spec\nTeeth must mesh at the pitch circle.", "Ratchet spec\nThe pawl releases above 3 N m.",
                    "Limits\nBacklash under 0.1 mm."])
    doc_id, changed = index_file(out, "pytest-pdf", "gear-spec.pdf")
    try:
        assert changed and index_file(out, "pytest-pdf", "gear-spec.pdf") == (doc_id, False)   # unchanged bytes: skipped
        with connect() as c:
            hits = search_nodes(c, "when does the pawl release", "pytest-pdf", 5)
            kind = c.execute("SELECT kind, line_count FROM docs.documents WHERE id=%s", (doc_id,)).fetchone()
        assert kind == ("pdf", 3)
        assert hits and hits[0][1] == "0002" and hits[0][3] == "page 2: Ratchet spec"
        assert "pawl releases above 3 N m" in read_node(f"{doc_id}:0002", "pytest-pdf")
    finally:
        with connect() as c:
            c.execute("DELETE FROM docs.nodes WHERE doc_id=%s", (doc_id,))
            c.execute("DELETE FROM docs.documents WHERE id=%s", (doc_id,))
