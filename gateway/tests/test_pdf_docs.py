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
    assert [n.title for n in build_nodes("Spec", PAGES, [Bookmark("Only one", 0, 1)])][:2] == ["page 1", "page 2"]
    jumbled = [Bookmark("A", 0, 5), Bookmark("B", 0, 2), Bookmark("C", 0, 7)]
    assert len(build_nodes("Spec", PAGES, jumbled)) == 8


@pytest.mark.skipif(importlib.util.find_spec("pypdfium2") is None, reason="pypdfium2 not installed (optional)")
def test_a_real_pdf_indexes_as_a_doc(tmp_path):
    import pypdfium2 as pdfium

    from brain.db import connect
    from brain.docs.store import index_file
    pdf = pdfium.PdfDocument.new()
    for _ in range(3):
        pdf.new_page(200, 200)
    out = tmp_path / "spec.pdf"
    pdf.save(str(out))
    doc_id, changed = index_file(out, "pytest-pdf", "spec.pdf")
    try:
        assert changed
    finally:
        with connect() as c:
            c.execute("DELETE FROM docs.nodes WHERE doc_id=%s", (doc_id,))
            c.execute("DELETE FROM docs.documents WHERE id=%s", (doc_id,))
