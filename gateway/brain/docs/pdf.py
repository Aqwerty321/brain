"""PDF documents (specs, papers) as section trees in docs.*, the way Markdown docs are, so recall's docs arm, doc_tree
and doc_read work on them. The idea is PageIndex's flash mode (vendor/pageindex): trust the PDF's own bookmarks when
they look usable, else one node per page; then one-line LLM summaries per section (brain/docs/summarize.py, local
model) carry the search. PageIndex itself is not run: its dependency stack (litellm, openai-agents, ...) is far heavier
than the one parser this needs, pypdfium2.

Lines in docs.nodes are PAGE numbers for a PDF (documents.kind = 'pdf')."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .mdtree import Node

MIN_OUTLINE = 3        # fewer bookmarks than this: the outline doesn't describe the document, use pages
MAX_NODE_CHARS = 60000


@dataclass
class Page:
    number: int        # 1-based
    text: str


@dataclass
class Bookmark:
    title: str
    level: int         # 0 = top
    page: int          # 1-based


def read_pdf(path: Path) -> tuple[str, list[Page], list[Bookmark]]:
    """(title, pages, bookmarks) via pypdfium2; raises ImportError with the fix when it isn't installed."""
    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise ImportError("PDF docs need pypdfium2 in brain's venv (uv pip install --python ~/brain/.venvs/brain/bin/python "
                          "pypdfium2)") from e
    pdf = pdfium.PdfDocument(str(path))
    try:
        pages = [Page(i + 1, pdf[i].get_textpage().get_text_range().replace("\r\n", "\n").replace("\r", "\n"))
                 for i in range(len(pdf))]
        marks = [Bookmark((b.get_title() or "").strip(), b.level, (b.page_index or 0) + 1) for b in pdf.get_toc()
                 if b.page_index is not None]
        title = (pdf.get_metadata_dict().get("Title") or "").strip() or path.stem
    finally:
        pdf.close()
    return title, pages, marks


def _lead(text: str, limit: int = 220) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


def build_nodes(title: str, pages: list[Page], marks: list[Bookmark]) -> list[Node]:
    """Sections from trustworthy bookmarks (ascending pages, enough of them), else one node per page. Node ids are
    4-digit, like Markdown docs; a section spans from its bookmark's page to the page before the next bookmark at the
    same or a higher level."""
    n_pages = len(pages)
    text_of = {p.number: p.text for p in pages}
    usable = [b for b in marks if b.title and 1 <= b.page <= n_pages]
    ascending = all(a.page <= b.page for a, b in zip(usable, usable[1:], strict=False))
    nodes: list[Node] = []
    if len(usable) >= MIN_OUTLINE and ascending:
        stack: list[tuple[int, str]] = []
        for i, b in enumerate(usable):
            nxt = next((c.page for c in usable[i + 1:] if c.level <= b.level), n_pages + 1)
            own_end = (usable[i + 1].page if i + 1 < len(usable) else n_pages + 1) - 1
            start, end = b.page, max(b.page, own_end)
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            nid = f"{i + 1:04d}"
            body = "\n".join(text_of[p] for p in range(start, end + 1))[:MAX_NODE_CHARS]
            nodes.append(Node(nid, stack[-1][1] if stack else None, b.level + 1, b.title[:300], start, end,
                              max(end, nxt - 1), f"{b.title}\n{body}", _lead(body)))
            stack.append((b.level, nid))
    else:
        for p in pages:
            if p.text.strip():
                first = next((ln.strip() for ln in p.text.splitlines() if ln.strip()), "")[:80]
                nodes.append(Node(f"{p.number:04d}", None, 1, f"page {p.number}: {first}" if first else f"page {p.number}",
                                  p.number, p.number, p.number, f"{title}, page {p.number}\n{p.text[:MAX_NODE_CHARS]}", _lead(p.text)))
    return nodes
