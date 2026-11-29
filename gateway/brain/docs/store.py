"""Docs layer store: index markdown files as trees, render trees, read nodes, search nodes.

doc ids accepted by doc_tree: numeric id, absolute path, repo-relative path ("docs/adr/0012-x.md"),
or a title fragment. Node ids accepted by doc_read: "<doc_id>:<node_id>" (e.g. "12:0003") or
"<rel_path>#<node_id>"."""
from __future__ import annotations

import fnmatch
import hashlib
import re
from pathlib import Path

from ..db import connect
from .mdtree import parse

REPO_DOC_GLOBS = ["README*", "*.md", "docs/**/*.md", "doc/**/*.md", "adr/**/*.md", "**/adr/*.md", "design/**/*.md",
                  "config/*.md", "skills/**/*.md", ".claude/skills/**/*.md"]   # rules and skills are documentation too
EXCLUDE = ["vendor/*", "node_modules/*", "build/*", "dist/*", ".venv/*", "*/node_modules/*", "third_party/*"]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def index_file(path: Path, repo: str | None = None, rel: str | None = None) -> tuple[int, bool]:
    """Returns (doc_id, changed). Unchanged files (same sha) are skipped. Markdown, or a PDF (docs/pdf.py: sections from
    its bookmarks, else pages; "lines" are page numbers)."""
    path = path.resolve()
    pdf = path.suffix.lower() == ".pdf"
    if pdf:
        import hashlib
        text, sha = "", hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        text = path.read_text(errors="replace")
        sha = _sha(text)
    with connect() as conn, conn.transaction():
        cur = conn.execute("SELECT id, sha256 FROM docs.documents WHERE path=%s AND valid_to IS NULL", (str(path),)).fetchone()
        if cur and cur[1] == sha:
            return cur[0], False
        if pdf:
            from .pdf import build_nodes, read_pdf
            title, pages, marks = read_pdf(path)
            nodes, kind, nlines = build_nodes(title, pages, marks), "pdf", len(pages)
        else:
            title = next((m.group(1).strip() for m in re.finditer(r"^#\s+(.+)$", text, re.M)), path.stem)
            nodes, kind, nlines = parse(text, title), "md", text.count("\n") + 1
        if cur:
            conn.execute("UPDATE docs.documents SET valid_to=now() WHERE id=%s", (cur[0],))
        doc_id = conn.execute(
            "INSERT INTO docs.documents (path, repo, rel_path, title, kind, sha256, line_count) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (str(path), repo, rel, title[:300], kind, sha, nlines)).fetchone()[0]
        with conn.cursor() as c:
            c.executemany(
                """INSERT INTO docs.nodes (doc_id, node_id, parent, level, title, start_line, end_line, subtree_end, text, lead, tsv)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                           setweight(to_tsvector('english', %s), 'A') || setweight(to_tsvector('english', left(%s, 20000)), 'B'))""",
                [(doc_id, n.node_id, n.parent, n.level, n.title[:300], n.start_line, n.end_line, n.subtree_end, n.text, n.lead,
                  f"{title} {n.title}", n.text) for n in nodes])
        if cur:   # sections whose text did not change keep their LLM summary (expensive to regenerate)
            conn.execute("UPDATE docs.nodes n SET summary = o.summary, tsv = n.tsv || setweight(to_tsvector('english', o.summary), 'C') "
                         "FROM docs.nodes o WHERE n.doc_id = %s AND o.doc_id = %s AND o.summary IS NOT NULL AND md5(o.text) = md5(n.text)",
                         (doc_id, cur[0]))
    return doc_id, True


def repo_doc_files(root: Path) -> list[Path]:
    out = set()
    for pat in REPO_DOC_GLOBS:
        for p in root.glob(pat):
            rel = str(p.relative_to(root))
            if p.is_file() and p.suffix.lower() == ".md" and not any(fnmatch.fnmatch(rel, e) for e in EXCLUDE):
                out.add(p)
    return sorted(out)


def index_repo_docs(root: Path, repo: str) -> dict:
    files = repo_doc_files(root)
    changed = 0
    for f in files:
        _, ch = index_file(f, repo=repo, rel=str(f.relative_to(root)))
        changed += ch
    with connect() as conn:  # docs that disappeared from the repo
        known = conn.execute("SELECT id, path FROM docs.documents WHERE repo=%s AND valid_to IS NULL", (repo,)).fetchall()
        gone = [i for i, p in known if Path(p) not in set(files)]
        if gone:
            conn.execute("UPDATE docs.documents SET valid_to=now() WHERE id = ANY(%s)", (gone,))
    return {"docs": len(files), "changed": changed, "removed": len(gone)}


def resolve_doc(conn, doc: str, repo: str | None = None) -> tuple | None:
    q = "SELECT id, path, rel_path, title, repo, line_count FROM docs.documents WHERE valid_to IS NULL AND "
    if doc.isdigit() and not doc.startswith("0"):
        row = conn.execute(q + "id=%s", (int(doc),)).fetchone()
        if row:
            return row
    for cond, arg in (("path=%s", doc), ("rel_path=%s", doc), ("rel_path LIKE %s", f"%{doc}"),
                      ("title ILIKE %s", f"%{doc}%"), ("rel_path ILIKE %s", f"%{doc}%")):
        row = conn.execute(q + cond + " ORDER BY (repo IS NOT DISTINCT FROM %s) DESC, id DESC LIMIT 1", (arg, repo)).fetchone()
        if row:
            return row
    return None


def render_tree(doc: str, repo: str | None = None, max_chars: int = 6000) -> str:
    with connect() as conn:
        d = resolve_doc(conn, doc, repo)
        if not d:
            return f"doc_tree: no indexed document matches {doc!r}"
        doc_id, path, rel, title, drepo, nlines = d
        rows = conn.execute("SELECT node_id, parent, level, title, start_line, subtree_end, coalesce(summary, lead) "
                            "FROM docs.nodes WHERE doc_id=%s ORDER BY start_line", (doc_id,)).fetchall()
        from .summarize import queue_if_missing
        queued = queue_if_missing(conn, doc_id)   # on demand: summaries for the long sections arrive in the background
    depth: dict[str, int] = {}
    out = [f"doc {doc_id}: {title}  ({rel or path}, {nlines} lines, {len(rows)} nodes) — read a node with doc_read('{doc_id}:<node_id>')"]
    for nid, parent, level, t, s, e, summ in rows:
        depth[nid] = depth.get(parent, -1) + 1 if parent else 0
        line = f"{'  ' * depth[nid]}{nid} {t}  [L{s}-{e}]" + (f" — {summ[:160]}" if summ else "")
        out.append(line)
    if queued:
        out.append("(one-line summaries of the long sections are being written in the background; ask again later)")
    text = "\n".join(out)
    return text if len(text) <= max_chars else text[:max_chars].rsplit("\n", 1)[0] + "\n… (tree truncated)"


def read_node(ref: str, repo: str | None = None, max_chars: int = 12000) -> str:
    with connect() as conn:
        if ":" in ref and ref.split(":", 1)[0].isdigit():
            doc_s, nid = ref.split(":", 1)
            d = resolve_doc(conn, doc_s, repo)
        elif "#" in ref:
            doc_s, nid = ref.rsplit("#", 1)
            d = resolve_doc(conn, doc_s, repo)
        else:
            return "doc_read: use '<doc_id>:<node_id>' (from doc_tree), e.g. '12:0003'"
        if not d:
            return f"doc_read: no document for {ref!r}"
        row = conn.execute("SELECT node_id, title, start_line, end_line, subtree_end, text FROM docs.nodes WHERE doc_id=%s AND node_id=%s",
                           (d[0], nid.zfill(4))).fetchone()
        if not row:
            return f"doc_read: node {nid} not in doc {d[0]}"
        kids = conn.execute("SELECT node_id, title FROM docs.nodes WHERE doc_id=%s AND parent=%s ORDER BY start_line", (d[0], row[0])).fetchall()
    head = f"{d[3]} › {row[1]}  ({d[2] or d[1]}:{row[2]}-{row[3]})"
    body = row[5] if len(row[5]) <= max_chars else row[5][:max_chars] + "\n… (truncated)"
    tail = ("\nchildren: " + " · ".join(f"{k} {t}" for k, t in kids)) if kids else ""
    return f"{head}\n{body}{tail}"


_STOP = frozenset("the a an of to in on for and or is are be by with what where how which does do this that it from as at we our why when".split())


def or_query(query: str) -> str:
    terms = [t for t in re.findall(r"[A-Za-z0-9]{2,}", query.lower()) if t not in _STOP]
    return " | ".join(dict.fromkeys(terms)) or "zzzznomatch"


DOCS_RANK = {"ts_rank": "ts_rank(n.tsv, q, 1)", "ts_rank_cd": "ts_rank_cd(n.tsv, q, 1)"}


def search_nodes(conn, query: str, repo: str | None, k: int = 15) -> list[tuple]:
    """Full-text over node titles (A) + text (B), english stemming, OR of query terms; repo + global docs.
    Ranking: BRAIN_DOCS_RANK (EVAL.md 'recall'): ts_rank or ts_rank_cd, both with log-length normalisation."""
    import os
    rank = DOCS_RANK.get(os.getenv("BRAIN_DOCS_RANK", "ts_rank"), DOCS_RANK["ts_rank"])
    return conn.execute(
        f"""SELECT d.id, n.node_id, d.title, n.title, coalesce(n.summary, n.lead), d.rel_path, n.start_line, n.end_line,
                  {rank} AS r, left(n.text, 12000)
           FROM docs.nodes n JOIN docs.documents d ON d.id = n.doc_id, to_tsquery('english', %s) q
           WHERE d.valid_to IS NULL AND (d.repo IS NOT DISTINCT FROM %s OR d.repo IS NULL) AND n.tsv @@ q
           ORDER BY r DESC LIMIT %s""", (or_query(query), repo, k)).fetchall()
