"""One-sentence LLM summaries of document sections (docs.nodes.summary), shown by doc_tree in place of a section's
first line and added to the section's search index at title weight (docs eval: MRR 0.57 -> 0.72). Local model only
(models.json `extraction_llm`, served by oMLX on 127.0.0.1), a few requests at a time; the nightly job fills up to
NIGHTLY_LIMIT sections per night.

On demand: doc_tree queues a `docs.summarize` event for a document whose long sections lack summaries; the worker runs
it when memory pressure allows (it is an LLM job). `brain docs-summarize --doc X | --repo R` fills them directly.
Sections under MIN_CHARS keep their lead, which already says what they hold. A re-indexed document keeps the
summaries of sections whose text did not change (docs.store.index_file)."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import httpx

from ..db import connect
from ..models import cfg

log = logging.getLogger("brain.docs")
MIN_CHARS = 400
NIGHTLY_LIMIT = 300

PROMPT = ("Summarise this section of the document \"{doc}\" in ONE sentence of at most 25 words: what it says, decides or "
          "instructs. No preamble, no quotes, and do not begin with \"This section\".\n\nSection \"{title}\":\n{text}")


def pending_nodes(conn, doc_id: int, limit: int = 400) -> list[tuple[int, str, str]]:
    return conn.execute("SELECT id, title, text FROM docs.nodes WHERE doc_id=%s AND summary IS NULL AND length(text) >= %s "
                        "ORDER BY start_line LIMIT %s", (doc_id, MIN_CHARS, limit)).fetchall()


def _summarise(doc_title: str, title: str, text: str) -> str:
    llm = cfg()["extraction_llm"]
    body = {"model": llm["model"], "temperature": 0.2, "max_tokens": 90,
            "messages": [{"role": "user", "content": PROMPT.format(doc=doc_title, title=title, text=text[:6000])}],
            **llm.get("extra_body", {})}
    r = httpx.post(f"{cfg()['omlx']}/v1/chat/completions", json=body, timeout=180)
    r.raise_for_status()
    out = r.json()["choices"][0]["message"]["content"].strip()
    return " ".join(out.split())[:300]


def summarise_doc(doc_id: int, workers: int = 3, limit: int = 400) -> int:
    """Fill the missing summaries of one document; returns how many were written."""
    with connect() as conn:
        row = conn.execute("SELECT title FROM docs.documents WHERE id=%s", (doc_id,)).fetchone()
        if not row:
            return 0
        nodes = pending_nodes(conn, doc_id, limit)
    if not nodes:
        return 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        done = list(ex.map(lambda n: (n[0], _summarise(row[0], n[1], n[2])), nodes))
    with connect() as conn, conn.cursor() as cur:
        # the summary joins the search index at weight C: at the title's weight (A) it lifted the docs eval (MRR 0.57 ->
        # 0.72) but cost the graphkv recall set 0.811 -> 0.671; C costs no recall set anything (EVAL.md)
        cur.executemany("UPDATE docs.nodes SET summary=%s, tsv = tsv || setweight(to_tsvector('english', %s), 'C') "
                        "WHERE id=%s AND summary IS NULL", [(s, s, i) for i, s in done if s])
    log.info("summarised %d sections of doc %s", len(done), doc_id)
    return len(done)


def queue_if_missing(conn, doc_id: int) -> bool:
    """doc_tree's on-demand trigger: queue one summarise job for this document if it has long unsummarised sections."""
    if not conn.execute("SELECT 1 FROM docs.nodes WHERE doc_id=%s AND summary IS NULL AND length(text) >= %s LIMIT 1",
                        (doc_id, MIN_CHARS)).fetchone():
        return False
    if conn.execute("SELECT 1 FROM brain.events WHERE kind='docs.summarize' AND status='pending' AND payload->>'doc_id'=%s",
                    (str(doc_id),)).fetchone():
        return False
    conn.execute("INSERT INTO brain.events (kind, payload) VALUES ('docs.summarize', %s::jsonb)", (f'{{"doc_id": {int(doc_id)}}}',))
    conn.execute("NOTIFY brain_events")
    return True


def summarise_pending(limit: int = NIGHTLY_LIMIT) -> int:
    """Nightly: the longest documents' unsummarised long sections first, up to `limit` sections."""
    with connect() as conn:
        docs = conn.execute(
            "SELECT d.id, count(*) FROM docs.documents d JOIN docs.nodes n ON n.doc_id = d.id WHERE d.valid_to IS NULL "
            "AND n.summary IS NULL AND length(n.text) >= %s GROUP BY d.id, d.line_count ORDER BY d.line_count DESC",
            (MIN_CHARS,)).fetchall()
    done = 0
    for doc_id, _n in docs:
        if done >= limit:
            break
        done += summarise_doc(doc_id, limit=limit - done)
    return done
