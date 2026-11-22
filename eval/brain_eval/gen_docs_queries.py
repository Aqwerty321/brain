"""Generate the docs eval set: questions answerable from one section of a long document.

For each chosen document (already indexed in docs.*), sample sections with enough text, and have the
local LLM write one question that the section answers without quoting its heading. Ground truth =
"<doc_id>:<node_id>". Run with the brain venv from ~/brain/eval:
  python -m brain_eval.gen_docs_queries --repo eval-stratakinesis --docs "ADR 0012" "ADR 0011" AGENTS.md \
      docs/design/renderer.md CHANGELOG.md --per-doc 10 --out data/docs_stratakinesis.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from brain.db import connect
from brain.docs.store import resolve_doc

from .omlx import chat_json

SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}
PROMPT = """You are writing evaluation questions for a document search engine. Below is one section of the document
"{doc}". Write ONE specific question that this section answers and that someone working on the project might ask.
Rules: do not quote the section heading; do not mention "this section" or "the document"; one sentence, under 30 words.

Section:
{text}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--docs", nargs="+", required=True)
    ap.add_argument("--per-doc", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3.5-9b-4bit")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    with connect() as conn:
        for name in a.docs:
            d = resolve_doc(conn, name, a.repo)
            if not d:
                print("missing doc", name)
                continue
            nodes = conn.execute("SELECT node_id, title, text FROM docs.nodes WHERE doc_id=%s AND length(text) >= 300", (d[0],)).fetchall()
            rng.shuffle(nodes)
            for nid, title, text in nodes[: a.per_doc]:
                out, _ = chat_json(a.model, [{"role": "user", "content": PROMPT.format(doc=d[3], text=text[:3000])}],
                                   SCHEMA, max_tokens=120, temperature=0.3)
                q = (out or {}).get("question", "").strip()
                if not q or title.lower() in q.lower():
                    continue
                rows.append({"id": f"docs-{len(rows):03d}", "type": "docs", "query": q, "relevant": [f"{d[0]}:{nid}"],
                             "meta": {"doc": d[3], "rel_path": d[2], "node_title": title, "generator": a.model}})
                print(q, "|", d[3][:40], "›", title, flush=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} -> {a.out}")


if __name__ == "__main__":
    main()
