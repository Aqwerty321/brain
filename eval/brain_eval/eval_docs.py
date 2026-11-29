"""Docs layer eval: does section search find the section that answers a question about a long document?

Set: eval/data/docs_<repo>.jsonl from gen_docs_queries (ground truth "<doc_id>:<node_id>"). Scores docs.search_nodes
(the recall docs arm) hit@1/3/5 and MRR. `--summaries` also scores the same search with each node's LLM summary
added to its title weight (A) at query time, to decide whether summaries belong in the index or only in doc_tree.
(The index itself carries summaries at weight C since 2026-11-29, EVAL.md; `--summaries` adds them again at A.)

  python -m brain_eval.eval_docs --repo eval-stratakinesis [--summaries]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from brain.db import connect
from brain.docs.store import or_query, search_nodes

ROOT = Path(__file__).resolve().parents[1]

WITH_SUMMARY = """SELECT d.id, n.node_id,
       ts_rank(n.tsv || setweight(to_tsvector('english', coalesce(n.summary, '')), 'A'), q, 1) AS r
FROM docs.nodes n JOIN docs.documents d ON d.id = n.doc_id, to_tsquery('english', %s) q
WHERE d.valid_to IS NULL AND (d.repo IS NOT DISTINCT FROM %s OR d.repo IS NULL)
  AND (n.tsv || setweight(to_tsvector('english', coalesce(n.summary, '')), 'A')) @@ q
ORDER BY r DESC LIMIT %s"""


def score(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {**{f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in (1, 3, 5)},
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3), "n": len(ranks)}


def run(repo: str, summaries: bool = False, k: int = 15) -> dict:
    rows = [json.loads(line) for line in open(ROOT / f"data/docs_{repo}.jsonl") if line.strip()]
    out: dict = {"name": f"docs_{repo}"}
    lat = []
    with connect() as conn:
        base, summ = [], []
        for r in rows:
            gt = set(r["relevant"])
            t0 = time.perf_counter()
            hits = [f"{h[0]}:{h[1]}" for h in search_nodes(conn, r["query"], repo, k)]
            lat.append((time.perf_counter() - t0) * 1000)
            base.append(next((i for i, h in enumerate(hits, 1) if h in gt), None))
            if summaries:
                hits2 = [f"{d}:{n}" for d, n, _ in conn.execute(WITH_SUMMARY, (or_query(r["query"]), repo, k))]
                summ.append(next((i for i, h in enumerate(hits2, 1) if h in gt), None))
        covered = conn.execute("SELECT count(*), count(summary) FROM docs.nodes n JOIN docs.documents d ON d.id=n.doc_id "
                               "WHERE d.valid_to IS NULL AND d.repo=%s", (repo,)).fetchone()
    out["metrics"] = score(base) | {"p50_ms": round(sorted(lat)[len(lat) // 2], 1)}
    if summaries:
        out["with_summaries"] = score(summ) | {"nodes_summarised": f"{covered[1]}/{covered[0]}"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="eval-stratakinesis")
    ap.add_argument("--summaries", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run(a.repo, a.summaries)))


if __name__ == "__main__":
    main()
