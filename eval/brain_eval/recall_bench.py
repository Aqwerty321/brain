"""Recall quality + latency on the REAL fused pipeline (memory + code + docs arms -> RRF -> gate -> rerank).

Eval set: eval/data/recall_<repo>.jsonl, questions answered by the repo's own rules/docs/ADRs, labelled with
answer keyphrases (any-of; matched on lower-cased, whitespace- and markdown-normalised text so a paraphrased
memory fact can still hit). Sweeps the ranking knobs that server.recall_cfg() reads per call:
  python -m brain_eval.recall_bench --repo stratakinesis --configs 0.95,6,8:400:0 0.95,6,8:400:1 0.95,12,20:400:1
config = <gate mass,min,max>:<rerank chars>:<passage 0|1>[:<docs rank ts_rank|ts_rank_cd>[:<memory recency beta>]]
Reports hit@1/3/5, MRR (within the reranked pool), pool hit (answer anywhere in the arms' candidates: the
ceiling any gate/rerank can reach), and end-to-end latency p50/p95 (arms + rerank, no rendering).
Does not log activations (no Hebbian side effects).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from brain import server
from brain.memory import Memory
from brain.models import Models

from .metrics import percentile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[`*]", "", (t or "").lower())).strip()


def hit(text: str, expect: list[str]) -> bool:
    n = norm(text)
    return any(norm(e) in n for e in expect)


async def run_config(rows: list[dict], repo: str, cfg: str) -> dict:
    gate, chars, passage, *rest = cfg.split(":")
    os.environ.update(BRAIN_RECALL_GATE=gate, BRAIN_RECALL_RERANK_CHARS=chars, BRAIN_RECALL_PASSAGE=passage,
                      BRAIN_DOCS_RANK=rest[0] if rest else "ts_rank")
    if len(rest) > 1:   # recency beta (server.recency_factors); omitted: config/brain.json recall_recency_beta
        os.environ["BRAIN_RECALL_RECENCY"] = rest[1]
    else:
        os.environ.pop("BRAIN_RECALL_RECENCY", None)
    per, lat = [], []
    for r in rows:
        t0 = time.perf_counter()
        cands = await server.recall_candidates(r["query"], "auto", repo)
        pool, _ = await server.rank_candidates(r["query"], [dict(c) for c in cands])
        lat.append((time.perf_counter() - t0) * 1000)
        ranks = [i + 1 for i, c in enumerate(pool) if hit(c["text"], r["expect"])]
        per.append({"query": r["query"], "first": ranks[0] if ranks else None, "pool": len(pool),
                    "ceiling": any(hit(c["text"], r["expect"]) for c in cands),
                    "layer": pool[ranks[0] - 1]["layer"] if ranks else None,
                    "top3": [f"{c['layer']}: {norm(c['text'])[:90]}" for c in pool[:3]]})
    n = len(per)
    m = {"config": cfg,
         **{f"hit@{k}": round(sum(1 for p in per if p["first"] and p["first"] <= k) / n, 3) for k in (1, 3, 5)},
         "mrr": round(sum(1 / p["first"] for p in per if p["first"]) / n, 3),
         "ceiling": round(sum(p["ceiling"] for p in per) / n, 3),
         "p50_ms": round(percentile(lat, 50)), "p95_ms": round(percentile(lat, 95))}
    return {"metrics": m, "per_query": per}


async def main_async(a) -> None:
    rows = [json.loads(line) for line in open(ROOT / f"data/recall_{a.repo}.jsonl") if line.strip()]
    server.STATE["models"], server.STATE["memory"] = Models(), Memory()
    await server.rank_candidates("warm up", await server.recall_candidates("warm up the models", "auto", a.repo))
    out = []
    for cfg in a.configs:
        r = await run_config(rows, a.repo, cfg)
        out.append(r)
        print(json.dumps(r["metrics"]), flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"recall_bench_{a.repo}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(out, indent=1))
    if a.misses:
        for p in out[-1]["per_query"]:
            if not p["first"] or p["first"] > 3:
                print(f"\nMISS(first={p['first']}, ceiling={p['ceiling']}): {p['query']}\n   " + "\n   ".join(p["top3"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="stratakinesis")
    ap.add_argument("--configs", nargs="+", default=["0.95,6,8:400:0"])
    ap.add_argument("--misses", action="store_true", help="print the last config's misses")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
