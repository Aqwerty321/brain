"""End-to-end model selection on the REAL code_context pipeline (eval-stratakinesis, 153 queries).

For each embedder: load its cached corpus vectors (from the bake-off) into code.chunks.emb by matching
chunk text (no re-embedding), point config/models.json at it, then run CodeContext.rank for every query
with arms bm25+symbol+dense and the reranker on gated candidates. Reports nDCG/MRR/recall and the
END-TO-END latency p50/p95 of the whole call (query embed + SQL/BM25 + rerank), which is what the
master prompt's 300/800 ms target is about.
  python -m brain_eval.pipeline_bench --embedders qwen3-embed-0.6b-8bit,qwen3-embed-4b-8bit,qwen3-embed-8b-4bit-dwq \
      --reranker qwen3-rerank-0.6b-bf16 --dims 1024 --rerank-chars 800
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from graphkv_core.scip_reader import read_graph

from brain.code.chunker import build_chunks
from brain.code.indexer import sha256_text
from brain.db import connect

from .bakeoff import RAW, RESULTS, ROOT, load_set, score_rows
from .eval_code_context import desc
from .metrics import percentile

MODELS_JSON = Path.home() / "brain/config/models.json"


def load_vectors(model: str, dims: int, repo: str = "eval-stratakinesis") -> tuple[int, int]:
    g = read_graph(RAW / "index.scip", project="stratakinesis")
    chunks = build_chunks(g, RAW / "src")
    vecs = np.load(RESULTS / f"emb_{model}.npy")[:, :dims]
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    by_sha = {sha256_text(c.text): v for c, v in zip(chunks, vecs)}
    from brain.code.embed import ensure_column
    ensure_column(dims)
    matched = 0
    with connect() as conn:
        rows = conn.execute("SELECT id, content_sha256 FROM code.chunks WHERE repo=%s AND valid_to IS NULL", (repo,)).fetchall()
        conn.execute("UPDATE code.chunks SET emb = NULL WHERE repo=%s", (repo,))
        with conn.cursor() as cur:
            upd = [("[" + ",".join(f"{x:.6f}" for x in by_sha[sha]) + "]", cid) for cid, sha in rows if sha in by_sha]
            cur.executemany("UPDATE code.chunks SET emb = %s::halfvec WHERE id = %s", upd)
            matched = len(upd)
    return matched, len(rows)


def set_models(embedder: str, dims: int, reranker: str, rerank_chars: int) -> None:
    cfg = json.loads(MODELS_JSON.read_text())
    cfg["embedder"]["model"], cfg["embedder"]["dims"] = embedder, dims
    cfg["reranker"]["model"], cfg["reranker"]["max_chars"] = reranker, rerank_chars
    MODELS_JSON.write_text(json.dumps(cfg, indent=2) + "\n")


def run(label: str) -> dict:
    import importlib
    import brain.models
    import brain.code.embed
    import brain.code.search
    brain.models.cfg.cache_clear()
    brain.code.embed._qvec_cached.cache_clear()
    importlib.reload(brain.code.search)
    from brain.code.search import CodeContext
    rows = load_set(ROOT / "data/code_stratakinesis.jsonl")
    cc = CodeContext("eval-stratakinesis")
    cc.rank("warm up the models", k=10)
    ranked, lat = [], []
    for r in rows:
        t = time.perf_counter()
        _, hits = cc.rank(r["query"], k=100)
        lat.append(1000 * (time.perf_counter() - t))
        ranked.append([desc(h.key) for h in hits])
    m = score_rows([dict(r, relevant=[desc(k) for k in r["relevant"]]) for r in rows], ranked)
    search_lat = [l for l, r in zip(lat, rows) if r["type"] in ("locate", "handled")]
    return {"label": label, "all": m["all"], "locate": m["locate"], "handled": m["handled"],
            "p50_ms": round(percentile(lat, 50)), "p95_ms": round(percentile(lat, 95)),
            "search_p50_ms": round(percentile(search_lat, 50)), "search_p95_ms": round(percentile(search_lat, 95))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", required=True)
    ap.add_argument("--reranker", default="qwen3-rerank-0.6b-bf16")
    ap.add_argument("--dims", type=int, default=1024)
    ap.add_argument("--rerank-chars", type=int, default=800)
    ap.add_argument("--rerank-weights", default="0.7")
    ap.add_argument("--dense-weight", default="0.5")
    ap.add_argument("--gate", default="0.95,15,20")
    a = ap.parse_args()
    original = MODELS_JSON.read_text()
    results = []
    try:
        for emb in a.embedders.split(","):
            matched, total = load_vectors(emb, a.dims)
            set_models(emb, a.dims, a.reranker, a.rerank_chars)
            for w in a.rerank_weights.split(","):
                os.environ["BRAIN_CODE_ARMS"] = f"bm25:0.5,symbol:0.5,dense:{a.dense_weight}"
                os.environ["BRAIN_CODE_RERANK"] = w
                os.environ["BRAIN_CODE_GATE"] = a.gate
                r = run(f"{emb}@{a.dims} + {a.reranker} (w={w}, {a.rerank_chars} chars, gate {a.gate})")
                r["vectors_matched"] = f"{matched}/{total}"
                results.append(r)
                print(json.dumps(r), flush=True)
    finally:
        MODELS_JSON.write_text(original)
    (RESULTS / f"pipeline_bench_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
