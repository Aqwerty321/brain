"""Vector index benchmark (master prompt §4.5): turbovec (TurboQuant 2/3/4-bit, in-process, brute force
with NEON) vs pgvector halfvec HNSW, against exact float32 search.

Data: real code-chunk embeddings cached by the bake-off (eval/results/emb_<model>.npy), Matryoshka-
truncated to --dims. Queries: held-out document vectors (self excluded). Scale test: N vectors made of
perturbed copies of the real ones (near-duplicate clusters, the hard case for compressed/ANN search).
Metrics: recall@10 vs exact, single-query latency p50/p95, memory (index bytes / Postgres relation+index
size), build time.
  python -m brain_eval.vector_bench --model qwen3-embed-8b-4bit-dwq --dims 1024 --scales 0,200000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import psycopg

from brain.db import dsn

from .bakeoff import RESULTS
from .metrics import percentile


def norm(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def exact_topk(D: np.ndarray, Q: np.ndarray, qids: np.ndarray, k: int) -> list[set[int]]:
    out = []
    for i in range(0, len(Q), 64):
        S = Q[i:i + 64] @ D.T
        for row, qid in zip(S, qids[i:i + 64]):
            row[qid] = -np.inf
            top = np.argpartition(-row, k)[:k]
            out.append(set(top.tolist()))
    return out


def recall(found: list[list[int]], truth: list[set[int]], k: int) -> float:
    return float(np.mean([len(set(f[:k]) & t) / k for f, t in zip(found, truth)]))


def bench_turbovec(D: np.ndarray, Q: np.ndarray, qids: np.ndarray, truth, bits: int, k: int) -> dict:
    from turbovec import IdMapIndex
    t = time.perf_counter()
    idx = IdMapIndex(dim=D.shape[1], bit_width=bits)
    idx.add_with_ids(D, np.arange(len(D), dtype=np.uint64))
    idx.prepare()
    build = time.perf_counter() - t
    lat, found = [], []
    for q, qid in zip(Q, qids):
        t = time.perf_counter()
        _, ids = idx.search(q[None, :], k + 1)
        lat.append(1000 * (time.perf_counter() - t))
        found.append([int(i) for i in ids[0] if int(i) != qid][:k])
    return {"index": f"turbovec-{bits}bit", "recall@10": round(recall(found, truth, k), 4),
            "p50_ms": round(percentile(lat, 50), 2), "p95_ms": round(percentile(lat, 95), 2),
            "mem_mb": round(len(idx.to_bytes()) / 1e6, 1), "build_s": round(build, 2)}


def bench_pgvector(D: np.ndarray, Q: np.ndarray, qids: np.ndarray, truth, k: int, ef_list=(40, 100)) -> list[dict]:
    scratch = dsn().rsplit("/", 1)[0] + "/brain_scratch"
    res = []
    with psycopg.connect(scratch, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS code.vbench")
        conn.execute(f"CREATE TABLE code.vbench (id int PRIMARY KEY, emb halfvec({D.shape[1]}))")
        t = time.perf_counter()
        with conn.cursor() as cur, cur.copy("COPY code.vbench (id, emb) FROM STDIN") as cp:
            for i, v in enumerate(D):
                cp.write_row((i, "[" + ",".join(f"{x:.5f}" for x in v) + "]"))
        load = time.perf_counter() - t
        t = time.perf_counter()
        conn.execute("SET maintenance_work_mem = '1GB'")
        conn.execute("CREATE INDEX ON code.vbench USING hnsw (emb halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
        build = time.perf_counter() - t
        size = conn.execute("SELECT pg_total_relation_size('code.vbench')").fetchone()[0]
        idx_size = conn.execute("SELECT pg_indexes_size('code.vbench')").fetchone()[0]
        for ef in ef_list:
            conn.execute(f"SET hnsw.ef_search = {ef}")
            lat, found = [], []
            for q, qid in zip(Q, qids):
                vec = "[" + ",".join(f"{x:.5f}" for x in q) + "]"
                t = time.perf_counter()
                rows = conn.execute("SELECT id FROM code.vbench ORDER BY emb <=> %s::halfvec LIMIT %s", (vec, k + 1)).fetchall()
                lat.append(1000 * (time.perf_counter() - t))
                found.append([r[0] for r in rows if r[0] != qid][:k])
            res.append({"index": f"pgvector-hnsw-halfvec ef{ef}", "recall@10": round(recall(found, truth, k), 4),
                        "p50_ms": round(percentile(lat, 50), 2), "p95_ms": round(percentile(lat, 95), 2),
                        "mem_mb": round(size / 1e6, 1), "index_mb": round(idx_size / 1e6, 1),
                        "build_s": round(build + load, 2)})
        conn.execute("DROP TABLE code.vbench")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-embed-8b-4bit-dwq")
    ap.add_argument("--dims", type=int, default=1024)
    ap.add_argument("--scales", default="0,200000")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.06)
    a = ap.parse_args()
    base = norm(np.load(RESULTS / f"emb_{a.model}.npy")[:, : a.dims])
    rng = np.random.default_rng(3)
    out = {"model": a.model, "dims": a.dims, "runs": []}
    for scale in [int(s) for s in a.scales.split(",")]:
        if scale <= len(base):
            D = base
        else:
            reps = int(np.ceil(scale / len(base)))
            D = norm(np.concatenate([base] + [base + rng.normal(0, a.noise, base.shape).astype(np.float32) for _ in range(reps - 1)])[:scale])
        qids = rng.choice(len(D), size=min(a.queries, len(D)), replace=False)
        Q = D[qids]
        t = time.perf_counter()
        truth = exact_topk(D, Q, qids, 10)
        exact_ms = 1000 * (time.perf_counter() - t) / len(Q)
        rows = [{"index": "exact float32 (numpy)", "recall@10": 1.0, "p50_ms": round(exact_ms, 2),
                 "mem_mb": round(D.nbytes / 1e6, 1)}]
        for bits in (4, 3, 2):
            rows.append(bench_turbovec(D, Q, qids, truth, bits, 10))
        rows += bench_pgvector(D, Q, qids, truth, 10)
        out["runs"].append({"n": len(D), "rows": rows})
        print(f"\n== n={len(D)} dims={a.dims}")
        for r in rows:
            print("  " + json.dumps(r))
    (RESULTS / f"vector_bench_{a.model}_{a.dims}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
