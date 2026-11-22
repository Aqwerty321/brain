"""Embedder / reranker bake-off on the code eval set. Writes JSON results + prints a markdown table.

  python -m brain_eval.bakeoff embed  --models qwen3-embed-0.6b-8bit,... [--dims 2560,1024,512]
  python -m brain_eval.bakeoff rerank --embedder <model>:<dims> --models qwen3-rerank-4b-8bit,... [--top 50]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from graphkv_core.scip_reader import read_graph

from . import omlx
from .bm25 import BM25
from brain.code.chunker import build_chunks
from .memprobe import PeakSampler, footprint_gb, pid_on_port
from .metrics import hit_at_k, mean, mrr, ndcg_at_k, percentile, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/stratakinesis"
RESULTS = ROOT / "results"
RERANK_INSTRUCTION = "Given a question about a codebase, judge whether this code is where the asked-about behaviour is defined or handled"


def load_set(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def corpus():
    g = read_graph(RAW / "index.scip", project="stratakinesis")
    return g, build_chunks(g, RAW / "src")


def score_rows(rows, ranked_keys: list[list[str]]) -> dict:
    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r, ranked in zip(rows, ranked_keys):
        rel = set(r["relevant"])
        for t in (r["type"], "all"):
            by_type[t]["recall@10"].append(recall_at_k(ranked, rel, 10))
            by_type[t]["hit@10"].append(hit_at_k(ranked, rel, 10))
            by_type[t]["ndcg@10"].append(ndcg_at_k(ranked, rel, 10))
            by_type[t]["mrr"].append(mrr(ranked, rel, 100))
            by_type[t]["recall@50"].append(recall_at_k(ranked, rel, 50))
    return {t: {m: round(mean(v), 4) for m, v in ms.items()} | {"n": len(ms["mrr"])} for t, ms in by_type.items()}


def keys_from_idx(chunks, idx_list) -> list[str]:
    return [chunks[i].key for i in idx_list]


def run_embed(a) -> None:
    rows = load_set(ROOT / a.set)
    g, chunks = corpus()
    texts = [c.text for c in chunks]
    queries = [r["query"] for r in rows]
    out = {"set": a.set, "n_queries": len(rows), "n_chunks": len(chunks), "runs": []}

    bm = BM25(texts)
    t = time.perf_counter()
    bm_ranked = [keys_from_idx(chunks, [i for i, _ in bm.search(q, 100)]) for q in queries]
    out["runs"].append({"name": "bm25", "metrics": score_rows(rows, bm_ranked),
                        "query_ms_p50": round(1000 * (time.perf_counter() - t) / len(queries), 2)})
    print("bm25", out["runs"][-1]["metrics"]["all"], flush=True)

    pid = pid_on_port(8000)
    for model in a.models.split(","):
        omlx.unload_all()
        time.sleep(2)
        base = footprint_gb(pid)
        cache = RESULTS / f"emb_{model}.npy"
        with PeakSampler(pid) as ps:
            t = time.perf_counter()
            if cache.exists() and not a.no_cache:
                doc = np.load(cache)
                omlx.embed(model, ["warmup"])
                idx_s = None
            else:
                doc = omlx.embed(model, texts, batch=a.batch)
                idx_s = time.perf_counter() - t
                np.save(cache, doc)
            loaded = footprint_gb(pid)
            lat = []
            qv = []
            for q in queries:  # single-query latency, like the gateway
                t1 = time.perf_counter()
                qv.append(omlx.embed_queries(model, [q])[0])
                lat.append(1000 * (time.perf_counter() - t1))
            qv = np.stack(qv)
        full = doc.shape[1]
        dims_list = sorted({full, *[int(d) for d in a.dims.split(",") if d and int(d) < full]}, reverse=True)
        for d in dims_list:
            D = doc[:, :d] / np.linalg.norm(doc[:, :d], axis=1, keepdims=True)
            Q = qv[:, :d] / np.linalg.norm(qv[:, :d], axis=1, keepdims=True)
            sims = Q @ D.T
            top = np.argsort(-sims, axis=1)[:, :100]
            dense_ranked = [keys_from_idx(chunks, t_) for t_ in top]
            run = {"name": f"dense:{model}:{d}", "model": model, "dims": d, "metrics": score_rows(rows, dense_ranked),
                   "query_embed_ms_p50": round(percentile(lat, 50), 1), "query_embed_ms_p95": round(percentile(lat, 95), 1),
                   "index_s": round(idx_s, 1) if idx_s else None, "model_footprint_gb": round(loaded - base, 2),
                   "omlx_peak_rss_gb": round(ps.peak_gb, 2), "bytes_per_vec_halfvec": 2 * d}
            out["runs"].append(run)
            print(run["name"], run["metrics"]["all"], "lat p50/p95", run["query_embed_ms_p50"], run["query_embed_ms_p95"],
                  "footprint", run["model_footprint_gb"], flush=True)
            # hybrid: RRF(dense, bm25) k=60, weights 0.7/0.3 (MDEMG hybrid.go defaults)
            hyb = []
            for dr, br in zip(dense_ranked, bm_ranked):
                s: dict[str, float] = defaultdict(float)
                for w, lst in ((0.7, dr), (0.3, br)):
                    seen = set()
                    for rank, k in enumerate(lst):
                        if k in seen:
                            continue
                        seen.add(k)
                        s[k] += w / (60 + rank + 1)
                hyb.append([k for k, _ in sorted(s.items(), key=lambda x: -x[1])])
            out["runs"].append({"name": f"hybrid:{model}:{d}+bm25", "model": model, "dims": d, "metrics": score_rows(rows, hyb)})
            print(out["runs"][-1]["name"], out["runs"][-1]["metrics"]["all"], flush=True)
    dest = RESULTS / f"bakeoff_embed_{time.strftime('%Y%m%d-%H%M%S')}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("->", dest)


def run_rerank(a) -> None:
    rows = load_set(ROOT / a.set)
    g, chunks = corpus()
    emb_model, dims = a.embedder.split(":")
    dims = int(dims)
    doc = np.load(RESULTS / f"emb_{emb_model}.npy")[:, :dims]
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)
    bm = BM25([c.text for c in chunks])
    qv = omlx.embed_queries(emb_model, [r["query"] for r in rows])[:, :dims]
    qv /= np.linalg.norm(qv, axis=1, keepdims=True)
    # candidate pool: hybrid RRF top-N chunks (unique keys)
    pools = []
    for qi, r in enumerate(rows):
        dense = list(np.argsort(-(qv[qi] @ doc.T))[:200])
        bmr = [i for i, _ in bm.search(r["query"], 200)]
        s: dict[int, float] = defaultdict(float)
        for w, lst in ((0.7, dense), (0.3, bmr)):
            for rank, i in enumerate(lst):
                s[int(i)] += w / (60 + rank + 1)
        seen, pool = set(), []
        for i, _ in sorted(s.items(), key=lambda x: -x[1]):
            if chunks[i].key in seen:
                continue
            seen.add(chunks[i].key)
            pool.append(i)
            if len(pool) >= a.top:
                break
        pools.append(pool)
    base_ranked = [keys_from_idx(chunks, p) for p in pools]
    (RESULTS / "rerank_pools.json").write_text(json.dumps({
        "rows": rows, "instruction": RERANK_INSTRUCTION, "max_chars": a.max_chars,
        "pools": [[{"key": chunks[i].key, "text": chunks[i].text[: a.max_chars]} for i in p] for p in pools]}))
    out = {"set": a.set, "embedder": a.embedder, "top": a.top, "runs": [{"name": "no-rerank (hybrid pool order)", "metrics": score_rows(rows, base_ranked)}]}
    print(out["runs"][0]["name"], out["runs"][0]["metrics"]["all"], flush=True)
    pid = pid_on_port(8000)
    for model in a.models.split(","):
        omlx.unload_all()
        time.sleep(2)
        base = footprint_gb(pid)
        omlx.rerank(model, "warmup", ["x"])
        loaded = footprint_gb(pid)
        lat, ranked = [], []
        with PeakSampler(pid) as ps:
            for r, pool in zip(rows, pools):
                docs = [chunks[i].text[: a.max_chars] for i in pool]
                t = time.perf_counter()
                sc = omlx.rerank(model, r["query"], docs, instruction=RERANK_INSTRUCTION)
                lat.append(1000 * (time.perf_counter() - t))
                order = sorted(range(len(pool)), key=lambda j: -sc[j])
                ranked.append([chunks[pool[j]].key for j in order])
        run = {"name": f"rerank:{model}", "model": model, "metrics": score_rows(rows, ranked),
               "latency_ms_p50": round(percentile(lat, 50)), "latency_ms_p95": round(percentile(lat, 95)),
               "model_footprint_gb": round(loaded - base, 2), "omlx_peak_rss_gb": round(ps.peak_gb, 2)}
        out["runs"].append(run)
        print(run["name"], run["metrics"]["all"], "lat p50/p95", run["latency_ms_p50"], run["latency_ms_p95"], "footprint", run["model_footprint_gb"], flush=True)
    dest = RESULTS / f"bakeoff_rerank_{time.strftime('%Y%m%d-%H%M%S')}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("->", dest)


MEMORY_INSTRUCTION = "Given a user's question, retrieve past conversation turns that contain the answer"
LME = ROOT / "data/raw/longmemeval/longmemeval_s_cleaned.json"


def lme_subset(n_ku: int = 40, n_other: int = 20, seed: int = 7) -> list[dict]:
    """Seeded sample: knowledge-update questions (the superseded-fact case) + other answerable types."""
    import random
    d = json.loads(LME.read_text())
    rng = random.Random(seed)
    ku = [q for q in d if q["question_type"] == "knowledge-update"]
    others = [q for q in d if q["question_type"] != "knowledge-update" and "abs" not in q["question_id"]]
    rng.shuffle(ku)
    rng.shuffle(others)
    return ku[:n_ku] + others[:n_other]


def lme_rounds(sub: list[dict]) -> tuple[list[str], list[str]]:
    """Unique (round_text, session_id) over the subset's haystacks; a round = user turn + reply."""
    texts, sids, seen = [], [], set()
    for q in sub:
        for sid, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            if sid in seen:
                continue
            seen.add(sid)
            for t in sess:  # user turns carry the user's facts; production memories are short facts too
                if t["role"] != "user":
                    continue
                texts.append(f"[{date}] {t['content']}"[:600])
                sids.append(sid)
    return texts, sids


def run_memory(a) -> None:
    sub = lme_subset()
    texts, sids = lme_rounds(sub)
    sid_arr = np.array(sids)
    out = {"set": "longmemeval_s_cleaned subset", "n_queries": len(sub), "n_rounds": len(texts), "runs": []}
    rows = [{"type": q["question_type"], "relevant": q["answer_session_ids"]} for q in sub]
    pid = pid_on_port(8000)
    for model in a.models.split(","):
        omlx.unload_all()
        time.sleep(2)
        cache = RESULTS / f"emb_lme_{model}.npy"
        t = time.perf_counter()
        if cache.exists():
            doc = np.load(cache)
            idx_s = None
        else:
            doc = omlx.embed(model, texts, batch=a.batch)
            idx_s = time.perf_counter() - t
            np.save(cache, doc)
        qv = omlx.embed_queries(model, [q["question"] for q in sub], instruction=MEMORY_INSTRUCTION)
        full = doc.shape[1]
        for d in sorted({full, *[int(x) for x in a.dims.split(",") if x and int(x) < full]}, reverse=True):
            D = doc[:, :d] / np.linalg.norm(doc[:, :d], axis=1, keepdims=True)
            Q = qv[:, :d] / np.linalg.norm(qv[:, :d], axis=1, keepdims=True)
            ranked = []
            for qi, q in enumerate(sub):
                mask = np.isin(sid_arr, q["haystack_session_ids"])
                idx = np.nonzero(mask)[0]
                sims = D[idx] @ Q[qi]
                order = idx[np.argsort(-sims)]
                ranked.append([sids[i] for i in order])  # metrics dedup -> session ranking by best round
            run = {"name": f"memory-dense:{model}:{d}", "model": model, "dims": d,
                   "metrics": score_rows(rows, ranked), "index_s": round(idx_s, 1) if idx_s else None}
            out["runs"].append(run)
            print(run["name"], run["metrics"]["all"], "| knowledge-update", run["metrics"].get("knowledge-update"), flush=True)
    dest = RESULTS / f"bakeoff_memory_{time.strftime('%Y%m%d-%H%M%S')}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("->", dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--set", default="data/code_stratakinesis.jsonl")
    e.add_argument("--models", required=True)
    e.add_argument("--dims", default="1024,512")
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--no-cache", action="store_true")
    r = sub.add_parser("rerank")
    r.add_argument("--set", default="data/code_stratakinesis.jsonl")
    r.add_argument("--embedder", required=True)
    r.add_argument("--models", required=True)
    r.add_argument("--top", type=int, default=50)
    r.add_argument("--max-chars", type=int, default=2000)
    m = sub.add_parser("memory")
    m.add_argument("--models", required=True)
    m.add_argument("--dims", default="1024,512")
    m.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    {"embed": run_embed, "rerank": run_rerank, "memory": run_memory}[a.cmd](a)


if __name__ == "__main__":
    main()
