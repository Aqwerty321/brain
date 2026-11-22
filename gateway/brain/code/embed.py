"""Dense vectors for code chunks (pgvector halfvec), added once the embedder is locked.

- Column `code.chunks.emb halfvec(D)` + partial HNSW index (cosine) on current rows.
- Embedding reuse by content: a chunk whose text hash already has a vector (older version of the
  same text, e.g. after a file edit elsewhere) copies it instead of re-embedding.
- Batches are length-sorted (2.5x faster on oMLX, see EVAL.md)."""
from __future__ import annotations

import time

import httpx
import numpy as np

from ..db import connect
from ..models import cfg


def ensure_column(dims: int) -> None:
    with connect(autocommit=True) as conn:
        row = conn.execute(
            """SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a
               WHERE a.attrelid = 'code.chunks'::regclass AND a.attname = 'emb' AND NOT a.attisdropped""").fetchone()
        if row is None:
            conn.execute(f"ALTER TABLE code.chunks ADD COLUMN emb halfvec({int(dims)})")
        elif row[0] != f"halfvec({int(dims)})":
            raise RuntimeError(f"code.chunks.emb is {row[0]}, config wants halfvec({dims}); run `brain rebuild --embeddings`")
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_emb_hnsw ON code.chunks USING hnsw (emb halfvec_cosine_ops) "
                     "WITH (m = 16, ef_construction = 64) WHERE valid_to IS NULL")


def _embed_sync(client: httpx.Client, texts: list[str], batch: int = 32) -> np.ndarray:
    c = cfg()["embedder"]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list = [None] * len(texts)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        r = client.post("/v1/embeddings", json={"model": c["model"], "input": [texts[j] for j in idx], "dimensions": c["dims"]})
        r.raise_for_status()
        for d in r.json()["data"]:
            out[idx[d["index"]]] = d["embedding"]
    arr = np.asarray(out, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr


def embed_repo(slug: str, verbose: bool = True) -> dict:
    dims = cfg()["embedder"]["dims"]
    ensure_column(dims)
    t0 = time.perf_counter()
    with connect() as conn:
        # 1) reuse vectors by identical text hash
        reused = conn.execute(
            """UPDATE code.chunks c SET emb = o.emb FROM (
                 SELECT DISTINCT ON (content_sha256) content_sha256, emb FROM code.chunks
                 WHERE emb IS NOT NULL ORDER BY content_sha256, id DESC) o
               WHERE c.repo=%s AND c.valid_to IS NULL AND c.emb IS NULL AND c.content_sha256 = o.content_sha256""",
            (slug,)).rowcount
        todo = conn.execute("SELECT id, text FROM code.chunks WHERE repo=%s AND valid_to IS NULL AND emb IS NULL ORDER BY id",
                            (slug,)).fetchall()
        conn.commit()
    done = 0
    with httpx.Client(base_url=cfg()["omlx"], timeout=600) as client:
        for i in range(0, len(todo), 512):
            part = todo[i : i + 512]
            vecs = _embed_sync(client, [t for _, t in part])
            with connect() as conn, conn.cursor() as cur:
                cur.executemany("UPDATE code.chunks SET emb = %s::halfvec WHERE id = %s",
                                [("[" + ",".join(f"{x:.6f}" for x in v) + "]", cid) for (cid, _), v in zip(part, vecs)])
            done += len(part)
            if verbose:
                print(f"  embedded {done}/{len(todo)}", flush=True)
    res = {"repo": slug, "reused": reused, "embedded": done, "seconds": round(time.perf_counter() - t0, 1)}
    if verbose:
        print(res)
    return res


def dense_search(conn, slug: str, qvec: np.ndarray, k: int = 100) -> list[int]:
    vec = "[" + ",".join(f"{x:.6f}" for x in qvec) + "]"
    conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
    conn.execute("SET LOCAL hnsw.ef_search = 200")
    rows = conn.execute(
        "SELECT id FROM code.chunks WHERE repo=%s AND valid_to IS NULL AND emb IS NOT NULL ORDER BY emb <=> %s::halfvec LIMIT %s",
        (slug, vec, k)).fetchall()
    return [r[0] for r in rows]


def query_vector(query: str) -> np.ndarray:
    """Sync query embedding with the code instruction (LRU-cached in-process)."""
    return _qvec_cached(query)


from functools import lru_cache  # noqa: E402


@lru_cache(maxsize=4096)
def _qvec_cached(query: str) -> np.ndarray:
    c = cfg()
    text = c["embedder"]["query_format"].format(instruction=c["instructions"]["code_query"], query=query)
    with httpx.Client(base_url=c["omlx"], timeout=60) as client:
        return _embed_sync(client, [text])[0]
