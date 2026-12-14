"""Compact BM25 (Okapi k1=1.2, b=0.75) as a precomputed sparse weight matrix.

W[d, t] = idf(t) * tf*(k1+1) / (tf + k1*(1-b+b*len_d/avg)); score(q) = W[:, q_terms].sum(1).
Memory ~8 bytes per (doc, term) pair (float32 + int32 index): ~64 MB for 100k chunks. Persisted
as .npz next to the DB (derived artifact; rebuildable from code.chunks)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .text import tokens


class BM25Index:
    def __init__(self, W: sparse.csc_matrix, vocab: dict[str, int], ids: list[str]):
        self.W, self.vocab, self.ids = W, vocab, ids

    @classmethod
    def build(cls, docs: list[str], ids: list[str], k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        vocab: dict[str, int] = {}
        rows, cols, tfs, lens = [], [], [], []
        for d, text in enumerate(docs):
            tf = Counter(tokens(text))
            lens.append(sum(tf.values()))
            for term, f in tf.items():
                rows.append(d)
                cols.append(vocab.setdefault(term, len(vocab)))
                tfs.append(f)
        n = len(docs)
        rows_a, cols_a, tf_a = np.asarray(rows, np.int32), np.asarray(cols, np.int32), np.asarray(tfs, np.float32)
        df = np.bincount(cols_a, minlength=len(vocab)).astype(np.float32)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        lens_a = np.asarray(lens, np.float32)
        avg = float(lens_a.mean()) if n else 1.0
        norm = k1 * (1 - b + b * lens_a[rows_a] / max(avg, 1e-9))
        w = idf[cols_a] * tf_a * (k1 + 1) / (tf_a + norm)
        W = sparse.csc_matrix((w, (rows_a, cols_a)), shape=(n, len(vocab)), dtype=np.float32)
        return cls(W, vocab, list(ids))

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        import os
        qt = tokens(query)
        if os.getenv("BRAIN_CODE_ALIASES") == "1":
            from .text import expand_query_tokens
            qt = expand_query_tokens(qt)
        cols = sorted({self.vocab[t] for t in qt if t in self.vocab})
        if not cols:
            return []
        scores = np.asarray(self.W[:, cols].sum(axis=1)).ravel()
        k = min(k, int((scores > 0).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        import os
        import threading
        path.parent.mkdir(parents=True, exist_ok=True)
        npz_path = path.with_suffix(".npz")
        json_path = path.with_suffix(".json")
        suffix = f".tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_npz = path.parent / (npz_path.name + suffix)
        tmp_json = path.parent / (json_path.name + suffix)
        try:
            with open(tmp_npz, "wb") as f:
                sparse.save_npz(f, self.W)
            tmp_json.write_text(json.dumps({"vocab": self.vocab, "ids": self.ids}))
            os.replace(tmp_npz, npz_path)
            os.replace(tmp_json, json_path)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        W = sparse.load_npz(path.with_suffix(".npz")).tocsc()
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(W, meta["vocab"], meta["ids"])
