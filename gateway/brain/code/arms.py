"""Optional lexical retrieval arms for the code layer, selectable for ablation.

  bm25      our sparse-matrix BM25 (brain.code.bm25), code-aware tokens        [default]
  bm25s     the bm25s library (Lucene variant) over the same code-aware tokens
  chargram  TF-IDF over character n-grams (char_wb 3-5, sublinear tf) of each chunk's header +
            signature/doc lines: morphology/partial-identifier matching (handled~handler,
            validate~validation, b2Contact~contact) without stemming rules

Indexes are built lazily per repo from code.chunks (current rows) and cached in-process.
Selection/weights: BRAIN_CODE_ARMS="bm25:0.5,symbol:0.5[,chargram:0.3][,bm25s:0.5]".
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

from ..db import connect
from .text import tokens

_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], object] = {}

DEFAULT_ARMS = "bm25:0.5,symbol:0.5,dense:0.5"  # measured winner (EVAL.md end-to-end table), locked 2026-11-22


def arm_weights() -> dict[str, float]:
    spec = os.getenv("BRAIN_CODE_ARMS", DEFAULT_ARMS)
    out = {}
    for part in spec.split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = float(v)
    return out


def _chunks(slug: str) -> tuple[list[str], list[str]]:
    with connect() as conn:
        rows = conn.execute("SELECT id, text FROM code.chunks WHERE repo=%s AND valid_to IS NULL ORDER BY id", (slug,)).fetchall()
    return [str(r[0]) for r in rows], [r[1] for r in rows]


def _index_version(slug: str) -> str:
    with connect() as conn:
        row = conn.execute("SELECT indexed_at FROM code.repos WHERE slug=%s", (slug,)).fetchone()
    return str(row[0]) if row else ""


class Bm25sArm:
    def __init__(self, slug: str):
        import bm25s
        ids, texts = _chunks(slug)
        self.ids = ids
        self.retriever = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
        self.retriever.index([tokens(t) or ["_"] for t in texts], show_progress=False)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        q = tokens(query)
        if not q:
            return []
        try:
            docs, scores = self.retriever.retrieve([q], k=min(k, len(self.ids)), show_progress=False)
        except Exception:
            return []
        return [(self.ids[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]


_HEADER = re.compile(r"^# .*$", re.M)


def _chargram_text(chunk: str) -> str:
    """Header (path :: qualname) + the first ~12 lines (signature, docstring head): where intent words live."""
    lines = chunk.splitlines()
    return "\n".join(lines[:13])


class CharGramArm:
    def __init__(self, slug: str):
        from sklearn.feature_extraction.text import TfidfVectorizer
        ids, texts = _chunks(slug)
        self.ids = ids
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2,
                                   max_features=300_000, lowercase=True, dtype=np.float32)
        self.M = self.vec.fit_transform([_chargram_text(t) for t in texts]).tocsr()

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        q = self.vec.transform([query])
        if q.nnz == 0:
            return []
        scores = (self.M @ q.T).toarray().ravel()
        k = min(k, int((scores > 0).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top]


ARM_CLASSES = {"bm25s": Bm25sArm, "chargram": CharGramArm}


def get_arm(name: str, slug: str):
    ver = _index_version(slug)
    key = (name, slug)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None and getattr(cached, "_ver", None) == ver:
            return cached
    arm = ARM_CLASSES[name](slug)
    arm._ver = ver
    with _LOCK:
        _CACHE[key] = arm
    return arm
