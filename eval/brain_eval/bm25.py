"""Small in-process BM25 (Okapi, k1=1.2, b=0.75) with code-aware tokenisation: identifiers are
kept whole AND split on snake_case/camelCase, so `validate_token` matches "validate token"."""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = frozenset("the a an of to in on for and or is are be by with what where how which does do this that it from as at".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text):
        lw = w.lower()
        parts = [p.lower() for chunk in w.split("_") for p in _CAMEL.findall(chunk)]
        if lw not in STOP:
            out.append(lw)
        out.extend(p for p in parts if p != lw and p not in STOP and len(p) > 1)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.post: dict[str, list[int]] = {}
        for i, t in enumerate(self.tf):
            for w in t:
                self.post.setdefault(w, []).append(i)

    def search(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for w in set(tokens(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.post[w]:
                f = self.tf[i][w]
                scores[i] = scores.get(i, 0.0) + idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
