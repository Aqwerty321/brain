"""Retrieval metrics over ranked id lists with graded or binary relevance (ids are symbol keys
or memory ids). All metrics are per query; aggregate with mean()."""
from __future__ import annotations

import math
from collections.abc import Sequence


def dedup(ranked: Sequence[str]) -> list[str]:
    seen, out = set(), []
    for r in ranked:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    return len(set(dedup(ranked)[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    return 1.0 if set(dedup(ranked)[:k]) & relevant else 0.0


def mrr(ranked: Sequence[str], relevant: set[str], k: int | None = None) -> float:
    for i, r in enumerate(dedup(ranked)[: k or None], start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str] | dict[str, float], k: int = 10) -> float:
    gains = relevant if isinstance(relevant, dict) else {r: 1.0 for r in relevant}
    if not gains:
        return 0.0
    dcg = sum(gains.get(r, 0.0) / math.log2(i + 1) for i, r in enumerate(dedup(ranked)[:k], start=1))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        return float("nan")
    xs = sorted(values)
    pos = (len(xs) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")
