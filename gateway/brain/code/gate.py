"""Sparse percentile gate before the cross-encoder, ported from MDEMG internal/retrieval/gate.go
(pinned 6aec4736): admit candidates scoring >= the within-call R-7 percentile, pull the best dropped
ones back up to MIN, demote the excess beyond MAX. Defaults p95 / MIN 15 / MAX 20 (MDEMG cfg)."""
from __future__ import annotations


def percentile_linear(sorted_asc: list[float], q: float) -> float:
    n = len(sorted_asc)
    if n == 0:
        return 0.0
    if n == 1 or q <= 0:
        return sorted_asc[0]
    if q >= 1:
        return sorted_asc[-1]
    idx = q * (n - 1)
    lo = int(idx)
    hi = lo + 1
    if hi >= n:
        return sorted_asc[-1]
    return sorted_asc[lo] + (idx - lo) * (sorted_asc[hi] - sorted_asc[lo])


def sparse_gate(items: list[tuple[str, float]], percentile: float = 0.95, min_active: int = 15,
                max_active: int = 20) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """items sorted desc by score. Returns (active, dropped)."""
    if not items:
        return [], []
    thr = percentile_linear(sorted(s for _, s in items), percentile)
    active = [it for it in items if it[1] >= thr]
    dropped = [it for it in items if it[1] < thr]
    if min_active > 0 and len(active) < min_active:
        dropped.sort(key=lambda x: -x[1])
        need = min(min_active - len(active), len(dropped))
        active += dropped[:need]
        dropped = dropped[need:]
    if max_active > 0 and len(active) > max_active:
        dropped = active[max_active:] + dropped
        active = active[:max_active]
    return active, dropped
