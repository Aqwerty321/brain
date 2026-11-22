"""Personalized PageRank over the code graph (HippoRAG-2 style), seeded from first-stage hits.

The subgraph is the seeds plus their 2-hop neighbourhood over structural and associative edges
(calls/references/implements/contains, co-change between files, learned co-activation). Edge-type
weights favour "uses" relations; edges are symmetrised (a caller is relevant to its callee and vice
versa) and degree-normalised. Power iteration, alpha (restart) 0.15, <= 30 steps. Deterministic, no
LLM, typically < 20 ms on a 2-hop neighbourhood."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse

EDGE_W = {"calls": 1.0, "references": 0.6, "implements": 0.8, "contains": 0.5, "cochanged": 0.4,
          "coactivated": 0.8, "semantic": 0.5}


def neighbourhood(conn, repo: str, seeds: list[str], hops: int = 2, cap: int = 4000) -> list[tuple[str, str, str, float]]:
    frontier, seen = set(seeds), set(seeds)
    edges: dict[tuple[str, str, str], float] = {}
    for _ in range(hops):
        if not frontier:
            break
        rows = conn.execute(
            """SELECT src, dst, kind, weight FROM code.edges
               WHERE repo=%s AND kind = ANY(%s) AND (src = ANY(%s) OR dst = ANY(%s)) LIMIT %s""",
            (repo, list(EDGE_W), list(frontier), list(frontier), cap)).fetchall()
        nxt = set()
        for s, d, k, w in rows:
            edges[(s, d, k)] = float(w)
            for n in (s, d):
                if n not in seen:
                    seen.add(n)
                    nxt.add(n)
        frontier = nxt
        if len(seen) > cap:
            break
    return [(s, d, k, w) for (s, d, k), w in edges.items()]


def personalized_pagerank(edges: list[tuple[str, str, str, float]], seeds: dict[str, float],
                          alpha: float = 0.15, iters: int = 30, tol: float = 1e-6) -> dict[str, float]:
    nodes = sorted({n for e in edges for n in e[:2]} | set(seeds))
    if not nodes:
        return {}
    ix = {n: i for i, n in enumerate(nodes)}
    w_acc: dict[tuple[int, int], float] = defaultdict(float)
    for s, d, k, w in edges:
        ew = EDGE_W.get(k, 0.3) * (w if k in ("coactivated", "semantic", "cochanged") else 1.0)
        a, b = ix[s], ix[d]
        w_acc[(a, b)] += ew
        w_acc[(b, a)] += ew  # symmetrise: callers and callees are both relevant
    n = len(nodes)
    if w_acc:
        rows, cols = zip(*w_acc.keys())
        A = sparse.csr_matrix((list(w_acc.values()), (rows, cols)), shape=(n, n), dtype=np.float64)
    else:
        A = sparse.csr_matrix((n, n), dtype=np.float64)
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    out_deg[out_deg == 0] = 1.0
    P = sparse.diags(1.0 / out_deg) @ A  # row-stochastic
    p = np.zeros(n)
    for k, v in seeds.items():
        if k in ix:
            p[ix[k]] = max(v, 0.0)
    if p.sum() == 0:
        return {}
    p /= p.sum()
    r = p.copy()
    PT = P.T.tocsr()
    for _ in range(iters):
        r_new = alpha * p + (1 - alpha) * (PT @ r)
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return {nodes[i]: float(r[i]) for i in np.argsort(-r)}
