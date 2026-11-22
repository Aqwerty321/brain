"""Hebbian co-activation learning, ported from MDEMG internal/learning/service.go (pinned 6aec4736).

Faithful pure functions (with MDEMG's own test vectors in tests/test_learning.py):
  hebbian_weight_update  service.go:1252  w' = wmax*tanh(((1-mu)*w + eta*ai*aj)/wmax), clamped at wmin
  phase_multiplier       service.go:246   eta schedule by edge count: 0 -> x2, <10k -> x1, <50k -> x0.5, else x0.25
  path_prefix_similarity service.go:271   same dir 0.8, same top-level dir 0.5, else 0
  decayed_weight         service.go:1297  w * (1 - d/sqrt(evidence*surprise))^days (floor 0.01 factor), d=0.05/day

Change vs MDEMG (deliberate, see docs/code-layer.md): activations come from what Claude actually
used (edited 1.0, read 0.7) within a session window, not from co-retrieval, so the graph does not
reinforce its own retrieval mistakes. Pairs are capped at 200 per update, ranked by ai*aj
(MDEMG: activation >= 0.20, cap 200)."""
from __future__ import annotations

import math
from itertools import combinations

ETA, MU, WMIN, WMAX = 0.02, 0.01, 0.0, 1.0
MIN_ACTIVATION, MAX_PAIRS = 0.20, 200
SAME_DIR_ETA_MULT = 1.2           # MDEMG cfg:4939 same-directory eta multiplier
INITIAL_WEIGHT, SURPRISE = 0.10, 1.0
DECAY_PER_DAY, PRUNE_BELOW = 0.05, 0.05


def hebbian_weight_update(w: float, ai: float, aj: float, eta: float = ETA, mu: float = MU,
                          wmin: float = WMIN, wmax: float = WMAX) -> float:
    new_w = (1 - mu) * w + eta * (ai * aj)
    if new_w < wmin:
        return wmin
    return wmax * math.tanh(new_w / wmax)


def phase_multiplier(edge_count: int, cold: float = 2.0, learning: float = 1.0, warm: float = 0.5, sat: float = 0.25) -> float:
    if edge_count == 0:
        return cold
    if edge_count < 10_000:
        return learning
    if edge_count < 50_000:
        return warm
    return sat


def path_prefix_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    dir_a = a[: a.rindex("/")] if "/" in a[1:] else a
    dir_b = b[: b.rindex("/")] if "/" in b[1:] else b
    if dir_a == dir_b:
        return 0.8
    top_a = a[: a.index("/")] if "/" in a[1:] else a
    top_b = b[: b.index("/")] if "/" in b[1:] else b
    if top_a == top_b and top_a:
        return 0.5
    return 0.0


def decayed_weight(w: float, days: float, evidence: int = 1, surprise: float = SURPRISE, per_day: float = DECAY_PER_DAY) -> float:
    if days <= 0:
        return w
    factor = 1.0 - per_day / math.sqrt(max(evidence, 1) * surprise)
    if factor <= 0:
        factor = 0.01
    return w * factor ** days


def reinforce(conn, repo: str, activations: dict[str, tuple[float, str]]) -> int:
    """activations: {symbol_key: (activation, path)}. Upserts 'coactivated' edges both ways. Returns pairs updated."""
    nodes = [(k, a, p) for k, (a, p) in activations.items() if a >= MIN_ACTIVATION]
    pairs = sorted(combinations(nodes, 2), key=lambda x: -(x[0][1] * x[1][1]))[:MAX_PAIRS]
    if not pairs:
        return 0
    edge_count = conn.execute("SELECT count(*) FROM code.edges WHERE repo=%s AND kind='coactivated'", (repo,)).fetchone()[0]
    eta_base = ETA * phase_multiplier(edge_count)
    existing = {(s, d): (w, ev) for s, d, w, ev in conn.execute(
        "SELECT src, dst, weight, evidence FROM code.edges WHERE repo=%s AND kind='coactivated' AND src = ANY(%s) AND dst = ANY(%s)",
        (repo, [n[0] for n in nodes], [n[0] for n in nodes])).fetchall()}
    rows = []
    for (ki, ai, pi), (kj, aj, pj) in pairs:
        eta = eta_base * (SAME_DIR_ETA_MULT if path_prefix_similarity(pi, pj) >= 0.8 else 1.0)
        for s, d in ((ki, kj), (kj, ki)):
            w, ev = existing.get((s, d), (INITIAL_WEIGHT * SURPRISE, 0))
            rows.append((repo, s, d, hebbian_weight_update(w, ai, aj, eta=eta), ev + 1))
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO code.edges (repo, src, dst, kind, weight, count, evidence, last_activated)
               VALUES (%s,%s,%s,'coactivated',%s,1,%s,now())
               ON CONFLICT (repo, src, dst, kind) DO UPDATE SET weight=EXCLUDED.weight, evidence=EXCLUDED.evidence,
                 count=code.edges.count+1, last_activated=now()""", rows)
    return len(pairs)


def prune(conn, repo: str) -> int:
    """Nightly: delete coactivated edges whose decayed weight fell below the threshold (skip last 24h)."""
    return conn.execute(
        """DELETE FROM code.edges WHERE repo=%s AND kind='coactivated' AND last_activated < now() - interval '24 hours'
             AND weight * power(greatest(1.0 - %s / sqrt(greatest(evidence,1) * %s), 0.01),
                                extract(epoch from now() - last_activated) / 86400.0) < %s""",
        (repo, DECAY_PER_DAY, SURPRISE, PRUNE_BELOW)).rowcount
