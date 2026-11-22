"""Score the real code_context pipeline (brain.code.search.CodeContext.rank) on the code set.
Keys are compared on their SCIP descriptor (the part after the 4-field header), so ground truth from
the snapshot index matches whatever slug the gateway indexed the same snapshot under."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from brain.code.search import CodeContext

from .bakeoff import ROOT, RESULTS, load_set, score_rows
from .metrics import percentile


def desc(key: str) -> str:
    return key.split(" ", 4)[4] if key.startswith("scip-") and key.count(" ") >= 4 else key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/code_stratakinesis.jsonl")
    ap.add_argument("--repo", default="eval-stratakinesis")
    ap.add_argument("--label", default="code_context")
    a = ap.parse_args()
    rows = load_set(ROOT / a.set)
    cc = CodeContext(a.repo)
    ranked, lat, intents = [], [], {}
    expected_route = {"symbol": "definition", "callers": "callers", "locate": "search", "handled": "search"}
    route_ok = 0
    for r in rows:
        t = time.perf_counter()
        intent, hits = cc.rank(r["query"], k=100)
        route_ok += expected_route.get(r["type"]) == intent
        lat.append(1000 * (time.perf_counter() - t))
        intents[intent] = intents.get(intent, 0) + 1
        ranked.append([desc(h.key) for h in hits])
    rows_n = [dict(r, relevant=[desc(k) for k in r["relevant"]]) for r in rows]
    m = score_rows(rows_n, ranked)
    import os
    res = {"name": a.label, "repo": a.repo, "metrics": m, "intents": intents, "route_accuracy": round(route_ok / len(rows), 4),
           "config": {k: os.getenv(k) for k in ("BRAIN_CODE_ARMS", "BRAIN_CODE_RERANK", "BRAIN_CODE_GATE")},
           "latency_ms_p50": round(percentile(lat, 50), 1), "latency_ms_p95": round(percentile(lat, 95), 1)}
    print(json.dumps(res, indent=1))
    (RESULTS / f"code_context_{a.label}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
