"""System 1 routing on REAL queries: how often would brain_prepare skip retrieval for a query an agent actually sent?

Every query in brain.activations from a real session (recall / code_context / brain_prepare) was a request for
retrieval: the agent asked brain because it needed context. A routing plan that runs no code, memory or docs arm for
it ("skip") is a wrong skip, and the most expensive System 1 mistake, because the agent silently gets nothing. Also
reported: the intent and GraphKV-op spread, mean confidence, the escalation rate, and the per-query latency.

  PYTHONPATH=../gateway HF_HUB_OFFLINE=1 ../.venvs/omlx/bin/python -m brain_eval.route_real
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "gateway"))


def main() -> None:
    import subprocess
    from brain.system1.backends import StartLuxMLXBackend
    from brain.system1.engine import System1DecisionEngine, load_config
    from brain.system1.router import guard_plan, validate_graphkv_policy

    # psql, not psycopg: this runs in the MLX venv (.venvs/omlx), which has no Postgres driver
    sql = ("SELECT json_agg(t) FROM (SELECT DISTINCT ON (query) tool, repo, query FROM brain.activations "
           "WHERE session_id IS NOT NULL AND session_id NOT LIKE 'pytest%' AND tool IN ('recall','code_context','brain_prepare') "
           "AND length(query) > 3 ORDER BY query, ts DESC) t")
    out_json = subprocess.run(["psql", "-d", "brain", "-Atc", sql], capture_output=True, text=True, check=True).stdout.strip()
    rows = [(r["tool"], r["repo"], r["query"]) for r in json.loads(out_json or "[]")]
    cfg = load_config()
    be = StartLuxMLXBackend(model_id=cfg["model_id"], text_only=True)
    t0 = time.perf_counter()
    be.load()
    load_ms = (time.perf_counter() - t0) * 1000
    eng = System1DecisionEngine(cfg, inproc_backend=be)
    out, lat = [], []
    for tool, repo, q in rows:
        t = time.perf_counter()
        res = eng.predict(q, available_context=f"repo={repo}" if repo else "", task_type="routing")
        lat.append((time.perf_counter() - t) * 1000)
        raw_plan = validate_graphkv_policy(res, repo, q)
        plan = guard_plan(raw_plan, res)
        skip = not (plan.run_code or plan.run_memories or plan.run_docs)
        raw_skip = not (raw_plan.run_code or raw_plan.run_memories or raw_plan.run_docs)
        out.append({"tool": tool, "repo": repo, "query": q[:160], "intent": res["intent"], "op": res["graphkv_operation"],
                    "conf": round(res["confidence"], 3), "esc": res["requires_escalation"], "skip": skip, "raw_skip": raw_skip,
                    "model": res["model"]})
    n = len(out) or 1
    lat.sort()
    summary = {
        "real_queries": len(out),
        "wrong_skips_unguarded": sum(o["raw_skip"] for o in out),
        "wrong_skips": sum(o["skip"] for o in out),
        "wrong_skip_rate": round(sum(o["skip"] for o in out) / n, 3),
        "escalation_rate": round(sum(o["esc"] for o in out) / n, 3),
        "mean_confidence": round(sum(o["conf"] for o in out) / n, 3),
        "fallbacks": sum(o["model"] == "heuristic-fallback" for o in out),
        "intents": dict(collections.Counter(o["intent"] for o in out).most_common(8)),
        "ops": dict(collections.Counter(o["op"] for o in out).most_common(8)),
        "load_ms": round(load_ms), "p50_ms": round(lat[len(lat) // 2]) if lat else None,
        "p95_ms": round(lat[int(len(lat) * 0.95)]) if lat else None,
        "skipped_examples": [o["query"] for o in out if o["skip"]][:8],
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/route_real.json").write_text(json.dumps({"summary": summary, "rows": out}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
