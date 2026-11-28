"""Real-usage eval: replay what brain returned (brain.activations) against what the session then actually opened or
edited (brain.evidence_use) in the next WINDOW minutes. Ground truth comes from real work, not a synthetic set.

  judgeable   an activation that returned file-bearing items (code spans, docs) and was followed by reads/edits
  used@k      a top-k item's file was read or edited afterwards;  MRR over the first used item
  misses      judgeable activations where nothing returned was used: (query, what was opened instead) -> the
              material to grow the synthetic sets from

`--ablate aliases` re-runs the judgeable code_context queries with query-alias expansion off and on (BRAIN_CODE_ALIASES)
and scores both against the same ground truth: the alias map's re-test on real usage (ROADMAP).

  python -m brain_eval.usage_eval [--days 30] [--window 10] [--ablate aliases] [--misses]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from brain.db import connect

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _same(a: str, b: str) -> bool:
    """Path match, tolerant of rows recorded relative to a subdirectory before 2026-11-28."""
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def item_path(item: dict, doc_paths: dict[str, str]) -> str | None:
    if item.get("layer") == "code" and ":" in (item.get("id") or ""):
        return item["id"].rsplit(":", 1)[0]
    if item.get("layer") == "docs" and ":" in (item.get("id") or ""):
        return doc_paths.get(item["id"].split(":", 1)[0])
    return None   # memories carry no file


def first_used(paths: list[str | None], used: set[str]) -> int | None:
    for i, p in enumerate(paths, start=1):
        if p and any(_same(p, u) for u in used):
            return i
    return None


def collect(days: int, window_min: int) -> list[dict]:
    rows: list[dict] = []
    with connect() as conn:
        doc_paths = {str(i): p for i, p in conn.execute("SELECT id, rel_path FROM docs.documents WHERE rel_path IS NOT NULL")}
        acts = conn.execute(
            "SELECT id, ts, session_id, tool, repo, query, items FROM brain.activations WHERE session_id IS NOT NULL "
            "AND session_id NOT LIKE 'pytest-%%' AND ts > now() - make_interval(days => %s) ORDER BY ts", (days,)).fetchall()
        for aid, ts, sid, tool, repo, query, items in acts:
            used = {r[0] for r in conn.execute(
                "SELECT DISTINCT path FROM brain.evidence_use WHERE session_id=%s AND action IN ('read','edit') "
                "AND ts > %s AND ts <= %s + make_interval(mins => %s) AND path IS NOT NULL", (sid, ts, ts, window_min))}
            paths = [item_path(it, doc_paths) for it in (items or [])]
            rows.append({"id": aid, "tool": tool, "repo": repo, "query": query, "paths": paths, "used": sorted(used),
                         "bundle": [it for it in (items or []) if it.get("layer") == "bundle"],
                         "judgeable": bool(used) and any(paths), "first": first_used(paths, used)})
    return rows


def metrics(rows: list[dict]) -> dict:
    j = [r for r in rows if r["judgeable"]]
    n = len(j) or 1
    return {"activations": len(rows), "judgeable": len(j),
            **{f"used@{k}": round(sum(1 for r in j if r["first"] and r["first"] <= k) / n, 3) for k in (1, 3)},
            "used@any": round(sum(1 for r in j if r["first"]) / n, 3),
            "mrr": round(sum(1 / r["first"] for r in j if r["first"]) / n, 3)}


def ablate_aliases(rows: list[dict]) -> dict:
    """Re-run judgeable code_context queries with aliases off/on; score each against the same files used."""
    from brain.code.search import CodeContext
    out = {}
    j = [r for r in rows if r["judgeable"] and r["tool"] == "code_context" and r["repo"]]
    for flag in ("0", "1"):
        os.environ["BRAIN_CODE_ALIASES"] = flag
        firsts = []
        for r in j:
            text = CodeContext(r["repo"]).query(r["query"])
            paths = [line.split()[3].rsplit(":", 1)[0] for line in text.splitlines() if line.startswith("[") and len(line.split()) > 3]
            firsts.append(first_used(paths, set(r["used"])))
        n = len(j) or 1
        out[f"aliases={flag}"] = {"n": len(j), "used@1": round(sum(1 for f in firsts if f == 1) / n, 3),
                                  "used@any": round(sum(1 for f in firsts if f) / n, 3)}
    os.environ.pop("BRAIN_CODE_ALIASES", None)
    return out


def run(days: int = 30, window_min: int = 10, ablate: str | None = None) -> dict:
    rows = collect(days, window_min)
    by_tool = defaultdict(list)
    for r in rows:
        by_tool[r["tool"]].append(r)
    bundle = [it["id"].split(":") for r in rows for it in r.get("bundle", [])]
    res = {"name": f"usage (last {days} d, {window_min} min window)", "all": metrics(rows),
           "bundle": {"bodies_not_resent": sum(int(b[1]) for b in bundle), "lines_saved": sum(int(b[2]) for b in bundle)},
           "by_tool": {t: metrics(rs) for t, rs in sorted(by_tool.items())},
           "misses": [{"tool": r["tool"], "query": r["query"][:160], "returned": [p for p in r["paths"] if p][:3],
                       "opened": r["used"][:5]} for r in rows if r["judgeable"] and not r["first"]]}
    if ablate == "aliases":
        res["ablation"] = ablate_aliases(rows)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--ablate", choices=["aliases"])
    ap.add_argument("--misses", action="store_true")
    a = ap.parse_args()
    res = run(a.days, a.window, a.ablate)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"usage_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(res, indent=1))
    if not a.misses:
        res = {k: v for k, v in res.items() if k != "misses"} | {"misses": len(res["misses"])}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
