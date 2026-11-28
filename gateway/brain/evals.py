"""`brain eval`: run the eval suites on the real pipeline and, with --record, append one dated row per suite and set to
EVAL.md's self-eval table (the nightly job does this weekly, so a regression shows up as a row, not as a feeling).

  code    code_context on the frozen eval-stratakinesis snapshot (153 q): recall@10, nDCG@10, MRR, route accuracy
  recall  fused recall per repo with an eval/data/recall_<repo>.jsonl set, at the configured default preset
  docs    docs section search on eval/data/docs_<repo>.jsonl sets: hit@1/3/5, MRR
  usage   real usage: what recall/code_context returned vs what the session then opened or edited
Each suite runs as `python -m brain_eval.<module>` in ~/brain/eval; a suite that fails is reported, not fatal."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "brain"
EVAL_DIR = ROOT / "eval"
EVAL_MD = ROOT / "EVAL.md"
SECTION = "## Self-eval (automatic: `brain eval all --record`, weekly in the nightly job)"
HEADER = "| Date | Suite | Set | Result | p50 / p95 ms |\n|---|---|---|---|---|"
SUITES = ("code", "recall", "docs", "usage")
ALIAS_MIN_N = 20   # judgeable real code_context queries before the alias on/off comparison is worth a row


def _run(module: str, *args: str, timeout: int = 3600) -> list[dict]:
    r = subprocess.run([sys.executable, "-m", f"brain_eval.{module}", *args], cwd=EVAL_DIR, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{module} exit {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
    try:   # one pretty-printed document (eval_code_context) ...
        return [json.loads(r.stdout)]
    except json.JSONDecodeError:   # ... or one JSON object per line (recall_bench prints one per config)
        lines = [line for line in r.stdout.splitlines() if line.startswith("{")]
        if not lines:
            raise RuntimeError(f"{module}: no JSON in its output: {r.stdout.strip()[-300:]}") from None
        return [json.loads(line) for line in lines]


def suite_rows(suite: str, label: str = "cli") -> list[dict]:
    """[{suite, set, result, latency}] for one suite."""
    if suite == "code":
        d = _run("eval_code_context", "--label", label)[-1]
        m = d["metrics"]["all"]
        return [{"suite": "code", "set": "eval-stratakinesis 153 q",
                 "result": f"recall@10 {m['recall@10']:.3f} · nDCG@10 {m['ndcg@10']:.3f} · MRR {m['mrr']:.3f} · "
                           f"route {d['route_accuracy']:.2f}",
                 "latency": f"{d['latency_ms_p50']} / {d['latency_ms_p95']}"}]
    if suite == "recall":
        from .server import RECALL_PRESETS, _brain_cfg
        preset = _brain_cfg().get("recall_default", "balanced")
        gate, chars = RECALL_PRESETS[preset]
        out = []
        for f in sorted((EVAL_DIR / "data").glob("recall_*.jsonl")):
            repo = f.stem.removeprefix("recall_")
            n = sum(1 for line in f.open() if line.strip())
            m = _run("recall_bench", "--repo", repo, "--configs", f"{gate}:{chars}:1")[-1]
            out.append({"suite": "recall", "set": f"{repo} {n} q ({preset})",
                        "result": f"hit@1 {m['hit@1']:.2f} · hit@3 {m['hit@3']:.2f} · MRR {m['mrr']:.2f} · ceiling {m['ceiling']:.2f}",
                        "latency": f"{m['p50_ms']} / {m['p95_ms']}"})
        return out
    if suite == "docs":
        out = []
        for f in sorted((EVAL_DIR / "data").glob("docs_*.jsonl")):
            repo = f.stem.removeprefix("docs_")
            d = _run("eval_docs", "--repo", repo)[-1]   # summaries are in the index since 2026-11-28
            m, s = d["metrics"], d.get("with_summaries", {})
            out.append({"suite": "docs", "set": f"{repo} {m['n']} q",
                        "result": f"hit@1 {m['hit@1']:.2f} · hit@3 {m['hit@3']:.2f} · MRR {m['mrr']:.2f}"
                                  + (f" (summaries ablation: MRR {s['mrr']:.2f}, {s['nodes_summarised']} summarised)" if s else ""),
                        "latency": f"{m['p50_ms']} / -"})
        return out
    if suite == "usage":
        d = _run("usage_eval", "--days", "7", "--ablate", "aliases")[-1]
        m = d["all"]
        rows = [{"suite": "usage", "set": f"last 7 d, {m['judgeable']} of {m['activations']} retrievals judgeable",
                 "result": (f"used@1 {m['used@1']:.2f} · used@3 {m['used@3']:.2f} · used@any {m['used@any']:.2f} · MRR {m['mrr']:.2f}, "
                            f"{d['misses']} misses") if m["judgeable"] else "not enough logged usage yet",
                 "latency": "-"}]
        b = d.get("bundle") or {}
        if b.get("bodies_not_resent"):   # the session evidence bundle's effect (ROADMAP)
            rows.append({"suite": "usage", "set": "evidence bundle, last 7 d",
                         "result": f"{b['bodies_not_resent']} code bodies not resent ({b['lines_saved']} lines)", "latency": "-"})
        ab = d.get("ablation") or {}
        off, on = ab.get("aliases=0", {}), ab.get("aliases=1", {})
        if off.get("n", 0) >= ALIAS_MIN_N:   # the alias map's re-test on real usage (ROADMAP)
            rows.append({"suite": "usage", "set": f"code_context aliases off vs on, {off['n']} real queries",
                         "result": f"used@1 {off['used@1']:.2f} vs {on['used@1']:.2f} · "
                                   f"used@any {off['used@any']:.2f} vs {on['used@any']:.2f}",
                         "latency": "-"})
        return rows
    raise ValueError(suite)


def record(rows: list[dict]) -> None:
    text = EVAL_MD.read_text() if EVAL_MD.exists() else "# EVAL\n"
    if SECTION not in text:
        text = text.rstrip("\n") + f"\n\n{SECTION}\n\n{HEADER}\n"
    today = dt.date.today().isoformat()
    new = "".join(f"| {today} | {r['suite']} | {r['set']} | {r['result']} | {r['latency']} |\n" for r in rows)
    head, sep, tail = text.partition(SECTION)
    # rows go at the end of the section's table (the section is the last one written by this function)
    EVAL_MD.write_text(head + sep + tail.rstrip("\n") + "\n" + new)


def run(suites: list[str], label: str = "cli", do_record: bool = False) -> list[dict]:
    rows: list[dict] = []
    for s in suites:
        try:
            rows += suite_rows(s, label)
        except Exception as e:
            rows.append({"suite": s, "set": "-", "result": f"FAILED: {str(e)[:200]}", "latency": "-"})
    if do_record:
        record(rows)
    return rows
