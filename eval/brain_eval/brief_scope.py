"""Brief scope: can a subagent's brief predict how much it will read? Real outcomes, not synthetic labels.

Data: every Claude Code subagent transcript on this Mac (~/.claude/projects/*/*/subagents/**/*.jsonl). The brief is the
agent's first user message; the outcome is what it then pulled into its context (characters of tool output, tool
calls). The 2026-12-13 stratakinesis session (196 subagents, 113M characters) is most of it. The prompts stay in
eval/data/raw/ (git-ignored: they are the user's sessions).

Scorers give P(scoped): high = the brief names files/lines/symbols/findings, so the agent shouldn't need to explore.
  heuristic   economy.brief_anchors: concrete anchors counted in the brief (instant; what the hook can always run)
  system1     the System 1 decision model, task_type "brief_scope" (in-process MLX: run with .venvs/omlx)
Metrics: AUROC of (1 - P(scoped)) for the expensive quartile (by characters); Spearman of P(scoped) vs characters; and
for the flag rule the hook would use (P < threshold): share of agents flagged, share of all characters they account for,
precision (flagged that were expensive).

  python -m brain_eval.brief_scope build
  python -m brain_eval.brief_scope score --scorer heuristic
  PYTHONPATH=../gateway HF_HUB_OFFLINE=1 ../.venvs/omlx/bin/python -m brain_eval.brief_scope score --scorer system1
  python -m brain_eval.brief_scope report
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data/raw/brief_scope.jsonl"
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent / "gateway"))


def _first_prompt(path: str) -> str | None:
    for line in open(path, errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("type") != "user":
            continue
        c = (e.get("message") or {}).get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            txt = " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
            if txt.strip():
                return txt
    return None


def _outcome(path: str) -> tuple[int, int, int]:
    chars = calls = reads = 0
    for line in open(path, errors="ignore"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        cont = (e.get("message") or {}).get("content") if isinstance(e.get("message"), dict) else None
        if not isinstance(cont, list):
            continue
        for b in cont:
            if b.get("type") == "tool_use":
                calls += 1
                reads += b.get("name") == "Read"
            elif b.get("type") == "tool_result" and b.get("content"):
                chars += len(json.dumps(b["content"]))
    return chars, calls, reads


def build() -> None:
    rows = []
    for f in glob.glob(os.path.expanduser("~/.claude/projects/*/*/subagents/**/*.jsonl"), recursive=True):
        prompt = _first_prompt(f)
        if not prompt or len(prompt) < 40:
            continue
        chars, calls, reads = _outcome(f)
        if calls == 0:        # answered from the brief alone (or a check like "say NO BRIEF"): no reading to predict
            continue
        rows.append({"id": Path(f).stem, "project": f.split("/projects/")[1].split("/")[0], "prompt": prompt[:6000],
                     "chars": chars, "calls": calls, "reads": reads})
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = {}
    for r in rows:
        by[r["project"]] = by.get(r["project"], 0) + 1
    print(json.dumps({"agents": len(rows), "by_project": by, "chars_total": sum(r["chars"] for r in rows)}))


def score(scorer: str) -> None:
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    t0 = time.perf_counter()
    if scorer == "heuristic":
        from brain.economy import brief_scope_heuristic
        scores = [brief_scope_heuristic(r["prompt"]) for r in rows]
    else:
        from brain.system1.backends import StartLuxMLXBackend
        from brain.system1.schema import build_brain_decision_questions
        cfg = json.loads((HERE.parent / "config/system1.json").read_text())
        be = StartLuxMLXBackend(model_id=cfg["model_id"], text_only=True)
        be.load()
        q = build_brain_decision_questions("brief_scope")
        temp = cfg.get("calibration_temperature")
        scores = []
        for r in rows:
            out = be.predict_questions({"user_request": r["prompt"], "available_context": ""}, q, none_check=False,
                                       temperature_override=temp)
            scores.append(float(out["answers"]["scoped"]["noul"]))
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"brief_scope_{scorer}.json").write_text(json.dumps({"scorer": scorer, "ms_per_brief": round(ms, 1),
                                                                     "scores": {r["id"]: s for r, s in zip(rows, scores, strict=True)}}))
    print(json.dumps({"scorer": scorer, "n": len(rows), "ms_per_brief": round(ms, 1)}))


def _auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _rank(a), _rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va and vb else float("nan")


def report(threshold: float = 0.5) -> dict:
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    q3 = sorted(r["chars"] for r in rows)[int(len(rows) * 0.75)]
    total = sum(r["chars"] for r in rows)
    out = {"agents": len(rows), "expensive_cutoff_chars": q3}
    for f in sorted(RESULTS.glob("brief_scope_*.json")):
        res = json.loads(f.read_text())
        s = res["scores"]
        rs = [r for r in rows if r["id"] in s]
        risk = [1 - s[r["id"]] for r in rs]
        exp = [r["chars"] >= q3 for r in rs]
        flagged = [r for r in rs if s[r["id"]] < threshold]
        out[res["scorer"]] = {
            "auroc_expensive": round(_auroc([x for x, e in zip(risk, exp, strict=True) if e],
                                            [x for x, e in zip(risk, exp, strict=True) if not e]), 3),
            "spearman_scope_vs_chars": round(_spearman([s[r["id"]] for r in rs], [r["chars"] for r in rs]), 3),
            "flagged_share": round(len(flagged) / max(1, len(rs)), 3),
            "flagged_chars_share": round(sum(r["chars"] for r in flagged) / max(1, total), 3),
            "flagged_precision": round(sum(r["chars"] >= q3 for r in flagged) / max(1, len(flagged)), 3),
            "ms_per_brief": res["ms_per_brief"],
        }
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score", "report"])
    ap.add_argument("--scorer", choices=["heuristic", "system1"], default="heuristic")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    {"build": build, "score": lambda: score(a.scorer), "report": lambda: report(a.threshold)}[a.cmd]()


if __name__ == "__main__":
    main()
