"""Reproducible System 1 Benchmark Harness (Dimensions A–E: Accuracy, Calibration, Robustness, Latency, Memory).

Runs each candidate model in an isolated subprocess (fresh process -> exact RSS/MLX unified-memory & cold/warm
measurements without cross-model contamination) over identical inputs from eval/data/system1/.

Usage (must run MLX workers inside .venvs/omlx/bin/python):
  .venvs/omlx/bin/python eval/brain_eval/bench_system1.py --compare
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gateway"))

from brain.system1.backends import (  # noqa: E402
    KevMLXBackend,
    StartLuxMLXBackend,
    current_rss_mb,
    mlx_memory_stats_mb,
    peak_rss_mb,
)
from brain.system1.schema import (  # noqa: E402
    AGENT_DECISIONS,
    GRAPHKV_OPS,
    INTENT_CLASSES,
    build_brain_decision_questions,
    build_brain_decision_state,
)

DATA_DIR = ROOT / "eval" / "data" / "system1"
RESULTS_DIR = ROOT / "eval" / "results"


CANDIDATES = {
    "startlux-4b-instant-4bit-text": {
        "kind": "startlux",
        "model_id": "startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit",
        "text_only": True,
    },
    "startlux-4b-instant-4bit-vlm": {
        "kind": "startlux",
        "model_id": "startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit",
        "text_only": False,
    },
    "startlux-4b-instant-8bit-text": {
        "kind": "startlux",
        "model_id": "startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-8bit",
        "text_only": True,
    },
    "kev-4b-mixed-4bit": {
        "kind": "kev",
        "model_id": "AbstractFramework/kev-4b-mlx-4bit",
        "text_only": True,
    },
    "kev-4b-8bit": {
        "kind": "kev",
        "model_id": "AbstractFramework/kev-4b-mlx-8bit",
        "text_only": True,
    },
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> tuple[float, dict[str, dict[str, float]]]:
    per: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        support = sum(1 for t in y_true if t == lb)
        per[lb] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": support}
        if support > 0:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per


def compute_ece(confs: list[float], correct: list[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == n_bins - 1 and c == 1.0))]
        if not idx:
            continue
        avg_c = sum(confs[i] for i in idx) / len(idx)
        avg_a = sum(correct[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_a - avg_c)
    return round(ece, 4)


def compute_multiclass_brier(probs_list: list[dict[str, float]], y_true: list[str]) -> float:
    if not probs_list:
        return 0.0
    total = 0.0
    for probs, yt in zip(probs_list, y_true):
        total += sum(((1.0 if k == yt else 0.0) - v) ** 2 for k, v in probs.items())
    return round(total / len(probs_list), 4)


def coverage_at_accuracy(confs: list[float], correct: list[int], target_acc: float = 0.90) -> tuple[float, float]:
    """Max automation share (coverage) achieving >= target_acc among accepted predictions, plus threshold."""
    pairs = sorted(zip(confs, correct), key=lambda x: -x[0])
    if not pairs:
        return 0.0, 1.0
    best_cov, best_thr = 0.0, 1.0
    hits = 0
    for i, (c, ok) in enumerate(pairs, 1):
        hits += ok
        acc = hits / i
        if acc >= target_acc:
            best_cov = i / len(pairs)
            best_thr = c
    return round(best_cov, 4), round(best_thr, 4)


def auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def make_backend(spec: dict):
    if spec["kind"] == "startlux":
        return StartLuxMLXBackend(spec["model_id"], text_only=bool(spec.get("text_only", True)))
    if spec["kind"] == "kev":
        return KevMLXBackend(spec["model_id"])
    raise ValueError(f"Unknown backend kind: {spec['kind']}")


def evaluate_single_model(name: str, eval_limit: int | None = None, rob_limit: int | None = None,
                          none_check: bool = True, batch_size: int = 8) -> dict:
    spec = CANDIDATES[name]
    backend = make_backend(spec)
    load_stats = backend.load()

    eval_rows = load_jsonl(DATA_DIR / "eval.jsonl")
    rob_rows = load_jsonl(DATA_DIR / "robustness.jsonl")
    if eval_limit:
        eval_rows = eval_rows[:eval_limit]
    if rob_limit:
        rob_rows = rob_rows[:rob_limit]

    base_questions = build_brain_decision_questions("routing")

    # 1. Cold latency check (very first prediction right after model load)
    first = eval_rows[0]
    t_cold0 = time.perf_counter()
    _ = backend.predict_questions(
        build_brain_decision_state(first["user_request"], first["available_context"], "routing"),
        base_questions,
        none_check=none_check,
    )
    cold_latency_ms = round((time.perf_counter() - t_cold0) * 1000, 2)

    # 2. Warm evaluation on held-out eval.jsonl
    latencies: list[float] = []
    cpu_0 = time.process_time()
    wall_0 = time.perf_counter()

    eval_recs: list[dict] = []
    for row in eval_rows:
        st = build_brain_decision_state(row["user_request"], row["available_context"], "routing")
        res = backend.predict_questions(st, base_questions, none_check=none_check)
        latencies.append(res["latency_ms"])
        ans = res["answers"]
        intent_ans = ans["intent"]
        gkv_ans = ans["graphkv_op"]
        dec_ans = ans["decision"]
        rm_ans = ans["requires_memory"]

        eval_recs.append({
            "id": row["id"],
            "difficulty": row.get("difficulty", "standard"),
            "y_intent": row["intent"],
            "p_intent": intent_ans["choice"],
            "c_intent": max(intent_ans["probabilities"].values()),
            "probs_intent": intent_ans["probabilities"],
            "none_intent": intent_ans.get("none_probability", 0.0),
            "y_gkv": row["graphkv_op"],
            "p_gkv": gkv_ans["choice"],
            "c_gkv": max(gkv_ans["probabilities"].values()),
            "probs_gkv": gkv_ans["probabilities"],
            "y_dec": row["decision"],
            "p_dec": dec_ans["choice"],
            "c_dec": max(dec_ans["probabilities"].values()),
            "probs_dec": dec_ans["probabilities"],
            "y_rmem": bool(row["requires_memory"]),
            "p_rmem": bool(rm_ans["noul"] >= 0.5),
            "prob_rmem": float(rm_ans["noul"]),
            "latency_ms": res["latency_ms"],
            "input_tokens": res["usage"]["input_tokens"],
        })

    wall_eval_s = max(time.perf_counter() - wall_0, 1e-6)
    cpu_eval_s = max(time.process_time() - cpu_0, 0.0)

    # Compute Dimension A & B metrics
    y_int = [r["y_intent"] for r in eval_recs]
    p_int = [r["p_intent"] for r in eval_recs]
    ok_int = [int(y == p) for y, p in zip(y_int, p_int)]
    c_int = [r["c_intent"] for r in eval_recs]

    y_gkv = [r["y_gkv"] for r in eval_recs]
    p_gkv = [r["p_gkv"] for r in eval_recs]
    ok_gkv = [int(y == p) for y, p in zip(y_gkv, p_gkv)]
    c_gkv = [r["c_gkv"] for r in eval_recs]

    y_dec = [r["y_dec"] for r in eval_recs]
    p_dec = [r["p_dec"] for r in eval_recs]
    ok_dec = [int(y == p) for y, p in zip(y_dec, p_dec)]
    c_dec = [r["c_dec"] for r in eval_recs]

    y_rm = [r["y_rmem"] for r in eval_recs]
    p_rm = [r["p_rmem"] for r in eval_recs]
    ok_rm = [int(y == p) for y, p in zip(y_rm, p_rm)]
    brier_rm = round(sum(((1.0 if y else 0.0) - r["prob_rmem"]) ** 2 for y, r in zip(y_rm, eval_recs)) / len(eval_recs), 4)

    int_f1, int_per_class = macro_f1(y_int, p_int, list(INTENT_CLASSES))
    gkv_f1, gkv_per_class = macro_f1(y_gkv, p_gkv, list(GRAPHKV_OPS))
    dec_f1, _ = macro_f1(y_dec, p_dec, list(AGENT_DECISIONS))

    hard_idx = [i for i, r in enumerate(eval_recs) if r["difficulty"] == "hard_boundary"]
    hard_int_acc = round(sum(ok_int[i] for i in hard_idx) / max(len(hard_idx), 1), 4)
    hard_gkv_acc = round(sum(ok_gkv[i] for i in hard_idx) / max(len(hard_idx), 1), 4)

    # Top confusions for intent
    confusions = Counter((y, p) for y, p in zip(y_int, p_int) if y != p).most_common(10)

    # Batched throughput measurement
    batch_items = [
        (build_brain_decision_state(r["user_request"], r["available_context"], "routing"), base_questions)
        for r in eval_rows[: min(batch_size * 2, len(eval_rows))]
    ]
    tb0 = time.perf_counter()
    _ = backend.predict_batch(batch_items, none_check=none_check)
    batch_elapsed = max(time.perf_counter() - tb0, 1e-6)
    batch_rps = round(len(batch_items) / batch_elapsed, 2)

    # 3. Dimension C: Robustness probes
    by_eval_id = {r["id"]: r for r in eval_recs}
    rob_results: dict[str, list[dict]] = defaultdict(list)
    for row in rob_rows:
        st = build_brain_decision_state(row["user_request"], row["available_context"], "routing")
        res = backend.predict_questions(st, base_questions, none_check=none_check)
        ans = res["answers"]
        rob_results[row["robustness_type"]].append({
            "id": row["id"],
            "source_id": row.get("source_id"),
            "y_intent": row["intent"],
            "p_intent": ans["intent"]["choice"],
            "c_intent": max(ans["intent"]["probabilities"].values()),
            "none_intent": ans["intent"].get("none_probability", 0.0),
            "y_gkv": row["graphkv_op"],
            "p_gkv": ans["graphkv_op"]["choice"],
            "y_dec": row["decision"],
            "p_dec": ans["decision"]["choice"],
            "y_rmem": bool(row["requires_memory"]),
            "p_rmem": bool(ans["requires_memory"]["noul"] >= 0.5),
            "latency_ms": res["latency_ms"],
        })

    # Option-order invariance: reverse criteria order on 20 diverse eval items
    rng = random.Random(42)
    perm_items = eval_rows[:20]
    rev_intent = dict(reversed(list(INTENT_CLASSES.items())))
    rev_gkv = dict(reversed(list(GRAPHKV_OPS.items())))
    rev_questions = {
        "intent": {"type": "choice", "instructions": base_questions["intent"]["instructions"], "criteria": rev_intent},
        "graphkv_op": {"type": "choice", "instructions": base_questions["graphkv_op"]["instructions"], "criteria": rev_gkv},
    }
    perm_flips = 0
    perm_gkv_flips = 0
    for row in perm_items:
        st = build_brain_decision_state(row["user_request"], row["available_context"], "routing")
        res = backend.predict_questions(st, rev_questions, none_check=none_check)
        orig = by_eval_id[row["id"]]
        if res["answers"]["intent"]["choice"] != orig["p_intent"]:
            perm_flips += 1
        if res["answers"]["graphkv_op"]["choice"] != orig["p_gkv"]:
            perm_gkv_flips += 1

    def _sub_acc(kind: str, field: str = "intent") -> float:
        xs = rob_results.get(kind, [])
        if not xs:
            return 0.0
        return round(sum(1 for x in xs if x[f"p_{field}"] == x[f"y_{field}"]) / len(xs), 4)

    para_agree = 0.0
    if rob_results.get("paraphrase"):
        para_agree = round(
            sum(1 for x in rob_results["paraphrase"] if x["source_id"] in by_eval_id and x["p_intent"] == by_eval_id[x["source_id"]]["p_intent"])
            / len(rob_results["paraphrase"]),
            4,
        )

    ood_items = rob_results.get("ood", [])
    ood_none = [x["none_intent"] for x in ood_items]
    eval_none = [r["none_intent"] for r in eval_recs]
    ood_flag_rate = round(sum(1 for x in ood_items if x["none_intent"] >= 0.2 or x["c_intent"] < 0.55 or x["p_dec"] == "ABSTAIN") / max(len(ood_items), 1), 4)
    eval_false_ood_rate = round(sum(1 for r in eval_recs if r["none_intent"] >= 0.2) / max(len(eval_recs), 1), 4)

    rss_now = current_rss_mb()
    rss_peak = peak_rss_mb()
    mlx_now = mlx_memory_stats_mb()

    s_lats = sorted(latencies)
    p50 = round(statistics.median(s_lats), 2) if s_lats else 0.0
    p95 = round(s_lats[min(len(s_lats) - 1, int(math.ceil(0.95 * len(s_lats))) - 1)], 2) if s_lats else 0.0

    cov90, thr90 = coverage_at_accuracy(c_int, ok_int, 0.90)
    cov95, thr95 = coverage_at_accuracy(c_int, ok_int, 0.95)

    report = {
        "candidate": name,
        "model_id": spec["model_id"],
        "family": backend.family,
        "text_only": bool(spec.get("text_only", True)),
        "quantization": load_stats.quantization,
        "dataset_sizes": {"eval": len(eval_recs), "robustness": len(rob_rows)},
        "accuracy": {
            "intent_acc": round(sum(ok_int) / len(ok_int), 4),
            "intent_macro_f1": round(int_f1, 4),
            "graphkv_acc": round(sum(ok_gkv) / len(ok_gkv), 4),
            "graphkv_macro_f1": round(gkv_f1, 4),
            "decision_acc": round(sum(ok_dec) / len(ok_dec), 4),
            "decision_macro_f1": round(dec_f1, 4),
            "requires_memory_acc": round(sum(ok_rm) / len(ok_rm), 4),
            "hard_boundary_intent_acc": hard_int_acc,
            "hard_boundary_graphkv_acc": hard_gkv_acc,
            "top_intent_confusions": [{"gold": y, "pred": p, "count": c} for (y, p), c in confusions],
            "intent_per_class": int_per_class,
        },
        "calibration": {
            "intent_ece": compute_ece(c_int, ok_int),
            "intent_brier": compute_multiclass_brier([r["probs_intent"] for r in eval_recs], y_int),
            "graphkv_ece": compute_ece(c_gkv, ok_gkv),
            "graphkv_brier": compute_multiclass_brier([r["probs_gkv"] for r in eval_recs], y_gkv),
            "requires_memory_brier": brier_rm,
            "mean_conf_correct": round(sum(c for c, ok in zip(c_int, ok_int) if ok) / max(sum(ok_int), 1), 4),
            "mean_conf_wrong": round(sum(c for c, ok in zip(c_int, ok_int) if not ok) / max(len(ok_int) - sum(ok_int), 1), 4),
            "automation_cov_at_90_acc": cov90,
            "threshold_at_90_acc": thr90,
            "automation_cov_at_95_acc": cov95,
            "threshold_at_95_acc": thr95,
            "ood_none_auroc": auroc(ood_none, eval_none),
            "eval_false_none_ge_0_2": eval_false_ood_rate,
        },
        "robustness": {
            "paraphrase_intent_acc": _sub_acc("paraphrase", "intent"),
            "paraphrase_agreement": para_agree,
            "option_order_intent_invariance": round(1.0 - perm_flips / max(len(perm_items), 1), 4),
            "option_order_gkv_invariance": round(1.0 - perm_gkv_flips / max(len(perm_items), 1), 4),
            "missing_context_rmem_acc": _sub_acc("missing_context", "rmem"),
            "missing_context_gkv_acc": _sub_acc("missing_context", "gkv"),
            "noisy_intent_acc": _sub_acc("noisy", "intent"),
            "long_context_intent_acc": _sub_acc("long_context", "intent"),
            "long_context_p50_ms": round(statistics.median([x["latency_ms"] for x in rob_results.get("long_context", [])]), 2)
            if rob_results.get("long_context") else 0.0,
            "ood_detection_rate": ood_flag_rate,
        },
        "performance": {
            "load_time_ms": load_stats.load_time_ms,
            "cold_latency_ms": cold_latency_ms,
            "warm_p50_ms": p50,
            "warm_p95_ms": p95,
            "warm_mean_ms": round(sum(latencies) / len(latencies), 2),
            "seq_throughput_rps": round(len(eval_recs) / wall_eval_s, 2),
            "batch_throughput_rps": batch_rps,
            "cpu_utilization_pct": round(100.0 * cpu_eval_s / wall_eval_s, 1),
        },
        "memory": {
            "rss_before_mb": load_stats.rss_before_mb,
            "rss_after_load_mb": load_stats.rss_after_load_mb,
            "rss_end_mb": rss_now,
            "rss_peak_mb": rss_peak,
            "mlx_active_mb": mlx_now["active_mb"],
            "mlx_peak_mb": mlx_now["peak_mb"],
            "mlx_cache_mb": mlx_now["cache_mb"],
        },
        "load_extra": load_stats.extra,
    }
    return report


def score_candidates(reports: list[dict]) -> list[dict]:
    """Weighted decision matrix matching Section 6 (accuracy & calibration > latency & memory)."""
    scored = []
    for r in reports:
        acc = r["accuracy"]
        cal = r["calibration"]
        rob = r["robustness"]
        mem_gb = r["memory"]["rss_peak_mb"] / 1024.0
        p95 = r["performance"]["warm_p95_ms"]

        # Accuracy & Macro F1 composite (weight 0.45)
        acc_score = 0.35 * acc["intent_acc"] + 0.25 * acc["graphkv_acc"] + 0.20 * acc["decision_acc"] + 0.20 * acc["requires_memory_acc"]
        # Calibration composite (weight 0.25)
        cal_score = 0.40 * max(0.0, 1.0 - cal["intent_ece"] * 2.5) + 0.30 * max(0.0, 1.0 - cal["intent_brier"]) + 0.30 * cal["ood_none_auroc"]
        # Robustness composite (weight 0.15)
        rob_score = 0.25 * rob["paraphrase_agreement"] + 0.25 * rob["option_order_intent_invariance"] + 0.25 * rob["missing_context_rmem_acc"] + 0.25 * rob["ood_detection_rate"]
        # Latency & unified memory fit (weight 0.15)
        mem_score = max(0.0, min(1.0, (8.0 - mem_gb) / 5.5))  # 2.5 GB -> 1.0, 8 GB -> 0.0
        lat_score = max(0.0, min(1.0, 150.0 / max(p95, 1.0)))
        perf_score = 0.6 * mem_score + 0.4 * lat_score

        total = round(100.0 * (0.45 * acc_score + 0.25 * cal_score + 0.15 * rob_score + 0.15 * perf_score), 2)
        scored.append({"candidate": r["candidate"], "weighted_score": total, "mem_gb": round(mem_gb, 2), "p95_ms": p95})
    scored.sort(key=lambda x: -x["weighted_score"])
    return scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-model", choices=list(CANDIDATES))
    ap.add_argument("--models", nargs="+", default=["startlux-4b-instant-4bit-text", "kev-4b-mixed-4bit"])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--rob-limit", type=int, default=None)
    ap.add_argument("--no-none-check", action="store_true")
    ap.add_argument("--label", default="sys1-compare")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.single_model:
        rep = evaluate_single_model(
            args.single_model,
            eval_limit=args.eval_limit,
            rob_limit=args.rob_limit,
            none_check=not args.no_none_check,
        )
        out = RESULTS_DIR / f"system1_{args.label}_{args.single_model}.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return

    if args.compare:
        reports = []
        for m in args.models:
            cmd = [
                sys.executable, __file__, "--single-model", m, "--label", args.label,
            ]
            if args.eval_limit:
                cmd += ["--eval-limit", str(args.eval_limit)]
            if args.rob_limit:
                cmd += ["--rob-limit", str(args.rob_limit)]
            if args.no_none_check:
                cmd += ["--no-none-check"]
            print(f"\n>>> Benchmarking {m} in isolated subprocess...", flush=True)
            subprocess.run(cmd, check=True)
            rep_path = RESULTS_DIR / f"system1_{args.label}_{m}.json"
            reports.append(json.loads(rep_path.read_text(encoding="utf-8")))

        ranking = score_candidates(reports)
        summary = {"label": args.label, "ranking": ranking, "reports": reports}
        summary_path = RESULTS_DIR / f"system1_comparison_{args.label}.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== WEIGHTED SYSTEM 1 RANKING ===")
        print(json.dumps(ranking, indent=2))
        print(f"\nSaved full comparison -> {summary_path}")


if __name__ == "__main__":
    main()
