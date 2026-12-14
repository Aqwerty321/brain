"""Fit held-out calibration temperature & decision thresholds strictly on eval/data/system1/train_calib.jsonl.

Never touches eval.jsonl or robustness.jsonl during fitting (zero test-set leakage).
Run inside .venvs/omlx/bin/python.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gateway"))

from brain.system1.backends import KevMLXBackend, StartLuxMLXBackend  # noqa: E402
from brain.system1.router import fit_temperature_and_threshold  # noqa: E402
from brain.system1.schema import (  # noqa: E402
    INTENT_CLASSES,
    build_brain_decision_questions,
    build_brain_decision_state,
)

DATA_PATH = ROOT / "eval" / "data" / "system1" / "train_calib.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def _ece(confs: list[float], oks: list[int], n_bins: int = 10) -> float:
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == n_bins - 1 and c == 1.0))]
        if idx:
            ece += (len(idx) / len(confs)) * abs(sum(oks[i] for i in idx) / len(idx) - sum(confs[i] for i in idx) / len(idx))
    return round(ece, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["startlux", "kev"], required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--text-only", action="store_true", default=True)
    ap.add_argument("--label", default="calib")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in DATA_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    be = StartLuxMLXBackend(args.model_id, text_only=args.text_only) if args.kind == "startlux" else KevMLXBackend(args.model_id)
    be.load()

    keys = list(INTENT_CLASSES)
    qs = build_brain_decision_questions("routing")

    logits_list: list[list[float]] = []
    gold_idx: list[int] = []
    rmem_probs: list[float] = []
    rmem_gold: list[bool] = []
    raw_confs: list[float] = []
    raw_oks: list[int] = []

    for r in rows:
        st = build_brain_decision_state(r["user_request"], r["available_context"], "routing")
        # Request temperature=1.0 raw logits so temperature grid-search operates on unscaled logits
        out = be.predict_questions(st, qs, none_check=False, temperature_override=1.0)
        ia = out["answers"]["intent"]
        logits_list.append(ia["logits"])
        g = keys.index(r["intent"])
        gold_idx.append(g)
        raw_confs.append(max(ia["probabilities"].values()))
        raw_oks.append(int(ia["choice"] == r["intent"]))
        rmem_probs.append(float(out["answers"]["requires_memory"]["noul"]))
        rmem_gold.append(bool(r["requires_memory"]))

    fitted = fit_temperature_and_threshold(logits_list, gold_idx)
    raw_ece = _ece(raw_confs, raw_oks)

    # Fit optimal memory_prob_threshold on train_calib
    best_mem_acc, best_mem_thr = 0.0, 0.5
    for thr in [0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70]:
        acc = sum(1 for p, y in zip(rmem_probs, rmem_gold) if (p >= thr) == y) / len(rmem_gold)
        if acc > best_mem_acc:
            best_mem_acc, best_mem_thr = acc, thr

    report = {
        "dataset": str(DATA_PATH),
        "n_calib": len(rows),
        "model_id": args.model_id,
        "kind": args.kind,
        "train_calib_raw_acc": round(sum(raw_oks) / len(raw_oks), 4),
        "train_calib_raw_ece": raw_ece,
        "fitted": fitted,
        "best_memory_prob_threshold": best_mem_thr,
        "train_calib_rmem_acc": round(best_mem_acc, 4),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / f"system1_calibration_{args.label}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
