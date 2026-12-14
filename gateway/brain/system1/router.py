"""Bounded GraphKV policy validator and held-out calibration utilities for Brain System 1."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_PATH_TOKEN_RE = re.compile(
    r"\b[\w./-]+\.(?:py|pyi|ts|tsx|js|jsx|go|rs|c|h|cc|cpp|hpp|java|rb|sql|sh|toml|yaml|yml|json|md)\b"
)
_IDENT_RE = re.compile(
    r"`([^`]+)`|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)|\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|"
    r"[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*|[a-z0-9]+_[a-z0-9_]+|[A-Z][A-Z0-9_]{3,})\b"
)

ALLOWED_BOUNDED_OPS = frozenset({
    "NONE",
    "REUSE_CONTEXT",
    "EXACT_MEMORY_LOOKUP",
    "SEMANTIC_MEMORY_LOOKUP",
    "ENTITY_LOOKUP",
    "GRAPH_TRAVERSAL",
    "MULTI_HOP_QUERY",
    "MEMORY_CONSOLIDATION",
    "MEMORY_WRITE",
    "MEMORY_UPDATE",
})


@dataclass
class BoundedPolicyPlan:
    operation: str
    run_code: bool
    run_memories: bool
    run_hindsight: bool
    run_docs: bool
    max_symbols: int
    escalate: bool
    override_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "run_code": self.run_code,
            "run_memories": self.run_memories,
            "run_hindsight": self.run_hindsight,
            "run_docs": self.run_docs,
            "max_symbols": self.max_symbols,
            "escalate": self.escalate,
            "override_reason": self.override_reason,
        }


PRUNE_MIN_CONFIDENCE = 0.85   # below this System 1 may not narrow or skip retrieval (EVAL.md 2026-12-14)


def guard_plan(plan: "BoundedPolicyPlan", sys1: dict[str, Any]) -> "BoundedPolicyPlan":
    """System 1 may narrow or skip retrieval only when it is sure. On 81 real queries agents sent to brain, its plan
    skipped every arm for 26 (32%, confidence 0.33-0.72, 18 of them escalated), including a bare symbol name; no
    real query should skip. Below PRUNE_MIN_CONFIDENCE, or when escalated, the plan runs every arm (System 1's answer
    stays in the packet as advice)."""
    if float(sys1.get("confidence") or 0.0) >= PRUNE_MIN_CONFIDENCE and not sys1.get("requires_escalation"):
        return plan
    if plan.run_code and plan.run_memories and plan.run_docs:
        return plan
    return BoundedPolicyPlan(operation=plan.operation if plan.operation not in ("NONE", "REUSE_CONTEXT") else "MULTI_HOP_QUERY",
                             run_code=True, run_memories=True, run_hindsight=True, run_docs=True,
                             max_symbols=max(plan.max_symbols, 4), escalate=plan.escalate,
                             override_reason="low_confidence_full_retrieval")


def validate_graphkv_policy(
    sys1: dict[str, Any],
    slug: str | None,
    task_context: str,
    conversation_context: str = "",
) -> BoundedPolicyPlan:
    """Validate System 1 routing proposal against Brain safety bounds before executing GraphKV/memory operations."""
    op = str(sys1.get("graphkv_operation") or "MULTI_HOP_QUERY")
    if op not in ALLOWED_BOUNDED_OPS:
        op = "MULTI_HOP_QUERY"

    intent = str(sys1.get("intent") or "CONTEXT_RETRIEVAL")
    escalate = bool(sys1.get("requires_escalation", False))
    fallback = bool(sys1.get("fallback_used", False))
    override_reason: str | None = None

    has_paths = bool(_PATH_TOKEN_RE.search(task_context or ""))
    has_idents = bool(_IDENT_RE.search(task_context or ""))

    # Guardrail 1: Explicit repo file paths or code identifiers cannot skip GraphKV unless existing context covers them
    if slug and op == "NONE" and (has_paths or has_idents):
        op = "ENTITY_LOOKUP"
        override_reason = "explicit_code_target"

    # Guardrail 2: Cannot reuse existing context if no conversation context was actually supplied
    if op == "REUSE_CONTEXT" and not (conversation_context or "").strip():
        op = "ENTITY_LOOKUP" if (has_paths or has_idents) else ("EXACT_MEMORY_LOOKUP" if intent == "MEMORY_RECALL" else "MULTI_HOP_QUERY")
        override_reason = "empty_conversation_context"

    # Guardrail 3: On low-confidence escalation or System 1 unavailability (fallback) inside a repo, fail open
    # to bounded retrieval rather than silently omitting needed code/memory context (except OOD/ambiguous/general).
    if slug and (escalate or fallback) and op in ("NONE", "REUSE_CONTEXT") and intent not in ("GENERAL_QUESTION", "CLARIFICATION_REQUIRED", "SYSTEM_OPERATIONS"):
        op = "MULTI_HOP_QUERY"
        override_reason = "escalated_safe_retrieval"

    if op == "NONE" or (op == "REUSE_CONTEXT" and not escalate):
        return BoundedPolicyPlan(
            operation=op, run_code=False, run_memories=False, run_hindsight=False, run_docs=False,
            max_symbols=0, escalate=escalate, override_reason=override_reason,
        )
    if op in ("EXACT_MEMORY_LOOKUP", "SEMANTIC_MEMORY_LOOKUP", "MEMORY_WRITE", "MEMORY_UPDATE"):
        return BoundedPolicyPlan(
            operation=op, run_code=has_paths or has_idents, run_memories=True, run_hindsight=True, run_docs=True,
            max_symbols=2 if (has_paths or has_idents) else 0, escalate=escalate, override_reason=override_reason,
        )
    if op in ("ENTITY_LOOKUP", "GRAPH_TRAVERSAL"):
        return BoundedPolicyPlan(
            operation=op, run_code=True, run_memories=True, run_hindsight=False, run_docs=True,
            max_symbols=4, escalate=escalate, override_reason=override_reason,
        )
    return BoundedPolicyPlan(
        operation=op, run_code=True, run_memories=True, run_hindsight=True, run_docs=True,
        max_symbols=4, escalate=escalate, override_reason=override_reason,
    )


def fit_temperature_and_threshold(
    logits_list: list[list[float]],
    gold_indices: list[int],
    temps: tuple[float, ...] = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.1, 2.5),
) -> dict[str, float]:
    """Grid-search temperature on held-out calibration logits minimizing NLL/ECE, then pick threshold at >=90% acc."""
    if not logits_list:
        return {"temperature": 1.0, "ece": 0.0, "confidence_threshold": 0.58, "cov90": 0.0}

    def _probs(z: list[float], t: float) -> list[float]:
        m = max(z)
        ex = [math.exp((x - m) / t) for x in z]
        s = sum(ex) or 1.0
        return [v / s for v in ex]

    best = (float("inf"), 1.0, 0.0)
    for t in temps:
        nll = 0.0
        confs: list[float] = []
        oks: list[int] = []
        for z, g in zip(logits_list, gold_indices):
            p = _probs(z, t)
            pg = max(p[g], 1e-12)
            nll -= math.log(pg)
            pred = max(range(len(p)), key=p.__getitem__)
            confs.append(max(p))
            oks.append(int(pred == g))
        nll /= len(logits_list)
        # 10-bin ECE
        ece = 0.0
        for b in range(10):
            lo, hi = b / 10.0, (b + 1) / 10.0
            idx = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == 9 and c == 1.0))]
            if idx:
                ece += (len(idx) / len(confs)) * abs(sum(oks[i] for i in idx) / len(idx) - sum(confs[i] for i in idx) / len(idx))
        obj = nll + 0.5 * ece
        if obj < best[0]:
            best = (obj, t, ece)

    t_opt = best[1]
    pairs = []
    for z, g in zip(logits_list, gold_indices):
        p = _probs(z, t_opt)
        pred = max(range(len(p)), key=p.__getitem__)
        pairs.append((max(p), int(pred == g)))
    pairs.sort(key=lambda x: -x[0])
    best_cov, best_thr, hits = 0.0, 0.58, 0
    for i, (c, ok) in enumerate(pairs, 1):
        hits += ok
        if hits / i >= 0.90:
            best_cov = i / len(pairs)
            best_thr = c
    return {
        "temperature": round(t_opt, 3),
        "ece": round(best[2], 4),
        "confidence_threshold": round(max(0.45, min(0.85, best_thr)), 3),
        "cov90": round(best_cov, 4),
    }
