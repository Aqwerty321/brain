"""Comprehensive unit and integration tests for Brain's System 1 Decision Engine and GraphKV routing."""
from __future__ import annotations

import asyncio
import json
import uuid

from brain import server, supersede
from brain.code import prepare, sync
from brain.system1.engine import System1DecisionEngine
from brain.system1.router import fit_temperature_and_threshold, validate_graphkv_policy
from brain.system1.schema import AGENT_DECISIONS, GRAPHKV_OPS, INTENT_CLASSES, build_brain_decision_questions


class _FakeBackend:
    """Deterministic in-memory System 1 backend simulating StartLux/Kev outputs for unit testing."""

    model_id = "fake-system1-4b"
    family = "fake"

    def __init__(self, scenario: str = "auto"):
        self.scenario = scenario
        self.calls = 0

    def health(self) -> dict:
        return {"loaded": True, "model_id": self.model_id, "family": self.family, "rss_mb": 2100.0, "mlx": {"active_mb": 1950.0}}

    def predict_questions(self, state, questions, *, none_check=True, temperature_override=None):
        self.calls += 1
        text = str(state.get("user_request", "")).lower()
        ctx = str(state.get("available_context", "")).strip()

        if "replaces" in questions:
            if "force_escalate" in text:
                return {"model": self.model_id, "answers": {"replaces": {"type": "noul", "noul": 0.52}}}
            return {"model": self.model_id, "answers": {"replaces": {"type": "noul", "noul": 0.96}}}

        if self.scenario == "ood" or "book a nonstop flight" in text:
            return {
                "model": self.model_id,
                "answers": {
                    "intent": {"type": "choice", "choice": "GENERAL_QUESTION", "probabilities": {"GENERAL_QUESTION": 0.35, "RESEARCH": 0.33}, "none_probability": 0.78},
                    "graphkv_op": {"type": "choice", "choice": "NO_MEMORY_REQUIRED", "probabilities": {"NO_MEMORY_REQUIRED": 0.40}, "none_probability": 0.65},
                    "decision": {"type": "choice", "choice": "ABSTAIN", "probabilities": {"ABSTAIN": 0.82, "CONTINUE": 0.18}},
                    "requires_memory": {"type": "noul", "noul": 0.05},
                },
            }

        if self.scenario == "low_conf" or "low_conf_probe" in text:
            return {
                "model": self.model_id,
                "answers": {
                    "intent": {"type": "choice", "choice": "RESEARCH", "probabilities": {"RESEARCH": 0.31, "EXPLANATION": 0.29}},
                    "graphkv_op": {"type": "choice", "choice": "MULTI_HOP_QUERY", "probabilities": {"MULTI_HOP_QUERY": 0.34, "GRAPH_TRAVERSAL": 0.31}},
                    "decision": {"type": "choice", "choice": "RETRIEVE_MEMORY", "probabilities": {"RETRIEVE_MEMORY": 0.45}},
                    "requires_memory": {"type": "noul", "noul": 0.55},
                },
            }

        if "decorators work" in text:
            return {
                "model": self.model_id,
                "answers": {
                    "intent": {"type": "choice", "choice": "GENERAL_QUESTION", "probabilities": {"GENERAL_QUESTION": 0.95, "EXPLANATION": 0.05}},
                    "graphkv_op": {"type": "choice", "choice": "NO_MEMORY_REQUIRED", "probabilities": {"NO_MEMORY_REQUIRED": 0.96, "ENTITY_LOOKUP": 0.04}},
                    "decision": {"type": "choice", "choice": "CONTINUE", "probabilities": {"CONTINUE": 0.94}},
                    "requires_memory": {"type": "noul", "noul": 0.03},
                },
            }

        if "why are you loading" in text and ctx and ctx != "(none)":
            return {
                "model": self.model_id,
                "answers": {
                    "intent": {"type": "choice", "choice": "EXPLANATION", "probabilities": {"EXPLANATION": 0.89, "DEBUGGING": 0.08}},
                    "graphkv_op": {"type": "choice", "choice": "EXISTING_CONTEXT_SUFFICIENT", "probabilities": {"EXISTING_CONTEXT_SUFFICIENT": 0.91}},
                    "decision": {"type": "choice", "choice": "CONTINUE", "probabilities": {"CONTINUE": 0.90}},
                    "requires_memory": {"type": "noul", "noul": 0.11},
                },
            }

        if "database did we choose" in text or "compute_score" in text:
            return {
                "model": self.model_id,
                "answers": {
                    "intent": {"type": "choice", "choice": "MEMORY_RECALL" if "database" in text else "GRAPH_QUERY",
                               "probabilities": {"MEMORY_RECALL" if "database" in text else "GRAPH_QUERY": 0.92, "CONTEXT_RETRIEVAL": 0.06}},
                    "graphkv_op": {"type": "choice", "choice": "EXACT_MEMORY_LOOKUP" if "database" in text else "ENTITY_LOOKUP",
                                   "probabilities": {"EXACT_MEMORY_LOOKUP" if "database" in text else "ENTITY_LOOKUP": 0.90}},
                    "decision": {"type": "choice", "choice": "RETRIEVE_MEMORY", "probabilities": {"RETRIEVE_MEMORY": 0.93}},
                    "requires_memory": {"type": "noul", "noul": 0.96},
                },
            }

        return {
            "model": self.model_id,
            "answers": {
                "intent": {"type": "choice", "choice": "CONTEXT_RETRIEVAL", "probabilities": {"CONTEXT_RETRIEVAL": 0.86, "RESEARCH": 0.10}},
                "graphkv_op": {"type": "choice", "choice": "MULTI_HOP_QUERY", "probabilities": {"MULTI_HOP_QUERY": 0.85}},
                "decision": {"type": "choice", "choice": "RETRIEVE_MEMORY", "probabilities": {"RETRIEVE_MEMORY": 0.88}},
                "requires_memory": {"type": "noul", "noul": 0.91},
            },
        }


def test_system1_schema_and_escalation_policies():
    qs = build_brain_decision_questions("routing")
    assert set(qs) == {"intent", "graphkv_op", "decision", "requires_memory"}
    assert len(INTENT_CLASSES) == 20 and len(GRAPHKV_OPS) == 10 and len(AGENT_DECISIONS) == 6

    # 1. Generic question -> no memory, no escalation
    eng = System1DecisionEngine(config={"enabled": True}, inproc_backend=_FakeBackend())
    r_gen = eng.predict("Explain how Python decorators work.")
    assert r_gen["intent"] == "GENERAL_QUESTION"
    assert r_gen["graphkv_operation"] == "NONE"
    assert r_gen["requires_memory"] is False
    assert r_gen["requires_escalation"] is False
    assert set(["intent", "decision", "confidence", "scores", "requires_memory", "graphkv_operation", "requires_escalation", "reason_code", "model", "latency_ms"]) <= set(r_gen)

    # 2. Out-of-distribution -> ABSTAIN + escalation
    r_ood = eng.predict("Book a nonstop flight to SFO.")
    assert r_ood["decision"] == "ABSTAIN"
    assert r_ood["requires_escalation"] is True
    assert r_ood["reason_code"] == "OUT_OF_DISTRIBUTION"

    # 3. Low confidence / near-tie -> escalation
    r_low = eng.predict("low_conf_probe ambiguous query")
    assert r_low["requires_escalation"] is True
    assert r_low["reason_code"] in ("LOW_CONFIDENCE", "NEAR_TIE")

    # 4. Graceful fail-open fallback when worker URL is dead / unreachable
    dead = System1DecisionEngine(config={"enabled": True, "worker_url": "http://127.0.0.1:59999", "timeout_ms": 200, "worker_auto_start": False})
    r_fb = dead.predict("Explain how Python decorators work.")
    assert r_fb["model"] == "heuristic-fallback"
    assert r_fb["requires_escalation"] is True
    assert r_fb["intent"] == "GENERAL_QUESTION" and r_fb["requires_memory"] is False


def test_bounded_graphkv_policy_and_prepare_skip():
    eng = System1DecisionEngine(config={"enabled": True}, inproc_backend=_FakeBackend())

    # Bounded validator prevents skipping when explicit file path is in query
    fake_skip = {"intent": "GENERAL_QUESTION", "graphkv_operation": "NONE", "requires_memory": False, "requires_escalation": False, "fallback_used": False}
    plan_override = validate_graphkv_policy(fake_skip, slug="brain", task_context="Fix sync.py preflight", conversation_context="")
    assert plan_override.operation == "ENTITY_LOOKUP" and plan_override.run_code is True and plan_override.override_reason == "explicit_code_target"

    # Generic question in brain_prepare skips DB/GraphKV/Hindsight retrieval completely!
    res_skip = asyncio.run(prepare.brain_prepare_pipeline(
        task_context="Explain how Python decorators work.",
        repository_context="brain",
        sync_if_stale=False,
        system1_engine=eng,
    ))
    assert res_skip["skipped_retrieval"] is True
    assert res_skip["retrieval_ms"] == 0.0
    assert "GENERAL_QUESTION/NONE" in res_skip["text"]

    # Existing conversation context sufficient -> reuses context without extra GraphKV read
    res_ctx = asyncio.run(prepare.brain_prepare_pipeline(
        task_context="Why are you loading the cache?",
        conversation_context="cache=hit, sync_mode=incremental gen=9.",
        repository_context="brain",
        sync_if_stale=False,
        system1_engine=eng,
    ))
    assert res_ctx["skipped_retrieval"] is True
    assert res_ctx["policy_plan"]["operation"] == "REUSE_CONTEXT"


def test_concurrent_system1_predictions_and_calibration():
    eng = System1DecisionEngine(config={"enabled": True}, inproc_backend=_FakeBackend())

    async def run_conc():
        return await asyncio.gather(*[
            eng.apredict("Explain how Python decorators work."),
            eng.apredict("Explain how Python decorators work."),
            eng.apredict("What database did we choose?"),
            eng.apredict("low_conf_probe ambiguous"),
        ])

    r1a, r1b, r2, r3 = asyncio.run(run_conc())
    assert r1a["intent"] == "GENERAL_QUESTION" and not r1a["requires_memory"]
    assert r1b["intent"] == "GENERAL_QUESTION"
    assert r2["intent"] == "MEMORY_RECALL" and r2["requires_memory"]
    assert r3["requires_escalation"] is True
    assert eng.inproc_backend.calls == 3  # 2 identical concurrent calls coalesced into 1 backend invocation

    # Subsequent event loop hits warm engine cache
    r1_cached = asyncio.run(eng.apredict("Explain how Python decorators work."))
    assert r1_cached["intent"] == "GENERAL_QUESTION" and eng.inproc_backend.calls == 3

    # Config reload and healthcheck contract
    h = eng.health()
    assert h["ok"] is True and h["loaded"] is True
    assert isinstance(eng.reload_config(), dict)

    # Calibration utility sanity check
    cal = fit_temperature_and_threshold([[4.0, 0.5, 0.1], [3.5, 0.2, 0.1], [0.5, 0.4, 0.3]], [0, 0, 2])
    assert 0.5 <= cal["temperature"] <= 2.5 and 0.45 <= cal["confidence_threshold"] <= 0.85


def test_supersede_pregate_and_mcp_tool(monkeypatch):
    eng = System1DecisionEngine(config={"enabled": True}, inproc_backend=_FakeBackend())
    monkeypatch.setattr("brain.system1.engine._ENGINE", eng)

    # High confidence -> resolves in System 1 without calling oMLX 9B HTTP chat
    def fail_httpx(*args, **kwargs):
        raise AssertionError("9B LLM should NOT be called when System 1 is confident!")

    monkeypatch.setattr(supersede.httpx, "post", fail_httpx)
    rep, why = supersede.judge("OLD rule", "NEW replacement rule", "2026-11-01", "2026-12-13")
    assert rep is True and "system1" in why

    # Ambiguous pair ("force_escalate") -> escalates to LLM cleanly
    class _FakeResp:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": '{"replaces": false, "why": "compatible"}'}}]}

    monkeypatch.setattr(supersede.httpx, "post", lambda *a, **kw: _FakeResp())
    rep2, why2 = supersede.judge("force_escalate OLD", "NEW detail", "2026-11-01", "2026-12-13")
    assert rep2 is False and why2 == "compatible"

    tools = {t.name for t in server.mcp._tool_manager.list_tools()}
    assert "brain_decide" in tools
    out = json.loads(asyncio.run(server.brain_decide("Explain how Python decorators work.")))
    assert out["intent"] == "GENERAL_QUESTION" and out["requires_memory"] is False


def test_search_fallback_classifier_runs_without_system1(monkeypatch):
    """code_context's search path called os.getenv without importing os: every plain-question query raised NameError
    (2026-12-13). With System 1 switched off for search the regex intent comes straight back."""
    from brain.code.search import CodeContext
    monkeypatch.setenv("BRAIN_SYS1_SEARCH", "0")
    cc = CodeContext.__new__(CodeContext)
    cc.slug = "x"
    assert cc._classify_with_system1("how does the sparse gate choose candidates") == "search"


def test_low_confidence_cannot_skip_or_narrow_retrieval():
    """On 81 real agent queries the unguarded plan skipped all retrieval for 26 (32%), confidence 0.33-0.72
    (EVAL.md 2026-12-14): below 0.85, or escalated, every arm runs."""
    from brain.system1.router import guard_plan
    skip = {"intent": "GENERAL_QUESTION", "graphkv_operation": "NONE", "requires_memory": False,
            "requires_escalation": False, "fallback_used": False}
    raw = validate_graphkv_policy(skip, slug="brain", task_context="assignment notes for the course", conversation_context="")
    assert not (raw.run_code or raw.run_memories or raw.run_docs)
    low = guard_plan(raw, {**skip, "confidence": 0.65})
    assert low.run_code and low.run_memories and low.run_docs and low.override_reason == "low_confidence_full_retrieval"
    assert guard_plan(raw, {**skip, "confidence": 0.95}) is raw
    assert guard_plan(raw, {**skip, "confidence": 0.95, "requires_escalation": True}).run_code
