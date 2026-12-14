"""Canonical taxonomies, System 1 output schema, and question specs for Brain & GraphKV."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Descriptions are crisp and mutually exclusive so single-pass decision models separate tricky boundaries accurately.
INTENT_CLASSES: dict[str, str] = {
    "GENERAL_QUESTION": "Generic CS, library, OS, or algorithm question answerable without this repository or Brain memory",
    "EXPLANATION": "Explain how an existing component, mechanism, file, or recorded choice in this repository works",
    "CODE_GENERATION": "Create a brand-new module, CLI command, API endpoint, test file, migration, or script in the repository",
    "CODE_MODIFICATION": "Edit, refactor, extend, rename, or update existing repository code, configs, or instructions",
    "CODE_REVIEW": "Audit a diff, uncommitted edit, SQL snippet, hook contract, or code change for bugs, safety, or invariants",
    "DEBUGGING": "Diagnose a failing test, traceback, error code, timeout, latency spike, or broken behavior",
    "RESEARCH": "Survey unfamiliar repository subsystems, architecture, evaluation scripts, or cross-module design",
    "PLANNING": "Design an ordered implementation, migration, rollout, benchmark, or policy architecture plan",
    "MEMORY_RECALL": "Ask about a previously recorded architectural decision, preference, rule, constraint, or past discussion",
    "MEMORY_WRITE": "Save or write back a new discovery, constraint, architectural decision, outcome, or preference to Brain",
    "MEMORY_UPDATE": "Supersede, update provenance on, review, or revise an existing Brain memory or proposal",
    "MEMORY_DELETE": "Forget, delete, purge, or invalidate an incorrect, temporary, or unwanted Brain memory",
    "GRAPH_QUERY": "Targeted code graph lookup: symbol definition, file outline, direct callers, subclasses, tests, or blast radius",
    "GRAPH_TRAVERSAL": "Multi-hop entity connection, cross-module dataflow trace, or transitive dependency exploration",
    "FILE_INSPECTION": "Read or inspect a specific named file path or exact line range from disk",
    "CACHE_LOOKUP": "Check whether Brain already cached context, manifest sync state, generation, or evidence reuse",
    "CONTEXT_RETRIEVAL": "Hydrate full combined task context (WAKE brain_prepare: code + memories + docs) before working",
    "CONTEXT_SUMMARISATION": "Synthesize, reflect across, or condense multiple memories, documents, or conversation outputs",
    "SYSTEM_OPERATIONS": "Run local CLI tools, service healthchecks, pytests, sync commands, backups, launchd, or token rotation",
    "CLARIFICATION_REQUIRED": "Ambiguous, underspecified, contradictory, or missing-target request needing user clarification",
}

GRAPHKV_OPS: dict[str, str] = {
    "NO_MEMORY_REQUIRED": "Self-contained or local tool request; no Brain memory, document, or GraphKV lookup needed",
    "EXISTING_CONTEXT_SUFFICIENT": "Answer or evidence is already present in the current conversation context or session brief",
    "EXACT_MEMORY_LOOKUP": "Targeted lookup of a specific recorded ADR, constraint, preference, or memory decision",
    "SEMANTIC_MEMORY_LOOKUP": "Conceptual search over past experiences, observations, preferences, or design discussions",
    "ENTITY_LOOKUP": "Direct lookup of a named symbol definition, single file path/line range, or manifest status",
    "GRAPH_TRAVERSAL": "1-hop callers, callees, dependents, covering tests, or single-change impact analysis in GraphKV",
    "MULTI_HOP_QUERY": "Multi-hop architectural traversal, full task hydration (brain_prepare), or cross-subsystem mapping",
    "MEMORY_CONSOLIDATION": "Synthesize, digest, or reconcile across multiple memories or document sections",
    "MEMORY_WRITE_REQUIRED": "Store a new durable fact, discovery, constraint, or decision into Brain",
    "MEMORY_UPDATE_REQUIRED": "Supersede, modify, delete, forget, or update an existing Brain memory entry",
}

AGENT_DECISIONS: dict[str, str] = {
    "CONTINUE": "Proceed directly without calling Brain retrieval or extra external tools",
    "RETRIEVE_MEMORY": "Execute targeted Brain / GraphKV retrieval (brain_prepare, code_context, or recall)",
    "INVOKE_TOOL": "Execute a concrete file read/edit, CLI command, test suite, or Brain writeback/maintenance tool",
    "ASK_CLARIFICATION": "Ask the user to disambiguate missing targets, scope, or conflicting options",
    "ESCALATE_TO_LLM": "Escalate subtle contradiction, multi-memory synthesis, or complex judgment to full LLM reasoning",
    "ABSTAIN": "Request is out-of-distribution, nonsensical for a coding agent, or none of the options fit",
}

# Mapping from high-level GraphKV operation -> bounded Brain executor action
BOUNDED_OP_ACTIONS: dict[str, str] = {
    "NO_MEMORY_REQUIRED": "NONE",
    "EXISTING_CONTEXT_SUFFICIENT": "REUSE_CONTEXT",
    "EXACT_MEMORY_LOOKUP": "EXACT_MEMORY_LOOKUP",
    "SEMANTIC_MEMORY_LOOKUP": "SEMANTIC_MEMORY_LOOKUP",
    "ENTITY_LOOKUP": "ENTITY_LOOKUP",
    "GRAPH_TRAVERSAL": "GRAPH_TRAVERSAL",
    "MULTI_HOP_QUERY": "MULTI_HOP_QUERY",
    "MEMORY_CONSOLIDATION": "MEMORY_CONSOLIDATION",
    "MEMORY_WRITE_REQUIRED": "MEMORY_WRITE",
    "MEMORY_UPDATE_REQUIRED": "MEMORY_UPDATE",
}


def build_brain_decision_state(input_text: str, available_context: str = "", task_type: str = "routing") -> dict[str, Any]:
    """Build deterministic compact state payload shared identically across candidate models."""
    return {
        "task_type": task_type,
        "available_context": (available_context or "(none)").strip()[:6000],
        "user_request": (input_text or "").strip()[:6000],
    }


def build_brain_decision_questions(
    task_type: str = "routing",
    available_actions: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Construct SystemOne questions (`choice` + `noul`) for Brain decisions."""
    if task_type == "supersede_check":
        return {
            "replaces": {
                "type": "noul",
                "instructions": "Does the NEW rule contradict, reverse, narrow, or replace the OLD rule so OLD should no longer be followed?",
                "criteria": {
                    "true": "NEW changes or replaces what OLD said about the same topic",
                    "false": "Different topics, or NEW only adds compatible detail",
                },
            },
        }
    if task_type == "brief_scope":
        # economy.py (2026-12-14): is a subagent's brief scoped enough that it won't explore the repo? Scored against
        # what real subagents then read (eval/brain_eval/brief_scope.py).
        return {
            "scoped": {
                "type": "noul",
                "instructions": "Does this brief for a coding subagent name the concrete files, line ranges, symbols or "
                                "prior findings to work from, so the subagent can do its task without exploring the repository?",
                "criteria": {
                    "true": "Names specific files/lines/symbols or hands over findings; the work is bounded",
                    "false": "Open-ended: investigate, survey, find, review or audit an area without saying where to look",
                },
            },
        }
    if task_type == "cache_reuse":
        return {
            "cache_reuse": {
                "type": "noul",
                "instructions": "Can previously retrieved Brain context/evidence answer this request without querying GraphKV or memory again?",
            },
        }

    decision_criteria = AGENT_DECISIONS
    if available_actions:
        filtered = {k: AGENT_DECISIONS.get(k, k) for k in available_actions if k in AGENT_DECISIONS or k}
        if filtered:
            decision_criteria = filtered

    return {
        "intent": {
            "type": "choice",
            "instructions": "Classify the user's primary coding-agent request intent given user_request and available_context.",
            "criteria": INTENT_CLASSES,
        },
        "graphkv_op": {
            "type": "choice",
            "instructions": "Select the exact bounded Brain / GraphKV operation needed next given available_context and user_request.",
            "criteria": GRAPHKV_OPS,
        },
        "decision": {
            "type": "choice",
            "instructions": "Choose the next agent orchestration action.",
            "criteria": decision_criteria,
        },
        "requires_memory": {
            "type": "noul",
            "instructions": "Does this request require retrieving external Brain memory, GraphKV code index, or repo files not already in available_context?",
        },
    }


@dataclass
class System1Result:
    intent: str
    decision: str
    confidence: float
    scores: dict[str, dict[str, float]]
    requires_memory: bool
    graphkv_operation: str
    requires_escalation: bool
    reason_code: str
    model: str
    latency_ms: float
    # Extended telemetry for Brain routing, confidence checks, and auditing
    intent_confidence: float = 0.0
    graphkv_confidence: float = 0.0
    decision_confidence: float = 0.0
    requires_memory_prob: float = 0.5
    none_probability: float = 0.0
    context_sufficient: bool = False
    raw_confidence: float = 0.0
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "decision": self.decision,
            "confidence": round(float(self.confidence), 4),
            "scores": self.scores,
            "requires_memory": bool(self.requires_memory),
            "graphkv_operation": self.graphkv_operation,
            "requires_escalation": bool(self.requires_escalation),
            "reason_code": self.reason_code,
            "model": self.model,
            "latency_ms": round(float(self.latency_ms), 2),
            "details": {
                "intent_confidence": round(float(self.intent_confidence), 4),
                "graphkv_confidence": round(float(self.graphkv_confidence), 4),
                "decision_confidence": round(float(self.decision_confidence), 4),
                "requires_memory_prob": round(float(self.requires_memory_prob), 4),
                "none_probability": round(float(self.none_probability), 4),
                "context_sufficient": bool(self.context_sufficient),
                "raw_confidence": round(float(self.raw_confidence), 4),
                "fallback_used": bool(self.fallback_used),
            },
        }
