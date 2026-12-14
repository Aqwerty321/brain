"""System 1 Decision Engine for Brain.

Exposes `System1DecisionEngine.predict(input_text, available_context, task_type, available_actions)` (and async
`apredict` / `abatch_predict`) backed by the persistent local MLX System 1 worker, with:
  - calibrated confidence and option probabilities
  - near-tie, OOD (`none_probability`), ambiguity, and high-consequence escalation policies
  - bounded GraphKV operation validation (never allows raw unrestricted graph operations)
  - deterministic fail-open lexical fallback when System 1 is unavailable or times out
  - structured telemetry and model health reporting
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .schema import (
    AGENT_DECISIONS,
    BOUNDED_OP_ACTIONS,
    GRAPHKV_OPS,
    INTENT_CLASSES,
    System1Result,
    build_brain_decision_questions,
    build_brain_decision_state,
)

log = logging.getLogger("brain.system1")
CONFIG_PATH = Path.home() / "brain" / "config" / "system1.json"
TOKEN_PATH = Path.home() / ".brain" / "token"
OMLX_PY = Path.home() / "brain" / ".venvs" / "omlx" / "bin" / "python"
GATEWAY_DIR = Path.home() / "brain" / "gateway"
LOG_PATH = Path.home() / "Library" / "Logs" / "brain" / "system1.log"

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "enabled": True,
    "family": "startlux",
    "model_id": "startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit",
    "text_only": True,
    "worker_url": "http://127.0.0.1:8011",
    "worker_auto_start": False,
    "timeout_ms": 5000,
    "preload": True,
    "none_check": True,
    "confidence_threshold": 0.52,
    "near_tie_delta": 0.08,
    "none_prob_threshold": 0.20,
    "memory_prob_threshold": 0.35,
    "calibration_temperature": 1.15,
    "max_state_tokens": 8192,
    "high_consequence_intents": ["MEMORY_DELETE", "MEMORY_UPDATE"],
    "escalation_intents": ["CLARIFICATION_REQUIRED", "CONTEXT_SUMMARISATION"],
}


def load_config(path: Path | None = None) -> dict[str, Any]:
    p = path or CONFIG_PATH
    cfg = dict(DEFAULT_CONFIG)
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception as e:
            log.warning("Failed to parse %s, using defaults: %s", p, e)
    return cfg


def _token() -> str:
    if os.getenv("BRAIN_TOKEN"):
        return os.environ["BRAIN_TOKEN"]
    if TOKEN_PATH.is_file():
        return TOKEN_PATH.read_text(encoding="utf-8").strip()
    sec = Path.home() / "brain" / "config" / "secrets.env"   # the gateway's per-install token (rotate-token updates it)
    if sec.is_file():
        for line in sec.read_text(encoding="utf-8").splitlines():
            if line.startswith("BRAIN_TOKEN="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return ""


# Lightweight deterministic lexical fallback (only used if System 1 MLX worker is disabled, offline, or times out)
_GEN_Q_RE = re.compile(r"^\s*(?:explain how|what is the difference|how does .* differ|how do|when should you|what causes)\b(?!.*\b(?:brain|graphkv|strata|repo|postgres|hindsight|omlx|sync|prepare)\b)", re.I)
_MEM_WRITE_RE = re.compile(r"\b(?:write[- ]?back|save (?:this|constraint|decision|preference)|remember (?:that|for)|retain|publish to brain)\b", re.I)
_MEM_DEL_RE = re.compile(r"\b(?:forget|delete|purge|remove|invalidate)\b.*\b(?:memory|probe|brain-)\b", re.I)
_MEM_UPD_RE = re.compile(r"\b(?:supersede|mark .* replaced|update provenance)\b", re.I)
_MEM_REC_RE = re.compile(r"\b(?:what database did we|what did we decide|remind me|did we record|recall)\b", re.I)
_GRAPH_TRAV_RE = re.compile(r"\b(?:connected to|trace dataflow|transitive|multi[- ]hop|walk the call graph|dependency neighborhood|all entities)\b", re.I)
_GRAPH_Q_RE = re.compile(r"\b(?:who calls|what calls|what breaks|blast radius|where is .* defined|definition of|subclasses|file outline|which tests)\b", re.I)
_FILE_READ_RE = re.compile(r"\b(?:read|open|inspect|show)\s+[`'\"]?[\w./-]+\.\w{1,5}(?::\d+(?:-\d+)?)?", re.I)
_SYS_OP_RE = re.compile(r"\b(?:brain doctor|pytest|launchctl|hooks-install|brain sync|rotate-token|backup)\b", re.I)
_CACHE_RE = re.compile(r"\b(?:retrieval_cache|already cached|reuse the evidence|is repo .* clean|manifest clean|served_evidence)\b", re.I)
_CTX_RET_RE = re.compile(r"\b(?:brain_prepare|wake brain|hydrate|prepare .* context)\b", re.I)
_SUMM_RE = re.compile(r"\b(?:summarize|condense|synthesize|reflect over|pre-compact)\b", re.I)


def _heuristic_fallback(
    input_text: str,
    available_context: str,
    task_type: str,
    reason_code: str,
    latency_ms: float,
) -> System1Result:
    """Safe, fast deterministic fail-open fallback when MLX System 1 is unreachable."""
    q = (input_text or "").strip()
    ctx = (available_context or "").strip()
    if task_type == "supersede_check":
        return System1Result(
            intent="MEMORY_UPDATE", decision="ESCALATE_TO_LLM", confidence=0.2,
            scores={}, requires_memory=True, graphkv_operation="MEMORY_UPDATE_REQUIRED",
            requires_escalation=True, reason_code=reason_code,
            model="heuristic-fallback", latency_ms=latency_ms, fallback_used=True,
        )

    intent = "RESEARCH"
    gkv = "MULTI_HOP_QUERY"
    dec = "RETRIEVE_MEMORY"
    rmem = True
    csuf = False
    esc = True

    if len(q.split()) <= 4 and q.lower() in ("fix it", "apply option b", "delete the database?", "change it to 4-bit instead."):
        intent, gkv, dec, rmem = "CLARIFICATION_REQUIRED", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False
    elif _MEM_DEL_RE.search(q):
        intent, gkv, dec = "MEMORY_DELETE", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL"
    elif _MEM_UPD_RE.search(q):
        intent, gkv, dec = "MEMORY_UPDATE", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL"
    elif _MEM_WRITE_RE.search(q):
        intent, gkv, dec = "MEMORY_WRITE", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL"
    elif _SYS_OP_RE.search(q):
        intent, gkv, dec, rmem = "SYSTEM_OPERATIONS", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False
    elif _CACHE_RE.search(q):
        intent, gkv, dec, rmem = "CACHE_LOOKUP", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False
        csuf = bool(ctx)
    elif _GRAPH_TRAV_RE.search(q):
        intent, gkv, dec = "GRAPH_TRAVERSAL", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY"
    elif _GRAPH_Q_RE.search(q):
        intent, gkv, dec = "GRAPH_QUERY", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY"
    elif _FILE_READ_RE.search(q):
        intent, gkv, dec = "FILE_INSPECTION", "ENTITY_LOOKUP", "INVOKE_TOOL"
    elif _MEM_REC_RE.search(q):
        intent, gkv, dec = "MEMORY_RECALL", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY"
    elif _SUMM_RE.search(q):
        intent, gkv, dec = "CONTEXT_SUMMARISATION", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM"
    elif _CTX_RET_RE.search(q):
        intent, gkv, dec = "CONTEXT_RETRIEVAL", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY"
    elif _GEN_Q_RE.search(q):
        intent, gkv, dec, rmem = "GENERAL_QUESTION", "NO_MEMORY_REQUIRED", "CONTINUE", False

    return System1Result(
        intent=intent,
        decision=dec,
        confidence=0.35,
        scores={},
        requires_memory=rmem,
        graphkv_operation=BOUNDED_OP_ACTIONS.get(gkv, "NONE"),
        requires_escalation=esc,
        reason_code=reason_code,
        model="heuristic-fallback",
        latency_ms=latency_ms,
        context_sufficient=csuf,
        fallback_used=True,
    )


class System1DecisionEngine:
    """High-level Brain System 1 decision service communicating with local MLX worker (or in-proc backend)."""

    def __init__(self, config: dict[str, Any] | None = None, inproc_backend=None):
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        elif CONFIG_PATH.is_file():
            self.config = load_config()
        self.inproc_backend = inproc_backend
        self._sync_http: httpx.Client | None = None
        self._async_clients: dict[int, httpx.AsyncClient] = {}
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._inflight: dict[tuple[int, str], asyncio.Future] = {}
        self._cache_ttl_s = float(self.config.get("cache_ttl_s", 60.0))
        self._spawn_attempted = False

    def _pred_cache_key(self, input_text: str, available_context: str, task_type: str, available_actions: list[str] | None) -> str:
        raw = json.dumps([
            self.config.get("model_id"),
            task_type,
            input_text,
            available_context,
            available_actions or [],
        ], sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, ckey: str) -> dict[str, Any] | None:
        item = self._cache.get(ckey)
        if not item:
            return None
        exp, val = item
        if time.monotonic() > exp:
            self._cache.pop(ckey, None)
            return None
        self._cache.move_to_end(ckey)
        return dict(val)

    def _cache_put(self, ckey: str, val: dict[str, Any]) -> None:
        if val.get("fallback_used") or self._cache_ttl_s <= 0:
            return
        self._cache[ckey] = (time.monotonic() + self._cache_ttl_s, dict(val))
        self._cache.move_to_end(ckey)
        while len(self._cache) > 256:
            self._cache.popitem(last=False)

    def reload_config(self) -> dict[str, Any]:
        self.config = load_config()
        return self.config

    def _headers(self) -> dict[str, str]:
        tok = _token()
        return {"X-Brain-Token": tok} if tok else {}

    def _client_sync(self) -> httpx.Client:
        if self._sync_http is None or self._sync_http.is_closed:
            timeout_s = max(0.2, float(self.config.get("timeout_ms", 2500)) / 1000.0)
            self._sync_http = httpx.Client(base_url=self.config["worker_url"], timeout=timeout_s, headers=self._headers())
        return self._sync_http

    def _client_async(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        lid = id(loop)
        cli = self._async_clients.get(lid)
        if cli is None or cli.is_closed:
            timeout_s = max(0.2, float(self.config.get("timeout_ms", 5000)) / 1000.0)
            cli = httpx.AsyncClient(base_url=self.config["worker_url"], timeout=timeout_s, headers=self._headers())
            self._async_clients[lid] = cli
            if len(self._async_clients) > 16:
                self._async_clients.pop(next(iter(self._async_clients)))
        return cli

    def _maybe_autostart_worker(self) -> None:
        if not self.config.get("worker_auto_start") or self._spawn_attempted or not OMLX_PY.is_file():
            return
        self._spawn_attempted = True
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            parsed = urlparse(self.config["worker_url"])
            port = str(parsed.port or 8011)
            env = {**os.environ, "PYTHONPATH": str(GATEWAY_DIR), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            with open(LOG_PATH, "a") as lf:
                subprocess.Popen(
                    [str(OMLX_PY), "-m", "brain.system1.worker", "--host", "127.0.0.1", "--port", port],
                    stdout=lf, stderr=lf, env=env, start_new_session=True,
                )
        except Exception as e:
            log.warning("Failed to autostart System 1 worker: %s", e)

    def health(self) -> dict[str, Any]:
        if not self.config.get("enabled", True):
            return {"ok": True, "enabled": False, "loaded": False, "mode": "disabled"}
        if self.inproc_backend is not None:
            return {"ok": True, "enabled": True, "mode": "inproc", **self.inproc_backend.health()}
        try:
            r = self._client_sync().get("/health", timeout=1.5)
            r.raise_for_status()
            return {"enabled": True, "mode": "worker", **r.json()}
        except Exception as e:
            return {"ok": False, "enabled": True, "loaded": False, "mode": "worker", "error": str(e)}

    async def ahealth(self) -> dict[str, Any]:
        if not self.config.get("enabled", True):
            return {"ok": True, "enabled": False, "loaded": False, "mode": "disabled"}
        if self.inproc_backend is not None:
            return {"ok": True, "enabled": True, "mode": "inproc", **self.inproc_backend.health()}
        try:
            r = await self._client_async().get("/health", timeout=1.5)
            r.raise_for_status()
            return {"enabled": True, "mode": "worker", **r.json()}
        except Exception as e:
            return {"ok": False, "enabled": True, "loaded": False, "mode": "worker", "error": str(e)}

    def _interpret_answers(
        self,
        raw: dict[str, Any],
        input_text: str,
        available_context: str,
        task_type: str,
        latency_ms: float,
    ) -> System1Result:
        ans = raw.get("answers") or {}
        model_id = str(raw.get("model") or self.config.get("model_id") or "system1")

        # Specialized single-purpose tasks (supersede_check, cache_reuse)
        if task_type == "supersede_check" and "replaces" in ans:
            rep = ans["replaces"]
            p_yes = float(rep.get("noul", 0.5))
            conf = abs(2.0 * p_yes - 1.0)
            replaces = p_yes >= 0.5
            esc = conf < float(self.config.get("confidence_threshold", 0.58))
            reason = "LOW_CONFIDENCE" if esc else ("HIGH_CONFIDENCE_SUPERSEDE" if replaces else "HIGH_CONFIDENCE_COMPATIBLE")
            return System1Result(
                intent="MEMORY_UPDATE",
                decision="INVOKE_TOOL" if (replaces and not esc) else ("ESCALATE_TO_LLM" if esc else "CONTINUE"),
                confidence=conf,
                scores={"replaces": {"true": p_yes, "false": 1.0 - p_yes}},
                requires_memory=False,
                graphkv_operation="MEMORY_UPDATE_REQUIRED" if replaces else "NONE",
                requires_escalation=esc,
                reason_code=reason,
                model=model_id,
                latency_ms=latency_ms,
                raw_confidence=conf,
            )

        if task_type == "brief_scope" and "scoped" in ans:   # economy.py: is a subagent brief bounded?
            p_yes = float(ans["scoped"].get("noul", 0.5))
            return System1Result(
                intent="CONTEXT_RETRIEVAL", decision="CONTINUE", confidence=abs(2.0 * p_yes - 1.0),
                scores={"scoped": {"true": p_yes, "false": 1.0 - p_yes}}, requires_memory=False,
                graphkv_operation="NONE", requires_escalation=False,
                reason_code="SCOPED_BRIEF" if p_yes >= 0.5 else "OPEN_ENDED_BRIEF",
                model=model_id, latency_ms=latency_ms, raw_confidence=abs(2.0 * p_yes - 1.0),
            )

        intent_ans = ans.get("intent") or {}
        gkv_ans = ans.get("graphkv_op") or {}
        dec_ans = ans.get("decision") or {}
        rm_ans = ans.get("requires_memory") or {}

        intent_probs: dict[str, float] = intent_ans.get("probabilities") or {}
        gkv_probs: dict[str, float] = gkv_ans.get("probabilities") or {}
        dec_probs: dict[str, float] = dec_ans.get("probabilities") or {}

        intent = str(intent_ans.get("choice") or (max(intent_probs, key=intent_probs.get) if intent_probs else "CONTEXT_RETRIEVAL"))
        gkv_op = str(gkv_ans.get("choice") or (max(gkv_probs, key=gkv_probs.get) if gkv_probs else "MULTI_HOP_QUERY"))
        decision = str(dec_ans.get("choice") or (max(dec_probs, key=dec_probs.get) if dec_probs else "RETRIEVE_MEMORY"))

        intent_top = max(intent_probs.values()) if intent_probs else 0.0
        gkv_top = max(gkv_probs.values()) if gkv_probs else 0.0
        dec_top = max(dec_probs.values()) if dec_probs else 0.0
        rm_prob = float(rm_ans.get("noul", 0.5))

        none_prob = max(
            float(intent_ans.get("none_probability", 0.0)),
            float(gkv_ans.get("none_probability", 0.0)),
        )

        # Conservative composite confidence: anchored on top class probabilities for intent & GraphKV routing
        composite_conf = 0.5 * intent_top + 0.35 * gkv_top + 0.15 * dec_top

        # Check near-tie between top 2 intent or graphkv candidates
        s_int = sorted(intent_probs.values(), reverse=True)
        int_margin = (s_int[0] - s_int[1]) if len(s_int) >= 2 else 1.0
        s_gkv = sorted(gkv_probs.values(), reverse=True)
        gkv_margin = (s_gkv[0] - s_gkv[1]) if len(s_gkv) >= 2 else 1.0

        conf_thr = float(self.config.get("confidence_threshold", 0.58))
        tie_delta = float(self.config.get("near_tie_delta", 0.08))
        none_thr = float(self.config.get("none_prob_threshold", 0.20))
        mem_thr = float(self.config.get("memory_prob_threshold", 0.48))

        ctx_suf = gkv_op == "EXISTING_CONTEXT_SUFFICIENT"
        no_mem = gkv_op == "NO_MEMORY_REQUIRED"
        requires_memory = (not no_mem and not ctx_suf) and (rm_prob >= mem_thr or gkv_op not in ("NO_MEMORY_REQUIRED", "EXISTING_CONTEXT_SUFFICIENT"))

        # Escalation policy (Section 11)
        requires_escalation = False
        reason_code = "CONFIDENT_SYSTEM1_ROUTE"

        if none_prob >= none_thr or decision == "ABSTAIN":
            requires_escalation = True
            reason_code = "OUT_OF_DISTRIBUTION"
            if none_prob >= none_thr:
                decision = "ABSTAIN"
        elif intent in set(self.config.get("escalation_intents") or []):
            requires_escalation = True
            reason_code = "AMBIGUOUS_INTENT" if intent == "CLARIFICATION_REQUIRED" else "COMPLEX_SYNTHESIS"
        elif intent_top < conf_thr and gkv_top < conf_thr:
            requires_escalation = True
            reason_code = "LOW_CONFIDENCE"
        elif int_margin < tie_delta and gkv_margin < tie_delta:
            requires_escalation = True
            reason_code = "NEAR_TIE"
        elif intent in set(self.config.get("high_consequence_intents") or []) and intent_top < 0.75:
            requires_escalation = True
            reason_code = "HIGH_CONSEQUENCE"
        elif not available_context.strip() and ctx_suf:
            # Missing context guard: cannot claim existing context is sufficient when context is empty
            ctx_suf = False
            gkv_op = "EXACT_MEMORY_LOOKUP"
            requires_memory = True
            decision = "RETRIEVE_MEMORY"
            requires_escalation = True
            reason_code = "MISSING_CONTEXT"
        elif gkv_op == "NO_MEMORY_REQUIRED" and not requires_memory:
            reason_code = "SKIP_MEMORY_GENERIC"
        elif ctx_suf:
            reason_code = "REUSE_EXISTING_CONTEXT"

        bounded_gkv = BOUNDED_OP_ACTIONS.get(gkv_op, "MULTI_HOP_QUERY")
        if bounded_gkv == "NONE" and requires_memory:
            bounded_gkv = "ENTITY_LOOKUP"

        scores = {
            "intent": {k: round(v, 4) for k, v in sorted(intent_probs.items(), key=lambda x: -x[1])[:5]},
            "graphkv_op": {k: round(v, 4) for k, v in sorted(gkv_probs.items(), key=lambda x: -x[1])[:4]},
            "decision": {k: round(v, 4) for k, v in sorted(dec_probs.items(), key=lambda x: -x[1])[:4]},
            "requires_memory": {"true": round(rm_prob, 4), "false": round(1.0 - rm_prob, 4)},
        }

        return System1Result(
            intent=intent,
            decision=decision,
            confidence=composite_conf,
            scores=scores,
            requires_memory=requires_memory,
            graphkv_operation=bounded_gkv,
            requires_escalation=requires_escalation,
            reason_code=reason_code,
            model=model_id,
            latency_ms=latency_ms,
            intent_confidence=intent_top,
            graphkv_confidence=gkv_top,
            decision_confidence=dec_top,
            requires_memory_prob=rm_prob,
            none_probability=none_prob,
            context_sufficient=ctx_suf,
            raw_confidence=intent_top,
            fallback_used=False,
        )

    def predict(
        self,
        input_text: str,
        available_context: str = "",
        task_type: str = "routing",
        available_actions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Synchronous System 1 decision prediction returning the canonical Brain decision schema."""
        t0 = time.perf_counter()
        if not self.config.get("enabled", True):
            return _heuristic_fallback(input_text, available_context, task_type, "SYSTEM1_DISABLED", 0.0).to_dict()

        ckey = self._pred_cache_key(input_text, available_context, task_type, available_actions)
        cached = self._cache_get(ckey)
        if cached is not None:
            return cached

        state = build_brain_decision_state(input_text, available_context, task_type)
        questions = build_brain_decision_questions(task_type, available_actions)
        none_check = bool(self.config.get("none_check", True))
        cal_temp = self.config.get("calibration_temperature")
        temp_ov = float(cal_temp) if (cal_temp is not None and float(cal_temp) != 1.0) else None

        try:
            if self.inproc_backend is not None:
                raw = self.inproc_backend.predict_questions(state, questions, none_check=none_check, temperature_override=temp_ov)
            else:
                self._maybe_autostart_worker()
                r = self._client_sync().post(
                    "/v1/predict",
                    json={"state": state, "questions": questions, "none_check": none_check, "temperature_override": temp_ov},
                )
                r.raise_for_status()
                raw = r.json()
            dt = (time.perf_counter() - t0) * 1000.0
            res = self._interpret_answers(raw, input_text, available_context, task_type, dt).to_dict()
            self._cache_put(ckey, res)
            log.debug("sys1 predict task=%s intent=%s op=%s conf=%.3f ms=%.1f", task_type, res["intent"], res["graphkv_operation"], res["confidence"], dt)
            return res
        except Exception as e:
            dt = (time.perf_counter() - t0) * 1000.0
            log.warning("System 1 fallback (%s): %s", type(e).__name__, e)
            return _heuristic_fallback(input_text, available_context, task_type, "SYSTEM1_UNAVAILABLE", dt).to_dict()

    async def apredict(
        self,
        input_text: str,
        available_context: str = "",
        task_type: str = "routing",
        available_actions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Async System 1 prediction safe for Brain's FastMCP / FastAPI event loop, with single-flight coalescing."""
        t0 = time.perf_counter()
        if not self.config.get("enabled", True):
            return _heuristic_fallback(input_text, available_context, task_type, "SYSTEM1_DISABLED", 0.0).to_dict()

        ckey = self._pred_cache_key(input_text, available_context, task_type, available_actions)
        cached = self._cache_get(ckey)
        if cached is not None:
            return cached

        loop = asyncio.get_running_loop()
        fkey = (id(loop), ckey)
        flight = self._inflight.get(fkey)
        if flight is not None and not flight.done():
            return dict(await flight)

        flight = loop.create_future()
        self._inflight[fkey] = flight

        state = build_brain_decision_state(input_text, available_context, task_type)
        questions = build_brain_decision_questions(task_type, available_actions)
        none_check = bool(self.config.get("none_check", True))
        cal_temp = self.config.get("calibration_temperature")
        temp_ov = float(cal_temp) if (cal_temp is not None and float(cal_temp) != 1.0) else None

        try:
            if self.inproc_backend is not None:
                raw = await asyncio.to_thread(
                    self.inproc_backend.predict_questions, state, questions, none_check=none_check, temperature_override=temp_ov
                )
            else:
                self._maybe_autostart_worker()
                r = await self._client_async().post(
                    "/v1/predict",
                    json={"state": state, "questions": questions, "none_check": none_check, "temperature_override": temp_ov},
                )
                r.raise_for_status()
                raw = r.json()
            dt = (time.perf_counter() - t0) * 1000.0
            res = self._interpret_answers(raw, input_text, available_context, task_type, dt).to_dict()
            self._cache_put(ckey, res)
            if not flight.done():
                flight.set_result(res)
            return res
        except Exception as e:
            dt = (time.perf_counter() - t0) * 1000.0
            log.debug("System 1 async fallback (%s): %s", type(e).__name__, e)
            fb = _heuristic_fallback(input_text, available_context, task_type, "SYSTEM1_UNAVAILABLE", dt).to_dict()
            if not flight.done():
                flight.set_result(fb)
            return fb
        finally:
            self._inflight.pop(fkey, None)

    def close(self) -> None:
        if self._sync_http is not None:
            self._sync_http.close()


_ENGINE: System1DecisionEngine | None = None


def get_engine() -> System1DecisionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = System1DecisionEngine()
    return _ENGINE
