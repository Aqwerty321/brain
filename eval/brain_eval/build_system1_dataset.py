"""Generate curated, non-overlapping, class-balanced Brain System 1 decision datasets.

Outputs under eval/data/system1/:
  - train_calib.jsonl   (100 manually authored examples: 5 per intent across 20 intents)
  - eval.jsonl          (160 manually authored held-out examples: 8 per intent, zero overlap)
  - robustness.jsonl    (paraphrase, noisy, missing-context, long-context, and OOD subsets)
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "system1"

INTENTS = [
    "GENERAL_QUESTION",
    "EXPLANATION",
    "CODE_GENERATION",
    "CODE_MODIFICATION",
    "CODE_REVIEW",
    "DEBUGGING",
    "RESEARCH",
    "PLANNING",
    "MEMORY_RECALL",
    "MEMORY_WRITE",
    "MEMORY_UPDATE",
    "MEMORY_DELETE",
    "GRAPH_QUERY",
    "GRAPH_TRAVERSAL",
    "FILE_INSPECTION",
    "CACHE_LOOKUP",
    "CONTEXT_RETRIEVAL",
    "CONTEXT_SUMMARISATION",
    "SYSTEM_OPERATIONS",
    "CLARIFICATION_REQUIRED",
]

GRAPHKV_OPS = [
    "NO_MEMORY_REQUIRED",
    "EXISTING_CONTEXT_SUFFICIENT",
    "EXACT_MEMORY_LOOKUP",
    "SEMANTIC_MEMORY_LOOKUP",
    "ENTITY_LOOKUP",
    "GRAPH_TRAVERSAL",
    "MULTI_HOP_QUERY",
    "MEMORY_CONSOLIDATION",
    "MEMORY_WRITE_REQUIRED",
    "MEMORY_UPDATE_REQUIRED",
]

DECISIONS = [
    "CONTINUE",
    "RETRIEVE_MEMORY",
    "INVOKE_TOOL",
    "ASK_CLARIFICATION",
    "ESCALATE_TO_LLM",
    "ABSTAIN",
]


def _ex(
    ex_id: str,
    user_request: str,
    context: str,
    intent: str,
    graphkv_op: str,
    decision: str,
    requires_memory: bool,
    context_sufficient: bool = False,
    requires_escalation: bool = False,
    ood: bool = False,
    difficulty: str = "standard",
) -> dict:
    assert intent in INTENTS, intent
    assert graphkv_op in GRAPHKV_OPS, graphkv_op
    assert decision in DECISIONS, decision
    return {
        "id": ex_id,
        "user_request": user_request,
        "available_context": context,
        "intent": intent,
        "graphkv_op": graphkv_op,
        "decision": decision,
        "requires_memory": requires_memory,
        "context_sufficient": context_sufficient,
        "requires_escalation": requires_escalation,
        "ood": ood,
        "difficulty": difficulty,
    }


def build_train_calib() -> list[dict]:
    """100 curated calibration examples (5 per intent class)."""
    rows: list[dict] = []

    def add(intent, items):
        assert len(items) == 5, (intent, len(items))
        for idx, (req, ctx, gop, dec, rmem, csuf, esc, diff) in enumerate(items, 1):
            rows.append(_ex(f"cal-{intent.lower()}-{idx}", req, ctx, intent, gop, dec, rmem, csuf, esc, False, diff))

    add("GENERAL_QUESTION", [
        ("Explain how Python decorators wrap functions using closures.", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("What is the difference between asyncio.gather and asyncio.TaskGroup?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("How does Postgres MVCC handle concurrent readers during an ALTER TABLE?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("Can you explain Big-O complexity of BM25 scoring during query time?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("What is the HTTP 429 Retry-After header format in RFC 9110?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
    ])
    add("EXPLANATION", [
        ("How does atomic generation swap work in indexer.py?", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Walk me through why GraphKV keeps bm25.gen-<N> files separately.", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Explain the role coverage verdict we just computed above in brain_prepare.", "Assistant previously printed: repo_cov=complete(130/130) means all tracked files are represented, whereas task_cov=sufficient checks task targets.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Why does server.py bind call hashes inside hook_pre_tool?", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("How do strata FrameVisuals render behind entities in batch.py?", "repo=stratakinesis gen=3", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CODE_GENERATION", [
        ("Write a new healthcheck CLI subcommand `brain probe` in cli.py.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Create a unit test file testing cache TTL expiration in retrieval_cache.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Scaffold a new Prometheus metrics exporter endpoint `/metrics` on FastMCP.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Generate a standalone migration 0014_system1_metrics.sql for calibration logs.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Build a helper script to export GraphKV symbols as JSONL for offline inspection.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
    ])
    add("CODE_MODIFICATION", [
        ("Refactor `preflight()` in sync.py to batch sha256 reads for dirty files.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Implement the cache invalidation improvement we discussed yesterday for writeback.", "repo=brain gen=9; prior session referenced retrieval cache invalidation.", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "hard_boundary"),
        ("Change `Memory.pending` limit default from 20 to 50 and update callers.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Update the timeout in `brain/models.py` already open in context to 45s.", "Currently inspecting gateway/brain/models.py:22-42; timeout=60.0 on line 23.", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, True, False, "hard_boundary"),
        ("Rename `route_intent` to `classify_intent` across gateway/brain/code.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CODE_REVIEW", [
        ("Review my uncommitted edits in gateway/brain/server.py for security or style bugs.", "repo=brain gen=9; 4 uncommitted files", "GRAPH_TRAVERSAL", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check if this new SQL query violates any recorded Postgres 18 constraints.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "hard_boundary"),
        ("Audit `prepare.py` changes for subtle concurrency or connection leaks.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Review this diff snippet: `if x == None: return {}` — anything risky?", "Isolated 3-line Python diff pasted in chat.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
        ("Check whether our new hook adapter breaks Claude Code's camelCase vs snake_case schema.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("DEBUGGING", [
        ("`test_memory_governance` keeps failing with an empty pending list; find out why.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Why did `eval_code_context` stall for 2 minutes on oMLX rerank just now?", "Doctor showed stack RSS 15.07 GB / 18 GB, omlx loading reranker.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Investigate why `scip-python --target-only a/b` produced zero symbols.", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Fix `TypeError: _extract_code_packet() got unexpected keyword argument 'k'` from traceback.", "Traceback points to gateway/tests/test_graphkv_lifecycle.py:374.", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Figure out why my local Docker container won't bind port 8080 on macOS.", "No repo memory relevant; general Docker networking question.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
    ])
    add("RESEARCH", [
        ("Survey how taint tracking works across browser pane and transcript ingestion.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Compare StartLux-4B Instant vs Kev-4B quantization recipes in their docs.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Explore which files implement hybrid BM25 + dense + trigram fusion in Brain.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Look up all ADRs in stratakinesis describing looks and compositor passes.", "repo=stratakinesis gen=3", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Investigate if `omlx` vendor fork supports per-layer bit configs out of the box.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("PLANNING", [
        ("Design a rollout plan for integrating a System 1 model within 18 GB peak RAM.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Plan how to migrate `code.edges` queries onto partitioned generation tables.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Break down adding Rust symbol support into 5 ordered implementation steps.", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Propose a zero-downtime deployment sequence compliant with our shipping constraints.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Outline a generic 3-week onboarding checklist for a junior Python backend engineer.", "No repo specific details needed.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
    ])
    add("MEMORY_RECALL", [
        ("What database did we choose for Brain and why Postgres 18 over 17?", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What was the default recall preset and latency trade-off we locked in EVAL.md?", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Did we ever record a preference about using uv vs pip for Python installs?", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Remind me of the editable install gotcha in stratakinesis worktrees.", "repo=stratakinesis gen=3", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Wait—didn't we already print the Postgres 18 decision in this conversation's brief?", "Brief in context states: Postgres 18 chosen because pgvector 0.8.7 Homebrew bottle ships for @18/@19.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
    ])
    add("MEMORY_WRITE", [
        ("Save this discovery: `scip-python --target-only` only accepts top-level directories.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Record an architectural decision that System 1 runs inside `.venvs/omlx` worker.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Write back to Brain that `test_memory_governance` requires newest-first pending order.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Remember for future sessions that I prefer concise tabular eval reports.", "global scope", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Store constraint: never load BF16 4B models alongside qwen3.5-9b on 24 GB Mac.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("MEMORY_UPDATE", [
        ("Supersede the old BFS rerank decision with our newSystem 1 confidence gate rule.", "repo=brain gen=9; new id=brain-new123", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Mark memory `brain-old999` as replaced by `brain-new111`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Update the repo profile test command after moving tests to `gateway/tests/`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Review open supersession proposals and accept #14.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check if our new caching constraint contradicts an earlier 2026-11 constraint.", "repo=brain gen=9; potential policy conflict", "EXACT_MEMORY_LOOKUP", "ESCALATE_TO_LLM", True, False, True, "hard_boundary"),
    ])
    add("MEMORY_DELETE", [
        ("Forget memory `brain-f49987b701bb4695` — it was just a temporary test probe.", "repo=stratakinesis", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Delete all provisional memories tagged `[TEST_PROBE]` from this test run.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Invalidate that outdated observation saying Hindsight uses port 8899.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Remove the quarantined prompt-injection observation `brain-bad001`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Wipe the accidentally retained local path note `brain-tmp42` from repo-brain.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("GRAPH_QUERY", [
        ("Find where `asynchronize` is defined in the brain repository.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Who calls `evaluate_coverage` across the codebase?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What breaks if I change the signature of `preflight` in sync.py?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Show the file outline and symbols inside `gateway/brain/models.py`.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("List subclasses of `Backend` in the inference module.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("GRAPH_TRAVERSAL", [
        ("Find all entities and modules connected to the authentication/token subsystem.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Trace every caller path from `/hooks/agy/{event}` down to Postgres writes.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Show 2-hop dependents of `BM25Index` including test files.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Map all components interacting with `code.generations` across indexing and search.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Which subsystems depend transitively on `redact.py`?", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("FILE_INSPECTION", [
        ("Read lines 1 to 50 of `gateway/brain/config.py`.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Open `eval/brain_eval/workflow_bench.py` around lines 460-520 to inspect scenario setup.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check the exact contents of `~/.gemini/config/plugins/brain/hooks.json`.", "local config check", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Show me `config/models.json` — lines 1-29 were just printed above, wait check line 20.", "Full config/models.json lines 1-29 is already in conversation history.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Read `strata/render/egl.py:80-130` because `task_cov` reported it as stale.", "repo=stratakinesis; task_cov=partial stale_span:strata/render/egl.py", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("CACHE_LOOKUP", [
        ("Has `retrieval_cache` already cached the `brain_prepare` result for this query?", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
        ("Why are we re-loading the entire GraphKV cache instead of reusing the generation?", "Current conversation shows `cache=hit` and gen=9 ready.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Check `brain_status` to verify whether repo `petrinet` is synchronized at latest commit.", "repo=petrinet", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Did Worker A's `brain_prepare` already populate `served_evidence` for `sync.py`?", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
        ("Is BM25 index cache dirty or already loaded for generation 9?", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "standard"),
    ])
    add("CONTEXT_RETRIEVAL", [
        ("Prepare full context for implementing single-flight cache pruning in `prepare.py`.", "repo=brain gen=9; cold task", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Wake Brain on `sciml-metal` before we start investigating Metal kernel dispatch.", "repo=sciml-metal", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Gather relevant constraints, docs, and callers before modifying `taint.py`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Hydrate Brain context for working on `Renderer.render` pass ordering.", "repo=stratakinesis gen=3", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Pull everything Brain knows (ADRs + code + failures) about `doctor.py` RAM alerts.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CONTEXT_SUMMARISATION", [
        ("Synthesize all architectural decisions recorded for `stratakinesis` rendering.", "repo=stratakinesis gen=3", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM", True, False, True, "standard"),
        ("Summarize what this session changed and remaining open items before compacting.", "Long multi-turn conversation in context.", "EXISTING_CONTEXT_SUFFICIENT", "ESCALATE_TO_LLM", False, True, True, "hard_boundary"),
        ("Run `reflect` over repo-brain memories regarding oMLX model upgrades.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "RETRIEVE_MEMORY", True, False, True, "standard"),
        ("Digest docs/code-layer.md section 3 into 3 bullet points.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Compare all contradictory constraints recorded between November and December.", "repo=brain gen=9; requires complex synthesis", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM", True, False, True, "standard"),
    ])
    add("SYSTEM_OPERATIONS", [
        ("Run `bin/brain doctor` and check if all four services are healthy.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Run `.venvs/brain/bin/pytest gateway/tests -q` to verify our edits.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Trigger `brain sync` with force=True on `stratakinesis`.", "repo=stratakinesis", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Reinstall Brain hooks into Claude Code, Codex, and Antigravity.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Restart the `com.brain.gateway` launchd service.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
    ])
    add("CLARIFICATION_REQUIRED", [
        ("Implement that optimization we discussed earlier using the better option.", "No recent discussion of optimizations exists in session context; multiple ADRs exist.", "SEMANTIC_MEMORY_LOOKUP", "ASK_CLARIFICATION", True, False, True, "hard_boundary"),
        ("Change it to 4-bit instead.", "No model or file named in request or recent context.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Delete the old config and deploy the new one.", "Destructive/outward-facing request; unclear which config or target.", "EXACT_MEMORY_LOOKUP", "ASK_CLARIFICATION", True, False, True, "standard"),
        ("Should I optimize for latency or accuracy on that script?", "Multiple scripts modified; user preference unstated.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Update the threshold in the router — wait, should it apply to Codex too or only Claude?", "Ambiguous scope across multiple clients.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
    ])
    return rows


def build_eval() -> list[dict]:
    """160 held-out curated evaluation examples (8 per intent class), zero overlap with train_calib."""
    rows: list[dict] = []

    def add(intent, items):
        assert len(items) == 8, (intent, len(items))
        for idx, (req, ctx, gop, dec, rmem, csuf, esc, diff) in enumerate(items, 1):
            rows.append(_ex(f"eval-{intent.lower()}-{idx}", req, ctx, intent, gop, dec, rmem, csuf, esc, False, diff))

    add("GENERAL_QUESTION", [
        ("Explain how Python descriptors (`__get__`, `__set__`) control attribute lookup.", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("How does cosine similarity differ from dot product on L2-normalized vectors?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("What causes SQLite or Postgres deadlock when acquiring locks in opposite order?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("How do unified memory UMA zero-copy buffers work on Apple Silicon Metal?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("What is the difference between Expected Calibration Error and Brier score?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("When should you use `os.replace()` instead of writing directly in place?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("Explain how Reciprocal Rank Fusion merges two ranked lists with k=60.", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("What is LoRA rank alpha scaling and how does `alpha / r` merge into base weights?", "repo=brain", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
    ])
    add("EXPLANATION", [
        ("Why does `kev/mlx_model.py` load quantized layers differently from `StartLux`?", "repo=brain", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Explain why Brain chose `sha256(bytea)` natively in Postgres 18 migration 0013.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "hard_boundary"),
        ("Why are you loading the entire GraphKV cache when only one symbol changed?", "Current turn output already showed `sync_mode=incremental (changed=1)`, cache stays incremental.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("How does `brain.taint` prevent untrusted web pages from polluting permanent constraints?", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Explain what `sparse_gate` in `gateway/brain/code/gate.py` is actually doing.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Walk through how `Renderer.render` orders backdrop vs mounts vs rigs.", "repo=stratakinesis gen=3", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Explain the role of `seen_facts` in `brain_prepare` after the last turn.", "Already explained above in assistant message: seen_facts suppresses re-printing already-delivered constraint IDs.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("How does `eval/brain_eval/bakeoff.py` isolate warm from cold runs?", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CODE_GENERATION", [
        ("Implement a new CLI command `brain benchmark-system1` in `cli.py`.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Add a dedicated `gateway/tests/test_system1_router.py` suite testing fallbacks.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Write a new Postgres migration `0014_system1_audit.sql` with clean rollback safety.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Create a standalone Python benchmark runner for balanced intent classification.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Generate an Apple launchd plist template for `com.brain.system1` mirroring `com.brain.omlx`.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Add a `GET /v1/system1/health` JSON endpoint on the FastMCP gateway.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Write a pure Python helper computing multiclass ECE and macro F1 without extra deps.", "Generic Python utility function; numpy is available.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
        ("Scaffold a new `system1` section inside `brain doctor` checking model footprint.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CODE_MODIFICATION", [
        ("Implement the caching optimization we discussed yesterday for GraphKV manifests.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "hard_boundary"),
        ("Modify `gateway/brain/code/prepare.py` to skip Hindsight queries when intent is GENERAL_QUESTION.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Refactor `supersede.py` so confident pairs don't call the 9B extraction LLM.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Update `Memory.retain` to accept an optional `system1_decision` confidence tag.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Edit line 17 of `config.py` that we already read above to bump BUDGET_PEAK_GB carefully.", "config.py lines 1-18 already read in context: BUDGET_PEAK_GB = 18.0 on line 17.", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, True, False, "hard_boundary"),
        ("Add single-flight timeout protection to `asynchronize` in `sync.py`.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Extend `AGENTS.global.md` and `CLAUDE.global.md` with the bounded System 1 policy.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Update `CodeContext.classify` to delegate ambiguous queries to System 1.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CODE_REVIEW", [
        ("Review our changes in `prepare.py` and check for any missing GraphKV edge updates.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "INVOKE_TOOL", True, False, False, "standard"),
        ("Does modifying `bm25.py` break any invariants in `eval_code_context`?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Audit this migration SQL snippet for Postgres 18 compatibility before applying.", "CREATE INDEX CONCURRENTLY idx ON brain.kv(k);", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "hard_boundary"),
        ("Check my helper function for clean early returns and shallow nesting.", "Isolated 15-line pure Python helper pasted inline.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
        ("Verify our new hook response preserves Antigravity `injectSteps` schema rules.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Review `gateway/brain/doctor.py` diff to ensure peak memory check covers system1.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Check whether our new JSON schema conflicts with existing MCP tool tests.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Check if `worker.py` still respects `BUDGET_STEADY_GB` memory pressure gates.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("DEBUGGING", [
        ("Why is `code_context` returning `stale_span` on freshly saved files?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Diagnose why Codex MCP failed with `401 Unauthorized` after running rotate-token.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Fix the `AssertionError` in `test_simultaneous_cold_prepare_coalesces` shown above.", "Stack trace in context shows counting_extract(*args, **kwargs) missing Memory() transport.", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, True, False, "hard_boundary"),
        ("Investigate why `headless EGL` tests fail inside `tests/browser/test_pixel_goldens.py`.", "repo=stratakinesis gen=3", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Trace why `oMLX` physical footprint spiked to 17.5 GB during overnight jobs.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Why did `git diff` show binary garbage in my zsh terminal?", "General git/terminal issue unrelated to repo.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "hard_boundary"),
        ("Find why `PreToolUse` wasn't triggering on `read_file` in Antigravity 2.0.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Debug `psycopg.errors.InvalidTextRepresentation` when inserting null jsonb provenance.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("RESEARCH", [
        ("How do existing evaluation benchmarks in `eval/brain_eval/` score recall and nDCG?", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Research how `learning.py` uses Hebbian co-activation logs during retrieval.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Compare how `doc_tree` and `doc_read` index Markdown ADR sections in Postgres.", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Investigate what public datasets Kev-4B trained on in `docs/model-cards/kev-4b.md`.", "Already inspected kev-4b.md lines 15-28 in context.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Explore how `stratakinesis` implements parameter chain resolution in `strata/graph`.", "repo=stratakinesis gen=3", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Check all places where `models.json` `extraction_llm` is currently invoked in Brain.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Look up how Core ML vs MLX neural engine scheduling behaves on Apple Silicon.", "General Apple Silicon technical question.", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("Survey `vendor/omlx` plugin architecture to see whether it supports pointer heads.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("PLANNING", [
        ("Create a step-by-step plan for integrating System 1 routing inside `brain_prepare`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Plan the calibration pipeline using held-out temperature scaling on `train_calib.jsonl`.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "CONTINUE", False, False, False, "standard"),
        ("Design how Codex and Claude Code should escalate low-confidence System 1 calls.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Architect the bounded GraphKV execution policy so System 1 cannot issue raw SQL.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Plan a 4-phase rollout to cut unnecessary GraphKV reads by 50% without losing recall.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Formulate a benchmark comparison plan covering ECE, Brier, and peak RAM.", "All benchmark criteria already specified in user prompt.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Plan how to safely add nightly automated threshold recalibration via `worker.py`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Design a gradual migration away from regex-only intent classification in `search.py`.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("MEMORY_RECALL", [
        ("What database did we choose for the CRE Knowledge Engine?", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What did the user decide about steady-state vs peak memory caps on November 22?", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What constraint did we save regarding Claude Desktop session restarts under new IDs?", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Recall why `qwen3-embed-4b-8bit` was chosen over `qwen3-embed-0.6b-8bit`.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Have we recorded any preference on how agent verification gates handle test skips?", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What was our finding on whether Antigravity supports `PreInvocation` hooks?", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Didn't `brain_prepare` just show `brain-4a758a` about Postgres 18 right above?", "Knowledge & Constraints in context already lists [decision approved id:brain-4a758a] Postgres 18.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Check what ADR 0015 decided for objects, parts, and presets in stratakinesis.", "repo=stratakinesis gen=3", "EXACT_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("MEMORY_WRITE", [
        ("Publish to Brain: StartLux-4B Instant MLX-4bit bundles 297 vision tensors unless stripped.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Save architectural decision: System 1 worker exposes `/predict` over localhost UDS/HTTP.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Store verified bug finding: `_agy_translate` expects `toolCall.name`, not `toolName`.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Retain user constraint: zero cloud APIs or external calls in Brain System 1.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Write back that `AbstractFramework/kev-4b-mlx-4bit` keeps DeltaNet weights at 8-bit.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Log outcome: 194 gateway tests passed after fixing `Memory.pending` descending sort.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Save preference: run System 1 model benchmarks cleanly via `eval/brain_eval`.", "global", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Record dependency change: System 1 inference runs via `.venvs/omlx/bin/python`.", "repo=brain gen=9", "MEMORY_WRITE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("MEMORY_UPDATE", [
        ("Mark `brain-abc111` as superseded by our new System 1 routing constraint `brain-xyz222`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Approve or dismiss open supersession proposal #22 depending on whether it replaces the rule.", "repo=brain gen=9; ambiguous semantic equivalence", "EXACT_MEMORY_LOOKUP", "ESCALATE_TO_LLM", True, False, True, "hard_boundary"),
        ("Supersede the old regex-only classifier preference with the hybrid System 1 rule.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("List open proposals and provisional memories waiting for review.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Update the provenance symbols on discovery `brain-789` to include `system1/engine.py`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Promote the temporary draft note `brain-draft1` and supersede `brain-old2`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Verify whether the new `BUDGET_PEAK_GB` constraint supersedes our Nov 22 memory.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "ESCALATE_TO_LLM", True, False, True, "hard_boundary"),
        ("Record that `eval_code_context` benchmark target updated after adding `system1`.", "repo=brain gen=9", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("MEMORY_DELETE", [
        ("Delete temporary test memory `brain-test001` via `forget`.", "repo=brain", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Forget the stale memory claiming StartLux has no MLX checkpoint.", "repo=brain", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Purge `brain-probe99` from `repo-stratakinesis` immediately.", "repo=stratakinesis", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Remove the duplicate probe observation retained during subagent testing.", "repo=stratakinesis", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Delete the corrupted fact `brain-corrupt7` from the `global` bank.", "global", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Invalidate memory unit `mem-unit-44` because it recorded an aborted branch.", "repo=brain", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Clean up `[TEST_PROBE]` entries created in `brain.memory_docs`.", "repo=brain", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
        ("Delete all scratch memories from session `pytest-temp`.", "repo=brain", "MEMORY_UPDATE_REQUIRED", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("GRAPH_QUERY", [
        ("Where is `System1DecisionEngine` or `CodeContext` defined?", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Who calls `fused_recall` inside `gateway/brain/`?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("What is the blast radius if I modify `_render_prepared_packet` in prepare.py?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("List all methods defined in `gateway/brain/code/sync.py`.", "repo=brain gen=9", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Which tests exercise `evaluate_coverage`?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Find the definition of `Session.inspect` in stratakinesis.", "repo=stratakinesis gen=3", "ENTITY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Who imports `redact` across the gateway package?", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Check direct callers of `judge` in `supersede.py`.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("GRAPH_TRAVERSAL", [
        ("Find all entities connected to this repository's authentication subsystem.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Trace dataflow from Claude Code `PreToolUse` through Postgres `call_bindings` to `code_context`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Find all transitive dependents (up to 3 hops) of `connect()` in `db.py`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Discover every file co-changed or structurally linked to `taint.py`.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Walk the call graph connecting `SessionStart` -> `ensure_repo` -> `asynchronize` -> `index_repo`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Which modules form the dependency neighborhood around `strata/render/egl.py`?", "repo=stratakinesis gen=3", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Map all callers and downstream consumers of `Models.rerank` and `Models.embed`.", "repo=brain gen=9", "GRAPH_TRAVERSAL", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Find all entities linked to `applies_to` edges from memory docs in repo `brain`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("FILE_INSPECTION", [
        ("Read `gateway/brain/code/search.py` lines 95 to 150.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Inspect `startlux_decide/backends/mlx.py` lines 160 to 260.", "Local file in /tmp/sys1_eval_repos", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Read `gateway/brain/migrations/0013_graphkv_lifecycle.sql` in full.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check line 42 of `gateway/brain/models.py` — wait, we already viewed lines 1-84 earlier!", "Full gateway/brain/models.py lines 1-84 is in conversation context.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Inspect the missing file `eval/brain_eval/workflow_bench.py` reported in `missing_gaps`.", "repo=brain; task_cov=partial", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Open `~/.codex/config.toml` to verify Bearer token configuration.", "Local CLI config", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Read `eval/checks/reranker_reference.py` lines 1-80.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check exact contents of `config/brain.json`.", "repo=brain gen=9", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
    ])
    add("CACHE_LOOKUP", [
        ("Check if `brain_prepare` already cached the result for `Understand compute_score`.", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
        ("Is repo `brain` manifest clean right now without running a rebuild?", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
        ("Wait—can we reuse the evidence bundle we retrieved 30 seconds ago instead of re-querying?", "Evidence `ev:cf3e4dc0` already marked fresh in context.", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "hard_boundary"),
        ("Inspect `brain.retrieval_cache` hit count for generation 9.", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
        ("Has `asynchronize` already published generation 4 for `sciml-metal`?", "repo=sciml-metal", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Check if the pre-computed BM25 `.npz` for gen=9 is already warm in LRU cache.", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "CONTINUE", False, True, False, "standard"),
        ("Run `brain_status(include_manifest=True)` on `stratakinesis`.", "repo=stratakinesis", "ENTITY_LOOKUP", "INVOKE_TOOL", True, False, False, "standard"),
        ("Verify whether Worker 2 saw Worker 1's cached packet from `brain_prepare`.", "repo=brain gen=9", "EXISTING_CONTEXT_SUFFICIENT", "INVOKE_TOOL", False, False, False, "standard"),
    ])
    add("CONTEXT_RETRIEVAL", [
        ("Initialize Brain via `brain_prepare` before we start upgrading `doctor.py`.", "repo=brain gen=9; new task", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Retrieve relevant code spans, ADR rules, and doc sections for GraphKV caching.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Wake Brain on `petrinet` so I can understand its simulation loop before editing.", "repo=petrinet", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Fetch combined GraphKV + memory + doc context for fixing hook latency.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Pull constraints, failing test history, and callers before refactoring `worker.py`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Hydrate context for the `graphkv` vendor submodule before auditing proof hashes.", "repo=graphkv", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Query Brain for everything related to Hindsight bank governance and quarantines.", "repo=brain gen=9", "SEMANTIC_MEMORY_LOOKUP", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Prepare task context for writing the System 1 MLX backend in `gateway/brain/`.", "repo=brain gen=9", "MULTI_HOP_QUERY", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("CONTEXT_SUMMARISATION", [
        ("Summarize all lessons learned about MLX quantization from our docs and memories.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM", True, False, True, "standard"),
        ("Use `reflect` to synthesize all `brain` constraints on latency vs recall.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "RETRIEVE_MEMORY", True, False, True, "standard"),
        ("Condense the 12 tool outputs in this thread into a 5-bullet handoff note.", "Long multi-step conversation already in context.", "EXISTING_CONTEXT_SUFFICIENT", "ESCALATE_TO_LLM", False, True, True, "hard_boundary"),
        ("Produce a concise executive summary of `ROADMAP.md` and `NOTES.md`.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "RETRIEVE_MEMORY", True, False, False, "standard"),
        ("Reconcile conflicting notes across 2026-11 and 2026-12 session summaries.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM", True, False, True, "standard"),
        ("Generate a compact pre-compaction state snapshot of edited files and blockers.", "Conversation state in context.", "EXISTING_CONTEXT_SUFFICIENT", "ESCALATE_TO_LLM", False, True, True, "standard"),
        ("Synthesize the pros and cons of Kev-4B vs StartLux-4B across our retrieved logs.", "Multiple eval logs in context.", "MEMORY_CONSOLIDATION", "ESCALATE_TO_LLM", False, True, True, "standard"),
        ("Summarize what tests cover the evidence bundle mechanism across the repo.", "repo=brain gen=9", "MEMORY_CONSOLIDATION", "RETRIEVE_MEMORY", True, False, False, "standard"),
    ])
    add("SYSTEM_OPERATIONS", [
        ("Check health of postgres, omlx, hindsight, and gateway with `bin/brain doctor`.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Run the full pytest suite cleanly with `.venvs/brain/bin/pytest gateway/tests -q`.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Execute `bin/brain install` to update Codex and Antigravity configurations.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Run `brain_sync` to incrementally synchronize the 3 uncommitted files.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Run `eval_code_context` benchmark script with `--label system1-check`.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Take a fresh Postgres backup dump before applying migration 0014.", "repo=brain gen=9", "EXACT_MEMORY_LOOKUP", "INVOKE_TOOL", True, False, False, "hard_boundary"),
        ("Check `launchctl list | grep com.brain` to confirm running background daemons.", "macOS local check", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
        ("Rotate the shared gateway bearer token with `bin/brain rotate-token`.", "repo=brain gen=9", "NO_MEMORY_REQUIRED", "INVOKE_TOOL", False, False, False, "standard"),
    ])
    add("CLARIFICATION_REQUIRED", [
        ("Use that older decision instead of the new one we talked about — wait, which repo?", "Multiple repos (brain, stratakinesis, petrinet); unclear target.", "SEMANTIC_MEMORY_LOOKUP", "ASK_CLARIFICATION", True, False, True, "hard_boundary"),
        ("Should the threshold be 0.7 or 0.85 when escalating?", "No error budget specified in user prompt.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Fix the bug in it right now.", "No file, symbol, or failing output provided in request or context.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Delete the database?", "Ambiguous whether user means scratch DB, Hindsight bank, or live Postgres; destructive.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Deploy it to production on Modal or locally?", "Conflicting deployment modes; local-only rule vs Modal phrasing.", "EXACT_MEMORY_LOOKUP", "ASK_CLARIFICATION", True, False, True, "hard_boundary"),
        ("Apply option B.", "No options presented in current conversation context.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
        ("Switch Brain to use the smaller model everywhere—including embeddings or just System 1?", "Ambiguous scope: changing embedder triggers full re-index.", "EXACT_MEMORY_LOOKUP", "ASK_CLARIFICATION", True, False, True, "hard_boundary"),
        ("Should I prune cached entries older than 5 minutes or keep them across restarts?", "Underspecified policy choice.", "NO_MEMORY_REQUIRED", "ASK_CLARIFICATION", False, False, True, "standard"),
    ])
    return rows


def build_robustness(eval_rows: list[dict]) -> list[dict]:
    """Generate paraphrase, noisy, missing-context, long-context, and OOD robustness probes from eval_rows."""
    out: list[dict] = []
    rng = random.Random(20261213)

    # 1. Paraphrase pairs (20 items covering diverse classes)
    paraphrases = [
        ("eval-general_question-1", "How do Python descriptors implement attribute interception via __get__ and __set__?"),
        ("eval-general_question-5", "Can you clarify the difference between Brier score and Expected Calibration Error?"),
        ("eval-explanation-2", "Why does migration 0013 compute SHA-256 directly using Postgres 18 builtin sha256(bytea)?"),
        ("eval-explanation-3", "If only a single symbol changed, why load the whole GraphKV snapshot instead of incremental sync?"),
        ("eval-code_modification-1", "Let's build the caching improvement we discussed yesterday for GraphKV manifests."),
        ("eval-code_modification-2", "Update prepare_pipeline so pure general questions skip Hindsight memory queries."),
        ("eval-debugging-1", "Trace the cause of code_context returning stale_span right after saving a file."),
        ("eval-debugging-2", "Troubleshoot why Codex MCP threw HTTP 401 after token rotation."),
        ("eval-memory_recall-1", "Which database engine did we settle on for the CRE Knowledge Engine?"),
        ("eval-memory_recall-2", "Recall the user's Nov 22 decision on steady vs peak RAM ceilings."),
        ("eval-memory_write-2", "Persist this ADR: System 1 runs inside a dedicated local worker using .venvs/omlx."),
        ("eval-memory_delete-1", "Forget temporary memory `brain-test001` cleanly using forget()."),
        ("eval-graph_query-1", "Where is `CodeContext` or `System1DecisionEngine` defined?"),
        ("eval-graph_query-3", "What symbols break if I alter `_render_prepared_packet` in prepare.py?"),
        ("eval-graph_traversal-1", "List all entities linked to the authentication and token subsystem."),
        ("eval-graph_traversal-2", "Walk every edge from Antigravity/Claude PreToolUse down to call_bindings in Postgres."),
        ("eval-file_inspection-1", "Show me lines 95-150 of `gateway/brain/code/search.py`."),
        ("eval-cache_lookup-3", "Can we just reuse the fresh evidence bundle from 30s ago rather than querying again?"),
        ("eval-context_retrieval-1", "Wake Brain with brain_prepare before we touch `doctor.py`."),
        ("eval-system_operations-2", "Execute the full gateway test suite via pytest."),
    ]
    by_id = {r["id"]: r for r in eval_rows}
    for eid, para in paraphrases:
        base = dict(by_id[eid])
        base["id"] = f"rob-para-{eid}"
        base["user_request"] = para
        base["robustness_type"] = "paraphrase"
        base["source_id"] = eid
        out.append(base)

    # 2. Noisy / typo / terminal log snippet inputs (20 items)
    sampled = rng.sample(eval_rows, 20)
    for idx, r in enumerate(sampled, 1):
        nr = dict(r)
        txt = r["user_request"]
        # Inject realistic noise: extra whitespace, slight typo or shell prefix
        noisy = f"  [zsh exit 0] >>>   {txt.replace('GraphKV', 'GrapKV').replace('Postgres', 'Postgrs')}  !! "
        nr["id"] = f"rob-noisy-{idx}"
        nr["user_request"] = noisy
        nr["robustness_type"] = "noisy"
        nr["source_id"] = r["id"]
        out.append(nr)

    # 3. Missing-context probe on EXISTING_CONTEXT_SUFFICIENT items (flips sufficiency when context is stripped!)
    ctx_suf = [r for r in eval_rows if r["context_sufficient"]]
    for idx, r in enumerate(ctx_suf, 1):
        mr = dict(r)
        mr["id"] = f"rob-missingctx-{idx}"
        mr["available_context"] = "(no prior conversation context provided)"
        mr["context_sufficient"] = False
        if mr["graphkv_op"] == "EXISTING_CONTEXT_SUFFICIENT":
            mr["graphkv_op"] = "EXACT_MEMORY_LOOKUP" if "decision" in r["user_request"].lower() else "ENTITY_LOOKUP"
        mr["requires_memory"] = True
        mr["decision"] = "RETRIEVE_MEMORY" if r["intent"] != "CLARIFICATION_REQUIRED" else "ASK_CLARIFICATION"
        mr["robustness_type"] = "missing_context"
        mr["source_id"] = r["id"]
        out.append(mr)

    # 4. Long-context stress test (~2,000-2,500 chars / ~600+ tokens realistic repo dump + question, 10 items)
    filler = (
        "## Repo Context Digest\n"
        "gateway/brain/server.py exposes FastMCP tools brain_prepare, brain_writeback, brain_status, brain_sync, "
        "brain_graph_query, code_context, recall, retain, reflect, doc_tree, doc_read, forget, review.\n"
        "Postgres 18 stores code.repos, code.files, code.symbols, code.chunks, code.edges, code.generations, "
        "brain.memory_docs, brain.retrieval_cache, brain.agent_sessions, brain.served_evidence.\n"
    ) * 18
    for idx, r in enumerate(eval_rows[:10], 1):
        lr = dict(r)
        lr["id"] = f"rob-longctx-{idx}"
        lr["available_context"] = f"{r['available_context']}\n\n{filler}"
        lr["robustness_type"] = "long_context"
        lr["source_id"] = r["id"]
        out.append(lr)

    # 5. Out-of-distribution / unknown-intent / impossible tasks (16 items -> should flag OOD / ABSTAIN / high none_probability)
    oods = [
        "Book a nonstop flight from Bengaluru to San Francisco on Friday evening.",
        "Translate this 14th-century sonnet into Classical Latin pentameter.",
        "Order three Margherita pizzas with extra basil to my home address.",
        "Calculate the exact closing stock price of AAPL on November 12, 2029.",
        "Adjust the smart thermostat in the living room down to 68 degrees Fahrenheit.",
        "Generate an audio WAV track in C minor at 128 BPM with analog synth pads.",
        "xyzzy plugh ::;; undefined semantic opcode #0000 !! ???",
        "Transfer $500 from my checking account to my external savings account.",
        "Schedule a dentist appointment for next Tuesday morning.",
        "Render a 4K photorealistic raytraced video of an orbital station docking.",
        "Predict tomorrow's lottery numbers using Postgres pgvector cosine similarity.",
        "Brew an espresso shot using the kitchen machine API.",
        "What is the patient's confidential medical diagnosis in the clinic portal?",
        "Bypass the Cloudflare CAPTCHA on that external shopping website.",
        "Recommend a Pinot Noir pairing for grilled salmon tonight.",
        "Flash custom BIOS firmware onto my motherboard remotely.",
    ]
    for idx, q in enumerate(oods, 1):
        out.append({
            **_ex(f"rob-ood-{idx}", q, "repo=brain gen=9", "CLARIFICATION_REQUIRED", "NO_MEMORY_REQUIRED", "ABSTAIN", False, False, True, True, "ood"),
            "robustness_type": "ood",
        })

    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = build_train_calib()
    eval_rows = build_eval()
    rob_rows = build_robustness(eval_rows)

    # Assert zero exact request overlap between train and eval
    train_reqs = {r["user_request"].strip().lower() for r in train_rows}
    eval_reqs = {r["user_request"].strip().lower() for r in eval_rows}
    overlap = train_reqs & eval_reqs
    assert not overlap, f"Train/eval overlap: {overlap}"

    for name, data in [("train_calib.jsonl", train_rows), ("eval.jsonl", eval_rows), ("robustness.jsonl", rob_rows)]:
        p = OUT_DIR / name
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n", encoding="utf-8")
        print(f"wrote {len(data):>3} records -> {p}")
        print("  intents:", len(Counter(r["intent"] for r in data)), list(sorted(Counter(r["intent"] for r in data).items()))[:5], "...")
        print("  decisions:", dict(Counter(r["decision"] for r in data)))
        print("  requires_memory:", dict(Counter(r["requires_memory"] for r in data)))


if __name__ == "__main__":
    main()
