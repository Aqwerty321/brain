# brain: Claude's local memory and code navigator

A fully local retrieval and memory system that Claude Code uses while it works: long-term memory, precise code navigation, document trees, continuity across compaction, and deployment-safety context. Everything runs on this Mac and binds to 127.0.0.1. After setup, only Claude Code itself talks to the internet.

```
Claude Code ──MCP http://127.0.0.1:7777/mcp──► brain-gateway (8 tools + hook endpoints + event worker)
     │  hooks (curl, fail-open)                    │
     └──────────────► /hooks/<event> ──────────────┤
                       ┌───────────────────────────┼─────────────────────────────┐
                 MEMORY (Hindsight :8888)     CODE (Postgres `code`)        DOCS (Postgres `docs`)
                 banks global + repo-<slug>   SCIP graph, chunks, BM25,     markdown section trees,
                 facts/decisions/prefs        vectors, Hebbian links        node search; Claude walks
                       └──────────── Postgres 18 + pgvector (:5432, SCRAM, per-service roles) ──┘
                                    oMLX (:8000): embedder + reranker (pinned), extraction LLM (on demand)
                                    mirror/ (git, Markdown) + backups/ (pg_dump ×14) = source of truth
```

## Models (locked 2026-11-22; see EVAL.md)

| Role | Model | Resident |
|---|---|---|
| Embedder | Qwen3-Embedding-4B 8-bit, Matryoshka 1024 dims (code chunks, memories, queries) | pinned, 4.2 GB |
| Reranker | Qwen3-Reranker-0.6B bf16 (converted from the official checkpoint; recipe verified against transformers) | pinned, 1.3 GB |
| Extraction LLM | bake-off on Hindsight's real retain pipeline in progress (Qwen3.5-9B / Gemma-4-12B / Qwen3-14B) | on demand, 5 min idle unload |

Measured: `code_context` p50 147 ms / p95 535 ms (adaptive rerank), nDCG@10 0.852 on 153 code questions; `recall` p50 240 ms / p95 267 ms. RAM: about 6.9 GB steady with Hindsight down, budget 12 GB steady / 18 GB peak.

## Tools (MCP `brain`)

| Tool | Use |
|---|---|
| `code_context(query_or_symbol)` | Exact navigation. Takes a symbol (`Class.method`), "what calls X", "what breaks if I change X" / "tests for X", "outline of <file>", "subclasses of X", a stack trace or `file:line`, or a plain question. Returns verified spans (`ev:` evidence id; `fresh`/`stale`/`moved` checked against disk). |
| `recall(query, scope, token_budget)` | Memory + code + docs in parallel, RRF-fused, reranked **once** by the cross-encoder. Provisional memories rank slightly lower; repo items slightly higher. |
| `retain(content, kind, scope)` | Store a fact / decision / preference / observation / constraint. Secrets are redacted or refused; stored as *provisional*. |
| `reflect(question, scope)` | Synthesised answer over memories (local LLM). |
| `doc_tree(doc)` / `doc_read('<doc>:<node>')` | Walk a document's section tree, read a section. |
| `forget(id)` / `review()` | Governance: delete your own retain; list proposals and provisional items. |

Scope: inside a repo registered with `brain add-repo`, a local-scope MCP entry sends `X-Brain-Repo`, so the tools default to `global + repo-<slug>`. Elsewhere, the user-scope entry means `global` only.

## Hooks (installed with `brain hooks-install`)

| Hook | What it does |
|---|---|
| SessionStart | Injects the last working-state snapshot for this repo (after compaction/resume: the exact snapshot), the index status, standing decisions/constraints, and open proposals. |
| PreCompact | Saves a deterministic working-state snapshot from the transcript (requests, plan + statuses, files edited/read, failing commands). Returns compaction instructions that preserve them. |
| PreToolUse | **Edits:** warns with recorded constraints/decisions that mention the file. **Bash:** destructive or outward-facing commands (force-push, publish, deploy, migrations, `rm -rf`, …) get deploy-safety context, runbook memories and recent failures. Warn-only. |
| PostToolUse | Records which spans were read/edited (feeds Hebbian learning) and failing test runs (failure memory). |
| SessionEnd | Snapshot plus a queued, redacted conversation condensate, retained as a provisional observation (decisions get extracted by Hindsight). |

## Operate

```
brain doctor          services, 127.0.0.1-only binds, physical-footprint RAM vs budget, external-connection check
brain status          + repos, vectors, memory governance counts
brain add-repo PATH   index code (SCIP) + docs (+ vectors once models are locked), create the bank, register MCP (local scope)
brain reindex SLUG    incremental (unchanged files untouched; history kept via valid_to)
brain review          list provisional memories; --approve ID… / --reject ID… (reject = delete)
brain eval            code eval on the real pipeline (EVAL.md has the history)
brain backup          Markdown mirror commit + pg_dump (14 dailies)
brain nightly         reindex, prune decayed Hebbian links, auto-promote provisional > 7 days, mirror, backup (LaunchAgent 03:30)
```

Services are LaunchAgents (`launchd/*.plist`, installed by `scripts/install-launchd.sh`). Logs go to `~/Library/Logs/brain/`. Postgres runs via `brew services` (postgresql@18).

## Where things are

`NOTES.md` (reality vs the master prompt) · `PATCHES.md` (every vendored-source change) · `EVAL.md` (every measured decision) · `ROADMAP.md` (improvement queue) · `docs/` (design: code-layer, gateway events, agent capabilities) · `gateway/` (the `brain` package) · `eval/` (harness + datasets) · `vendor/` (pinned forks; GraphKV on `brain/code-layer`).
