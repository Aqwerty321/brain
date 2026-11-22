# MASTER PROMPT — Build my local "brain": a fully local retrieval and memory system for Claude Code

You are Claude Code, running on my MacBook Pro (Apple M6, **24 GB unified memory**, macOS). Build, wire up and tune a local memory and retrieval system. You (Claude Code) will read from it and write to it over MCP.

Work autonomously and in phases. Verify everything against current docs and source, not against this prompt. Ask me only where this prompt says to.

---

## 0. Hard constraints (non-negotiable)

1. **Claude Code is the only cloud component.** Every model, database, index and service runs on this Mac. There are no cloud APIs, hosted vector DBs or hosted rerankers, and no telemetry.
2. **Network use is allowed only during setup.** That means brew, pip, npm, git clone and Hugging Face model downloads. After setup:
   - Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and the equivalent for every service.
   - Find and disable any telemetry or analytics flag in every project you install.
   - Prove it: with Wi-Fi off, run the full test suite and a live Claude Code session. Then inspect outbound connections (`lsof -i -nP`, `nettop`) and confirm only Claude Code talks to the internet.
3. **Every service binds to `127.0.0.1` only.**
4. **Always on.** Every service is a launchd LaunchAgent (`RunAtLoad`, `KeepAlive`). Logs go to `~/Library/Logs/brain/`. The whole stack must come back by itself after a reboot and login.
5. **Memory budget.** Steady state (pinned models + DBs + services) stays **≤ 10 GB RSS total**. Peak, while the extraction LLM is loaded, stays **≤ 16 GB**, leaving at least 8 GB for macOS, my editor and normal dev work. Measure this; don't estimate it.
6. **Nothing destructive without asking me.** Never delete data and never force-push. Never touch `main` or `master` in my existing repos; use branches.

---

## 1. What we're building (architecture)

```
Claude Code ──MCP (HTTP, 127.0.0.1)──► brain-gateway  (one MCP server, small tool surface)
                                          │
        ┌─────────────────────────────────┼──────────────────────────────────┐
        ▼                                 ▼                                  ▼
  MEMORY layer                      CODE layer                         DOCS layer
  Hindsight                         GraphKV-Engine + MDEMG             PageIndex-style trees
  banks: global + repo-<slug>       (merged; my own code)              (papers, specs, notes)
  facts, decisions, preferences,    symbols/files/call graph,          TOC tree with node summaries;
  temporal (bi-temporal facts),     Hebbian + semantic edges,          Claude itself walks the tree
  retain / recall / reflect         PPR over graph, turbovec index
        │                                 │                                  │
        └──────────────► Postgres 17 + pgvector (shared DB, separate schemas) ◄┘
                                          │
                     oMLX model server (MLX): embedder + reranker (pinned)
                                          + extraction LLM (on demand, TTL unload)
                                          │
                     Markdown mirror in git + nightly pg_dump  (source of truth / rebuild)
```

The layers and what each one stores:
- **Memory (Hindsight):** episodic and semantic memory. One `global` bank, plus one bank per repo (`repo-<slug>`).
- **Code (GraphKV-Engine + MDEMG, merged):** structural and associative retrieval over codebases.
- **Docs (PageIndex-style):** long structured documents. Retrieval is reasoning over a tree, and **you (Claude Code) do the reasoning**. The local LLM only writes node summaries at index time.
- **Markdown/git mirror:** everything is exportable to plain files, and every index can be rebuilt from them.

---

## 2. Components to install and verify (as of Nov 2026; re-check everything)

Treat every name, flag, env var and endpoint below as a hint. Read the current README, docs and source before relying on it. If something has changed, follow reality and note the difference in `~/brain/NOTES.md`.

| Component | Source | Notes to verify |
|---|---|---|
| **oMLX** | github.com/jundot/omlx | MLX server for LLMs, embeddings and rerankers. `/v1/embeddings` (OpenAI) and `/v1/rerank` (Cohere/Jina-compatible). Supports model pinning and TTL/LRU eviction; requires macOS 15+. **Check that it actually loads the Qwen3-Reranker checkpoint you pick and scores it correctly.** |
| **Hindsight** | github.com/vectorize-io/hindsight, `pip install hindsight-api` | Run with `hindsight-api --host 127.0.0.1` (default port 8888). Built-in MCP at `/mcp/{bank_id}/`. Settings: `HINDSIGHT_API_DATABASE_URL` (use external Postgres, not embedded pg0); `HINDSIGHT_API_LLM_PROVIDER` / `_BASE_URL` / `_MODEL`; `HINDSIGHT_API_EMBEDDINGS_PROVIDER=openai` + `HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL` / `_MODEL` / `_API_KEY`; `HINDSIGHT_API_RERANKER_PROVIDER=cohere` + `HINDSIGHT_API_RERANKER_COHERE_BASE_URL` / `_MODEL` / `_API_KEY`; `HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS` (must stay above `HINDSIGHT_API_RETAIN_CHUNK_SIZE`, default 3000). Embedding dimensions are fixed once data exists; switching needs `hindsight-admin reembed`. Also evaluate `npx @vectorize-io/hindsight-coding-agents install claude-code`, and adopt it only if it stays 100% local. |
| **Postgres 17 + pgvector** | Homebrew | `brew services` provides launchd. Use `halfvec` where it doesn't hurt recall. |
| **MDEMG** | github.com/reh3376/mdemg (Go + Neo4j) | Hybrid vector + graph retrieval with RRF, BM25, Hebbian edges, L0→L1→L2 consolidation. Its only reranking is optional LLM re-ranking; there's no cross-encoder. |
| **GraphKV-Engine** | My repo. **Ask me for its path.** | Gives coding agents compact, verifiable codebase context. |
| **PageIndex** | github.com/VectifyAI/PageIndex | Tree generation + tree search. We only want the tree-building idea and code, pointed at the local LLM. |
| **turbovec** | github.com/RyanCodrai/turbovec (MIT; Rust + Python) | TurboQuant 2–4 bit in-process vector index. `pg_turbovec` also exists. Use it where vector count makes memory matter (code chunks across many repos). |

---

## 3. Model selection: the best embedder and reranker this Mac can actually run

Don't guess. **Benchmark the candidates on my own data** and pick the best quality within the memory budget in §0.5.

**Embedder candidates (MLX):**
- `Qwen/Qwen3-Embedding-4B`, MLX 8-bit (~4 GB; e.g. `majentik/Qwen3-Embedding-4B-MLX-8bit`). Expected default.
- `Qwen/Qwen3-Embedding-8B`, MLX 4-bit DWQ (`mlx-community/Qwen3-Embedding-8B-4bit-DWQ`). Pick it only if it beats 4B-8bit clearly and fits the budget.
- `jinaai/jina-code-embeddings-1.5b`. A candidate **only for the code layer**. Pin a second embedder only if the eval shows a clear gain on code retrieval and RAM allows.
- Also test Matryoshka truncation (e.g. 1024 vs full dims) for storage and speed vs recall.
- Avoid plain 4-bit quants for embedders unless they're DWQ or similar; measure the quality loss.

**Reranker candidates (MLX):**
- `Qwen3-Reranker-4B`, 8-bit (e.g. `sgrankin/Qwen3-Reranker-4B-oQ8-fp16`). Expected default if p95 latency is OK.
- `mlx-community/Qwen3-Reranker-0.6B-4bit`. Fast fallback.
- `zerank-2` MLX 8-bit (`fcmeyer/zerank-2-reranker-MLX-8bit`). Benchmark it, but **check its license** and tell me before adopting it.
- Qwen3-Reranker is a causal LM. Its score is `softmax([logit("no"), logit("yes")])[1]` at the last position of its specific prompt template. Make sure whatever serves it uses exactly that recipe, and use the instruction line to steer relevance (e.g. "prioritize architectural decisions and constraints over implementation details").

**Extraction / consolidation LLM (for Hindsight retain/reflect, MDEMG consolidation, doc-tree summaries):**
- It must follow JSON schemas reliably. Target ~12B-class at 4-bit, loaded on demand with TTL unload. Benchmark 2–3 candidates on schema-validity rate and extraction quality using my real data.

**Latency targets** (end-to-end `recall` through the gateway, warm): p50 ≤ 300 ms and p95 ≤ 800 ms with reranking of the top 50. If you can't hit them, show me the trade-off table and let me choose.

**Lock the embedder before ingesting real data.**

---

## 4. Source modifications: build the fastest, best custom solution

You may fork and edit the source of all of these projects to get the best retrieval under these constraints.

**Rules for patching:**
- Put forks in `~/brain/vendor/<project>`, each on a `brain/<feature>` branch on top of a pinned upstream commit. Use small, focused commits.
- Record every patch in `~/brain/PATCHES.md`: what changed, why, the eval delta, and how to rebase on upstream.
- Prefer config over patches, and patches over rewrites. Every patch must show a measured gain (quality, latency or RAM) in the eval harness. Revert anything that doesn't.

**Patches I expect you to consider (justify each with numbers):**
1. **MDEMG without Neo4j.** Neo4j (JVM plus a Docker VM on macOS) is expensive in RAM for this budget. Evaluate porting MDEMG's storage to the shared Postgres: plain tables + recursive CTEs, or Apache AGE if it's worth it. Keep the Hebbian edges, semantic edges, the consolidation layers and the RRF fusion.
2. **Merge GraphKV-Engine and MDEMG into one code layer.** GraphKV supplies compact, verifiable structural context (symbols, files, call graph). MDEMG supplies associative and temporal memory over that structure. Design the merged data model and write a short design doc first (`~/brain/docs/code-layer.md`). **Show me the design before you build it.**
3. **Add a cross-encoder rerank stage** after RRF fusion in the code layer, which currently has only an LLM rerank. Rerank the top ~50 down to 10, and keep the LLM rerank only if the eval says it adds anything.
4. **Personalized PageRank (HippoRAG-2-style)** over the code graph's Hebbian/semantic edges, seeded from the vector and BM25 hits, as another fused signal. It's cheap, deterministic and needs no LLM at query time.
5. **turbovec** for the code-chunk vector index if total vectors × dims makes pgvector's RAM or latency a problem. Use the in-process index in the code layer, or `pg_turbovec`; benchmark both against `halfvec`.
6. **Batching and caching:** batch embedding calls, cache query embeddings, and keep the rerank candidate set and prompt lengths tight. Measure the gains.
7. **Bi-temporal facts:** make sure superseded decisions are marked invalid, not just duplicated. Use Hindsight's temporal model if it's sufficient; patch only if the eval shows stale facts outranking current ones.

---

## 5. The gateway: one MCP server, small tool surface

Build `brain-gateway` (language is your choice; Python or Go). It runs as a LaunchAgent, serving MCP over HTTP at `http://127.0.0.1:7777/mcp`.

**Tools (keep the surface small; no "dump everything" tools):**
- `recall(query, scope?, token_budget?)`
  - Fans out to the memory, code and docs layers in parallel.
  - Fuses the results with RRF, reranks once with the cross-encoder, and returns a token-budgeted context.
  - Every item carries a provenance ID (layer, bank/repo, source, timestamp).
- `retain(content, scope, kind, source)`: kind = fact / decision / preference / observation.
- `reflect(question, scope)`: Hindsight reflect over the scoped banks.
- `doc_tree(doc_id)` and `doc_read(node_id)`: PageIndex-style navigation. I (Claude) do the reasoning over the tree.
- `code_context(query_or_symbol, repo)`: the merged GraphKV+MDEMG layer.
- `forget(memory_id)` and `review()`: see the write governance below.

**Scoping:**
- Without a repo context, the scope is the `global` bank.
- With a repo context, it's `global` + `repo-<slug>`, with repo results boosted.
- Register a **user-scope** MCP entry named `brain` (global only).
- `brain add-repo` writes a **project-scope** entry in the repo's `.mcp.json`, also named `brain`, with a header like `X-Brain-Repo: <slug>`.
- Verify Claude Code's current scope precedence so that the project entry overrides the user one inside repos. If that's not how it works, design an alternative and tell me.

**Write governance:**
- Writes from Claude Code are stored with `source=claude-code` and `status=provisional`.
- Provisional items are retrievable but ranked slightly lower.
- `brain review` (CLI) lets me approve, edit or reject them. Rejected items are deleted.
- A nightly job may auto-promote items older than 7 days that were never rejected. Make that configurable.

---

## 6. Claude Code integration

- **`~/.claude/CLAUDE.md` (global):** short instructions on when to call `recall`, which is before non-trivial work in a repo and when I reference past decisions. Also when to `retain`: decisions, constraints, preferences and gotchas, never secrets.
- **Hooks:** use Claude Code hooks; check the current hook events and config format.
  - On session start in a repo: run a small `recall` for that repo and inject a brief summary of decisions and constraints.
  - On session end: summarize the session's decisions and `retain` them as provisional.
  - Keep hook latency low and make them fail open.
- **Secrets:** never retain anything matching common secret patterns (API keys, tokens, `.env` contents). Add a redaction filter in the gateway's `retain` path.

---

## 7. Source of truth, backup and rebuild

- **Nightly LaunchAgent:**
  - Export all memories, doc trees and code-layer metadata to Markdown in `~/brain/mirror/` and commit it to a local git repo.
  - Run `pg_dump` to `~/brain/backups/`, keeping 14 dailies.
- **`brain rebuild`:** recreates every index from the mirror and the source repos. Test it on a scratch database.

---

## 8. Evaluation harness (this decides everything)

Build `~/brain/eval/` before tuning anything.

- **Datasets:**
  - **Code:** auto-generate ~150 query→ground-truth pairs from my repos (symbol definitions, "where is X handled", cross-file questions). Hand-check a sample with me.
  - **Memory:** a synthetic multi-session set with knowledge updates and superseded decisions, plus a downloaded LongMemEval subset run locally.
  - **Docs:** ~50 questions over 3–5 long docs I'll point you to.
- **Metrics:** recall@10, nDCG@10, MRR, p50/p95 latency, peak RSS. For memory, also accuracy on updated or superseded facts.
- **Ablations:**
  - dense only
  - BM25 + dense
  - + graph/PPR
  - + cross-encoder rerank
  - + LLM rerank
  - each embedder/reranker candidate
- Keep a running results table in `~/brain/EVAL.md`. Every change to models, patches or fusion weights needs a row.

---

## 9. Deliverables and layout

```
~/brain/
  README.md          how it works, how to operate it
  NOTES.md           where reality differed from this prompt
  PATCHES.md         every source patch with eval deltas
  EVAL.md            results tables
  docs/              design docs (code-layer.md, gateway.md)
  gateway/           brain-gateway source
  vendor/            forks: hindsight, mdemg, pageindex, graphkv (or link), turbovec if patched
  launchd/           all plists (installed into ~/Library/LaunchAgents)
  scripts/           install.sh, uninstall.sh
  eval/
  mirror/            Markdown mirror (own git repo)
  backups/
```

**`brain` CLI:**
- `doctor`: health of every service, ports, RAM, offline check
- `status`
- `add-repo <path>`: creates the bank, builds the code index, writes `.mcp.json`
- `remove-repo`
- `index-doc <path>`
- `review`
- `eval`
- `backup`
- `rebuild`

---

## 10. How to proceed

1. **Phase 0: Recon.** Check macOS version, free disk, Homebrew and Python versions. Read the current docs and source of every component in §2. Write `NOTES.md`. Then ask me:
   - the GraphKV-Engine path
   - which repos to add first
   - which 3–5 long documents to use for the docs eval
2. **Phase 1: Foundation.** Postgres + pgvector, oMLX, launchd plists, and `brain doctor`.
3. **Phase 2: Eval harness + model bake-off** (§3, §8). Show me the table and your pick, then lock the embedder.
4. **Phase 3: Memory layer.** Hindsight on Postgres + oMLX, the global and repo banks, retain/recall/reflect working.
5. **Phase 4: Code layer.** Show me the design doc (`code-layer.md`) first, then build the merged GraphKV+MDEMG layer, then apply the patches from §4 one at a time with eval deltas.
6. **Phase 5: Docs layer.** PageIndex-style trees with local summaries; `doc_tree` / `doc_read`.
7. **Phase 6: Gateway, Claude Code integration, write governance, hooks.**
8. **Phase 7: Mirror, backups, rebuild.** Run the offline proof (Wi-Fi off), reboot test, and RAM budget test.
9. **Final report:** a short summary covering what was built, the final model choices and numbers, the RAM profile, the open issues, and how to operate it.

Keep a task list. Commit after each phase. If two options are close, pick the one that's simpler to operate and say so. If something in this prompt is wrong or out of date, tell me and do the right thing instead.
