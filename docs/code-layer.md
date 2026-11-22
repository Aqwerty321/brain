# Code layer design: GraphKV-Engine + MDEMG, merged on Postgres

Status: **direction approved 2026-11-22** ("port all the things that help… no redundant/useless functionality"). Details below are the build plan.

## 1. What each side brings, and what we keep

### GraphKV-Engine (`vendor/graphkv`, your repo, pinned `8bd7b2c`)

| Piece | Where | Verdict | Why |
|---|---|---|---|
| Verifiable coordinates: `evidence_id` + `range_sha256` per candidate span | `mcp-server/server.py:738-766` | **Keep, core** | Gives Claude spans it can trust, and it can tell when one went stale. |
| Symbol-range detection around a line | `server.py:937` `symbol_range_near_line` | **Keep** as fallback for non-SCIP languages | |
| Stack-trace / `file:line` fast path | `server.py:1016` | **Keep** | Cheap, precise, a great first arm for error-driven queries. |
| Git heat (recency + touch count) | `server.py:985` | **Keep** as a prior arm | |
| Failure memory (failures → files/symbols/signature) | `server.py:1307-1430`, `.graphkv/failure_memory.jsonl` | **Keep**, move to Postgres | Becomes a temporal signal like MDEMG's, keyed to graph nodes. |
| Likely tests / config deps for a path | `server.py:1429-1490` | **Keep** | Goes into the packet as "validate with". |
| `rank_intent_targets` scoring (tf-idf + path + entropy + heat + failure) | `server.py:1736-1906` | **Replace the engine, keep the signals** | It **re-reads every file in the repo on every query** (O(repo) I/O), which is fine for one repo and too slow for "many repos at p95 ≤ 800 ms". Its signals become indexed arms. |
| Compact, budgeted packet output | throughout | **Keep the shape** | Drop the OpenCode envelope, keep the content. |
| Regex symbol extraction + substring "references" edges (capped 64/file) | `tools/build_graphkv_artifacts.py:300-450` | **Replace with SCIP** (tree-sitter fallback) | Substring matching makes noisy edges; there is no real call graph. |
| C++26 engine (Drogon WS, CSR arena, USearch, Folly) | `src/`, `include/` | **Not deployed** (code untouched) | It's in-memory, NVIDIA/Docker-targeted and an extra always-on service, and its dense vectors are lexical projections. Postgres + real embeddings replace it within our RAM budget. |
| Docker `execute_sandbox`, NATS + Rust Warden, OpenCode profile, `ingest_web_documentation`, `edit_source_code` | | **Not used here** | Claude Code has its own Bash/Edit. The docs layer handles docs. Docker isn't installed. |

### MDEMG (`vendor/mdemg`, pinned `6aec4736`): faithful port of the useful subset, nothing redundant

**Decision (2026-11-22, you):** port everything that helps alongside the other layers, with time not a constraint and no redundant functionality.

**Method:**
- Translate the selected Go files to Python **with their tuned constants**, file:line cited in each module docstring.
- Port the **pure Go unit tests alongside as golden tests**, so behaviour matches MDEMG.
- Neo4j queries become SQL on the `code` schema.
- Two upstream bugs get fixed instead of copied, both verified in source:
  1. `scoring.go:207-221,276-285`: regex-like keywords (`"where is .* defined"`) are matched with `strings.Contains` and never fire.
  2. `rerank.go:260`: the blend adds a ~0.01 RRF score to a 0–1 rerank score, so the original ranking barely counts. Normalize both first.

**PORT (core, ~4.4k Go LOC):**

| Go source | What it gives us | Key tuned values kept |
|---|---|---|
| `retrieval/consensus.go`, `scoring_rrf.go`, `column*.go` | Column-voting RRF fuser plus consensus score; columns become pgvector / tsvector / graph (PPR) / structural | k=60; weights embedding .50, bm25 .20, graph .15, structural .15; TopN = 4·topK; per-column timeout 0.8 of the remaining deadline |
| `retrieval/hybrid.go:217` | Pre-fusion vector+BM25 RRF | 0.7 / 0.3 |
| `retrieval/column_structural.go` | Containment walk (score 1, .5, .25 per hop), as a recursive CTE over SCIP `contains`/`defines` | hops 2 |
| `retrieval/scoring.go` (detectors, hints, decay, confidence) | Regex query types (symbol_lookup / code / relationship / data_flow / architecture), each with its own seedN, hops, vec/bm25 split and edge strategy; recency decay by source; percentile confidence | the per-type table (e.g. symbol_lookup 30 seeds, 1 hop, .85/.15); confidence HIGH ≥90, MEDIUM ≥40 |
| `retrieval/gate.go` | Sparse percentile gate before the cross-encoder, which **directly cuts rerank latency** | p95, MIN 15, MAX 20 (data_flow MIN 20) |
| `retrieval/rerank.go` (blend/budget only) | Blend the Qwen3-Reranker score with the fused score; tail damping | weight .4, top-N 30, tail ×.95, *normalized* |
| `retrieval/reverse_ref.go`, `reverse_ref_quota.go` | "What uses / calls X?" detection guarantees reverse-reference slots. Fed by **SCIP references** instead of grep | min symbol length 5, topK 15, MinSlots 1, verb list |
| `retrieval/diversity.go`, `suppress.go` | At most N per symbol name after rerank; down-weight noise paths (CHANGELOG, generated) | MaxPerName 1; suppress ×0.3 |
| `retrieval/temporal.go`, `temporal_extract.go` | Temporal intent ("since last week", "latest"): hard filter or soft recency boost; canonical dates at index time | soft γ×3; stale penalty ≤ .15 |
| `retrieval/cache.go` | TTL-LRU result cache keyed by request **plus scorer-version hash** | |
| `filewatcher/watcher.go` | Recursive watcher with ext/exclude filters, driving `code.file_changed` events (see gateway.md) | 500 ms debounce (2 s for us) |

**PORT (constraints and guardrail, ~1.1k LOC). This is where the code layer meets the memory layer:**

| Go source | What it gives us |
|---|---|
| `hidden/constraint_nodes.go`, `constraint_gate.go` | A **constraint model** (must / must_not / should / should_not / deadline; scope by path regex; authority org_policy > team_standard; confidence; decay when not surfaced). Rows are derived from Hindsight memories of `kind=decision\|constraint` and linked to code nodes with `applies_to` edges. The promotion gate drops junk (progress, task, error notes) |
| `guardrail/diff_parser.go`, `constraint_retrieval.go`, `response_builder.go` | PreToolUse guardrail: parse the pending edit, then retrieve constraints by semantic + keyword + scope + authority, then return Pass/Warn tiers as `additionalContext`. **The LLM judge is dropped; Claude judges.** Fails open |

**PORT-IF-EVAL (~4.5k LOC): ported behind flags, kept only if the eval shows a gain:**
- **Hebbian co-activation** (`learning/service.go`). `w' = wmax·tanh(((1-μ)w + η·m·aᵢaⱼ)/wmax)`; η .02, μ .01; maturity schedule ×2/×1/×.5/×.25; decay `(1−.05/√(ev·surprise))^days`, prune < .05, ≤50 edges/node.
  - **Change:** it's fed by spans Claude actually opened or edited (`evidence.used`), not just co-retrieval, so it doesn't reinforce its own mistakes.
- **Spreading activation + query-aware attention** (`activation.go`, `query_attention.go`), tested against PPR. Attention may become PPR's query-biased teleport.
- **Constraint conflicts** (`hidden/constraint_conflicts.go`): opposite-polarity pairs at cos ≥ .6, one SQL self-join.
- **Constraint feedback** (`jiminy/confidence_updater.go` +.02 followed / −.03 ignored; `surface_cooldown.go` hides after 3 ignores; `effectiveness.go` maps retrieval_id to results for implicit feedback). Anti-nagging for the guardrail.
- **Regex constraint detector** (`conversation/constraint_detector.go`), behind the promotion gate.
- **Concrete quota** (`concrete_quota.go`): only if cluster/summary nodes crowd out code chunks.
- **Context-fingerprint column** (`column_context.go` + catalog).
- **Offline code summaries** (`summarize/service.go` prompt, batched on the local LLM at index time) as extra BM25/embedding text. **DBSCAN/k-means clusters** (`hidden/clustering.go`) as L1 module nodes.

**SKIP (redundant or harmful here):**
- **Every per-query LLM call:** `query_classifier`, `intent_translator`, LLM rerank, guardrail LLM evaluator, outcome classifier. They break p95, and Claude already writes good queries.
- **The L1–L5 hidden hierarchy and message passing:** SCIP + PPR + optional clusters cover the structure.
- **`metalearn`:** the *idea* (promote repo knowledge to global) is kept, but done by **Claude in-session** via promotion proposals (`docs/gateway.md`), not by an offline LLM over L4/L5 nodes.
- **Conversation lifecycle** (dedup, contradiction, NLI): Hindsight.
- **Self-improvement** (ape, ftloop, grader, gaps, unts): no fine-tuning.
- **Infra:** tsdb/eventgraph (plain SQL joins over `activations`), transfer, scraper, plugins, devspace, the 172-route API and the CLI.

**Golden tests ported with the code** (all pure Go, no Neo4j):
- `consensus_test`, `column_test`, `gate_test`, `diversity_test`, `suppress_test`
- `temporal_test`, `temporal_extract_test`, `reverse_ref_test`, `scoring_test`, `cache_*_test`, `rerank_budget_test`
- `constraint_gate_test`, `diff_parser_test`, `guardrail_test` (minus the LLM mocks), `constraint_detector_test`
- the pure cases in `learning/service_test`, `watcher_test`

**Ablation order** (each one a row in EVAL.md):
1. RRF column weights
2. gate MIN
3. reverse-ref on SCIP
4. PPR vs spreading activation
5. Hebbian (evidence-fed)
6. context column
7. summaries

## 2. Data model (Postgres schema `code`, shared `brain` DB)

```
repos     (slug PK, root, head_commit, indexed_at, scip_tools jsonb)
files     (id, repo, path, lang, content_sha256, bytes, git_last_ts, git_touches,
           valid_from, valid_to)                      -- valid_to set when file disappears (never hard-deleted on reindex)
symbols   (id, repo, file_id, stable_key,             -- SCIP symbol string, or "<path>#<name>@<kind>" for tree-sitter
           name, kind, start_line, end_line, signature, doc,
           range_sha256, valid_from, valid_to)
chunks    (id, repo, file_id, symbol_id NULL, start_line, end_line, text,
           content_sha256, tsv tsvector,              -- identifier-aware: camelCase/snake_case split + raw ident
           emb halfvec(D))                             -- D fixed by bake-off (Matryoshka 1024 likely); turbovec alt §4.5
edges     (src, dst, type, repo, weight, evidence, last_activated, valid_from, valid_to)
           type ∈ defines | calls | references | imports | implements | contains | tests     -- structural (SCIP), fixed weight
                | coactivated                                                              -- Hebbian (MDEMG)
                | semantic                                                                 -- kNN (MDEMG)
                | cochanged                                                                -- files changed in same commits (git log)
                | failed_with                                                              -- failure memory (GraphKV)
                | applies_to                                                               -- memory/constraint → file/symbol (guardrail)
clusters  (id, repo, layer 1|2, centroid halfvec, label, summary, member_count)
cluster_members (cluster_id, symbol_id)
constraints (id, memory_id, bank, type, text, scope_regex, authority, confidence, polarity, last_surfaced, valid_from, valid_to)
            -- derived from Hindsight decision/constraint memories; linked to code via edges(type='applies_to')
failures  (id, repo, signature, command, files[], symbols[], excerpt, seen_count, first_seen, last_seen)
activations (query_id, ts, repo, node_ids[], scores[])   -- input for Hebbian updates + eval replays
```

- Node identity is the **SCIP symbol string**, which is stable across reindexes. That lets Hebbian weights and failure links survive code edits; a renamed symbol starts fresh.
- Reindex is incremental by `content_sha256`. Vanished rows get `valid_to`, which gives "what changed since …" for free (bi-temporal in the code layer too).

## 3. Indexing (`brain add-repo <path>` / nightly `brain reindex`)

1. Detect languages, then run the matching SCIP indexer. All are local and installed once at setup:
   - `scip-python` (npm) and `scip-typescript` (npm, which also covers JS)
   - `scip-go`, `scip-clang` and `rust-analyzer scip`, via release binary / brew
2. Parse SCIP in Python (the `scip.proto` bindings, which replace GraphKV's C++ wire scanner here). From it:
   - definitions become `symbols` + `defines` edges;
   - occurrences inside another definition's range become `calls`/`references`;
   - relationships become `implements`.
3. Use the tree-sitter fallback (`tree-sitter-language-pack`) for languages with no indexer or when the indexer fails. It produces definitions plus name-matched references, flagged `precision='heuristic'`.
4. Chunk at symbol granularity: function/class bodies, splitting above ~400 tokens with a header carry-over, plus one header chunk per file. Each chunk carries GraphKV's `range_sha256`.
5. Embed in batches through oMLX (batch 32, Matryoshka dims from the bake-off), skipping unchanged `content_sha256`.
6. Build `semantic` kNN edges, `cochanged` edges from `git log --name-only` (last N commits), and git heat.
7. Consolidate L1/L2 clusters (cheap k-means on embeddings). LLM cluster summaries are optional and batched while the extraction LLM is loaded.

## 4. Query path: `code_context(query_or_symbol, repo)`

```
query ─┬─ fast paths (return immediately if confident):
       │    exact symbol / SCIP key match, file:line / stack trace (GraphKV)
       └─ parallel arms ──► weighted RRF ──► PPR arm ──► cross-encoder ──► packet
            dense (chunks.emb, query-embedding cache)                 top-50→10
            BM25 (identifier-aware tsvector)
            symbol-name trigram (pg_trgm)
            priors: git heat, failure memory (GraphKV)
```

Stage order (MDEMG `retrieval/service.go`, adapted):
1. Result cache (scorer-versioned).
2. Regex query type → per-type hints (seedN, hops, weights).
3. Temporal intent (hard filter / soft boost).
4. Arms in parallel; pre-fusion vector/BM25 RRF.
5. Path suppression.
6. Column-voting RRF over embedding / bm25 / graph (PPR) / structural (+ context if it earns it).
7. Sparse percentile gate (≤ 20).
8. Qwen3-Reranker; normalized blend.
9. Reverse-ref quota (SCIP refs).
10. Diversity.
11. Percentile confidence.
12. Packet.

- **PPR (§4.4).** Personalized PageRank over a small subgraph: 2-hop around the top-30 fused seeds, with edges weighted by type, e.g. calls 1.0, coactivated w, semantic sim, cochanged 0.5. It runs in-process with numpy power iteration and is a separate RRF arm. It's deterministic and needs no LLM.
- **Rerank (§4.3).** One Qwen3-Reranker call over ≤50 candidates, with the instruction "Given a code search query, judge whether this code is where the behaviour is defined or handled". Chunk text is clipped to keep prompts short.
- **Packet** (token-budgeted, GraphKV style). For each hit:
  - `path:start-end`, symbol, signature
  - `evidence_id` + `range_sha256`
  - a ≤ N-line snippet
  - callers/callees (names only)
  - the cluster label
  - likely tests
  - provenance `code/<repo>/<commit>`
- **After returning,** the gateway writes an `activations` row, and a background task applies the Hebbian update.
- **Runs in-process inside `brain-gateway`.** No extra service, no extra RAM.

## 5. Changes to GraphKV-Engine's source

All on branch **`brain/code-layer`** in `vendor/graphkv`, cut from `master@8bd7b2c`. `master` is never touched. I push only if you say so.

1. **Extract a library.** Move the pure helpers out of `mcp-server/server.py` into a new importable package `graphkv_core/`: proof/evidence, symbol ranges, stack traces, git heat, failure memory, test/config association. `server.py` re-imports them, so its behaviour is unchanged and the existing tests still pass.
2. **Add `graphkv_core/scip_reader.py`.** A Python SCIP reader that emits symbols, occurrences, and calls/references/implements edges.
3. **Add `graphkv_core/pg_store.py`.** A Postgres backend for the schema in §2, including failure memory (a jsonl import/export stays for compatibility).
4. **Indexed `rank_intent_targets`.** The same signals as today, but read from Postgres instead of rescanning the repo on every call. GraphKV's existing MCP gets that speedup too.
5. **Leave unused parts alone.** The C++ engine, Docker sandbox, NATS/Warden and OpenCode are untouched, just not deployed here.

The MDEMG-derived pieces (Hebbian, decay, semantic edges, clusters) and PPR live in `brain/gateway/brain/code/`, because they're specific to this system. Every patch gets a PATCHES.md entry with its eval delta.

## 6. Budget and eval hooks

- **RAM:** nothing resident beyond Postgres pages and the gateway process.
  - Vector storage at D=1024 halfvec is ~2 KB per chunk, so 200k chunks ≈ 400 MB plus HNSW.
  - That's the point where §4.5 benchmarks turbovec 4-bit (~0.5 KB/chunk at D=1024) against `halfvec` HNSW.
- **Eval:** the §8 code set (~150 pairs) is auto-generated from the same SCIP data:
  - "where is X defined" (from docstrings/names)
  - "where is X handled" (callers of error/route handlers)
  - cross-file questions via call chains
  - Ground truth is symbol and file IDs, so every arm/ablation in §8 is a config flag on the pipeline above.

## 7. Decisions

1. ~~Port MDEMG fully vs re-implement.~~ **Decided:** faithful port of the useful subset above, with no redundant functionality.
2. Don't deploy GraphKV's C++ engine; reuse its Python layer on Postgres. *(recommended; not objected to)*
3. SCIP primary + tree-sitter fallback. *(recommended; not objected to)*
4. **Still open:** keep GraphKV's `brain/code-layer` branch local-only, or push it to GitHub? Default: local only.

## 8. Progress

- GraphKV `brain/code-layer`: G1 mcp pin, G2 golden tests, G3 `graphkv_core` extraction. Done, see PATCHES.md.
