# Code layer design: GraphKV-Engine + MDEMG, merged on Postgres

Status: **DRAFT, awaiting approval** (master prompt §4.2: nothing below gets built until you OK it).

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

### MDEMG (`vendor/mdemg`, pinned `6aec4736`): re-implement the algorithms, don't port the code

The Neo4j coupling is ~480 inline Cypher sites in ~100 files with no storage interface, so a port would be 6–10 engineer-weeks (see NOTES.md). The parts that matter are small and well specified, so they get **re-implemented in Python over Postgres**, citing MDEMG's code for each formula:

| MDEMG algorithm | Source | In merged layer |
|---|---|---|
| Hebbian `CO_ACTIVATED_WITH`: `w ← (1-μ)w + η·aᵢaⱼ`, soft cap `wmax·tanh(w/wmax)`, η=0.02, μ=0.01 | `internal/learning/service.go:305-500` | `edges(type='coactivated')`, updated async after each `code_context` call for co-retrieved top-k pairs |
| Lazy decay `w·(1 − d/√evidence)^days`, prune < 0.05 | `retrieval/service.go:2046`, `learning/service.go:1268` | Applied at read time; the nightly job prunes |
| Semantic `ASSOCIATED_WITH`: top-5 neighbours with cos ≥ 0.7 at ingest | `retrieval/service.go:2337` | `edges(type='semantic')` at index time |
| L0→L1→L2 consolidation (k-means/DBSCAN clusters, `GENERALIZES`/`ABSTRACTS_TO`) | `internal/hidden/service.go:348, 929` | `clusters` table: L1 = module-level clusters of symbols, L2 = subsystem clusters. An optional LLM summary per cluster (extraction LLM, on demand) answers broad "how does X work" queries |
| Weighted RRF (k=60, vec 0.7 / bm25 0.3) | `retrieval/hybrid.go:217` | Fusion stage, with weights tuned by the eval |
| Spreading activation over Hebbian edges | `retrieval/activation.go` | **Replaced by PPR** (§4.4), kept only as an ablation baseline |
| Optional LLM rerank | `retrieval/rerank.go` | Ablation only (§4.3); cross-encoder is the default |

Dropped from MDEMG: jiminy, ape, conversation, gaps, scraper, plugins, TSDB and the 172-route API.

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
clusters  (id, repo, layer 1|2, centroid halfvec, label, summary, member_count)
cluster_members (cluster_id, symbol_id)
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

## 7. Decisions I need from you

1. **Don't port MDEMG; re-implement its algorithms** (§1) instead of a 6–10-week Neo4j→Postgres port. *(recommended)*
2. **Don't deploy GraphKV's C++ engine;** reuse its Python layer and ideas on Postgres (§5). *(recommended)*
3. **SCIP primary + tree-sitter fallback** for symbols and the call graph. *(recommended)*
4. **GraphKV branch policy:** keep `brain/code-layer` local-only, or push it to GitHub?
