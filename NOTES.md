# NOTES — where reality differed from the master prompt

Recon date: 2026-11-22. Machine: Apple M6, 24 GB, macOS 27.2.1, 821 GB free, Homebrew 7.0.14.

## Pinned upstream commits (vendor/)

| Project | Upstream | Pinned commit | Commit date |
|---|---|---|---|
| omlx | jundot/omlx | 8d2c9c62 | 2026-11-22 |
| hindsight | vectorize-io/hindsight | 62a03bfc9 (hindsight-api 1.2.3) | 2026-11-21 |
| mdemg | reh3376/mdemg | 6aec4736 | 2026-11-03 |
| pageindex | VectifyAI/PageIndex | add6b17 (0.2.10) | 2026-11-21 |
| turbovec | RyanCodrai/turbovec | c3b043b (1.1.2) | 2026-10-06 |
| graphkv | Aqwerty321/GraphKV-Engine (default branch `master`) | 8bd7b2c | 2026-10-18 |

All forks stay on upstream `main` until a patch is needed; patches go on `brain/<feature>` branches.

## Infrastructure

- **Postgres 18, not 17.** Homebrew's `pgvector` 0.8.7 bottle ships only for postgresql@18/@19 now. Building it by hand into the @17 keg would be wiped by `brew upgrade`, so I used **postgresql@18 (18.7)** with brew-managed pgvector. postgresql@17 is installed with its service stopped. Its empty cluster at `/opt/homebrew/var/postgresql@17` is untouched; uninstall it whenever you like.
- Postgres overrides are appended to `/opt/homebrew/var/postgresql@18/postgresql.conf`: `listen_addresses='127.0.0.1'`, shared_buffers 512MB, and logs to `~/Library/Logs/brain/postgres-*.log`. launchd runs it via `brew services` (`homebrew.mxcl.postgresql@18`).
- Python: system python is 3.9. I use uv-managed 3.13 venvs under `~/brain/.venvs/` (oMLX requires `>=3.11,<3.14`).
- Also installed: go 1.27.4 (brew) and rust 1.100 (brew), for MDEMG and turbovec.

## oMLX (0.8.2)

- No positional model argument: `omlx serve --headless --host 127.0.0.1 --port 8000`. Config lives in `$OMLX_BASE_PATH/settings.json`; we use `~/brain/omlx-base`. Models load from local dirs only (`~/brain/models`), and HF-cache scanning is off.
- Routing is by **directory name**: the name must contain `embed` or `rerank`. That's why `scripts/fetch_models.py` renames the downloads.
- **Structured output needs the `grammar` extra** (xgrammar 0.2.8 + torch). Without it, `response_format=json_schema` *silently* falls back to prompt-only. It is installed.
- **Reranker recipe verified in source** (`omlx/models/reranker.py`): official system prompt, `<Instruct>/<Query>/<Document>` format, empty `<think>` block, and score = `sigmoid(logit_yes − logit_no)`, which equals `softmax([no,yes])[1]`, computed in fp32. The `instruction` can be passed per request. Still to do: verify numerically against the reference transformers implementation.
- **zerank-2** is `Qwen3ForCausalLM`. oMLX would score it with the Qwen3-Reranker template; whether that matches zerank's own template is unverified, so expect a mismatch until checked.
- **The embedder adds no query instruction.** The gateway must prepend `Instruct: …\nQuery: ` for Qwen3-Embedding queries. `dimensions` does Matryoshka truncation and renormalizes.
- Phone-home paths: a GitHub update check and an omlx.ai preset refresh (both admin-UI only), plus benchmark upload (user action only). `--headless` disables the admin UI. CORS defaults to `*`; we set `[]`.
- **Pin and idle unload are per-model settings** in `omlx-base/model_settings.json` (`is_pinned`, `ttl_seconds`). The server reads them at start, so a change written from outside needs an oMLX restart, and a restart unloads everything. The TTL checker skips pinned models and models with active requests. Since 2026-12-05 nothing is pinned: embedder and reranker 600 s, LLMs 300 s.
- **The gateway caches query embeddings** (an LRU of 2,048 in `Models`). Repeating a query skips the embedder, so a cold-start measurement needs a query not asked since the gateway started.
- **oMLX can strand memory after an unload under concurrent requests** (2026-12-14). The engine pool logs "settle indeterminate under concurrent activity" and skips the clean-up; the process then holds the unloaded model's GPU memory (7.7 GB of a 9B) until restarted, and under that pressure requests can hang. `brain pause` + `brain resume` (or `launchctl kickstart -k gui/$UID/com.brain.omlx`) clears it.
- Side effect: on startup oMLX writes `~/.omlx/bin/omlx-cluster-python` (a symlink shim), even with a custom base path.
- Metal working-set cap is 17.8 GB by default (`iogpu.wired_limit_mb` unset). Our oMLX ceiling is 16 GB (raised from 14 on 2026-11-22 when the user raised the peak budget to 18 GB), still below it, so no sysctl change is needed.
- **The gateway restarts oMLX when it strands memory** (`brain/omlx_guard.py`, since 2026-12-14). After an unload under concurrent requests oMLX can keep the unloaded model's GPU memory. When oMLX is idle (no requests for 5 min) and its `phys_footprint` exceeds its loaded models' `actual_size` + 2.5 GiB on two checks 2 min apart, the gateway runs `launchctl kickstart -k` under the heavy-job lease, at most once per 30 min. See EVAL.md "oMLX memory guard"; `brain doctor` shows an `omlx-guard` row; tune or disable via `"omlx_guard"` in `config/models.json`.

## Hindsight (1.2.3)

- The real package is `hindsight-api-slim`. `hindsight-api` is a meta-package pulling `[all]`, which includes local torch models and embedded pg0; we'll install **slim** plus only what's needed.
- `--host` defaults to **0.0.0.0**, so we must pass `--host 127.0.0.1`. Port is 8888.
- **Prompt said `RETAIN_MAX_COMPLETION_TOKENS` default ~ > 3000; actual default is 64000** (CHUNK_SIZE 3000 chars). For a local ~9–12B model we'll set it explicitly, e.g. 8192.
- Schema is configurable (`HINDSIGHT_API_DATABASE_SCHEMA`), so it fits the shared DB with separate schemas.
- The embedding column is `vector(N)`, not halfvec. Dimension is fixed once rows exist; `hindsight-admin reembed` exists.
- **No metadata filter in recall**, only tags. So `source:claude-code`, `status:provisional` and `kind:decision` will be **tags** (metadata is also set, for display).
- **No single-memory DELETE.** `PATCH /memories/{id}` `state=invalidated` soft-retires into an archive table. `forget` / `review reject` will use invalidate. Hard delete needs a DB-level operation or a document-scoped delete (we can give each gateway retain its own `document_id`, which makes `DELETE /documents/{id}` a true delete).
- **No bi-temporal model.** Facts have `occurred_start/end` and `mentioned_at`. Supersession is handled by async LLM *consolidation into observations*, which get rewritten with history. Raw superseded facts are **not** invalidated automatically. This is exactly the §4.7 risk; the eval decides whether we patch.
- Recall already does semantic + BM25 + graph + temporal → RRF(k=60) → cross-encoder → MMR → token budget.
- No telemetry. OTEL is off by default. The tokenizer is bundled (no tiktoken download). The default `local` embedder/reranker download from HF; we use openai/cohere-compatible providers pointed at oMLX instead.
- `@vectorize-io/hindsight-coding-agents`: defaults to **cloud** (`api.hindsight.vectorize.io`), **auto-updates via npm**, auto-seeds git history and spawns headless `claude -p` "codebase surveys". It also installs its own hooks and an MCP named `hindsight`. **Verdict: don't adopt.** It overlaps with brain-gateway hooks and has network-by-default behaviors. We may borrow ideas from its hook lifecycle.

## GraphKV-Engine (owner's repo)

- **GitHub reports the repo as public** (`isPrivate=false`), though the brief describes it as private. Check whether that's intended.
- ~13k LOC in three parts:
  - **C++26 engine.** Drogon WebSocket, Folly, USearch and Glaze. It parses SCIP into an immutable in-memory CSR graph, keeps a doc plane with dense+BM25+RRF, and emits OpenCode-shaped context packets.
  - **Python MCP servers:**
    - "Binary Star" (`server.py`, 2.3k LOC): rank_intent_targets, proof-carrying `edit_source_code` with `range_sha256`, Docker `execute_sandbox`, and failure memory.
    - "Local Search" (`search_server.py`): reads `graphkv-out/` built by the pure-Python `tools/build_graphkv_artifacts.py`.
  - **Rust "Warden" sidecar.** Uses NATS and a llama.cpp embedding endpoint.
- **macOS fit:**
  - The engine targets the NVIDIA TensorRT-LLM Docker image, with clang 22 and Folly. **Docker is not installed here.**
  - The README's dense chunk vectors are "deterministic local projections" (not real embeddings). Real embeddings are listed as next-step tech debt.
  - The default engine port **8888 collides with Hindsight's 8888**. It is configurable via `GRAPHKV_PORT`.
- No external network calls at runtime. The only external URLs are git clones in `benchmarks/opencode_repo_trials.py`. `ingest_web_documentation` fetches only URLs the agent passes in.
- **Implication for the merged code layer** (`docs/code-layer.md`, for your approval):
  - The most valuable pieces to carry over are the **ideas and Python code**: SCIP-derived symbol/call graph, evidence ids plus `range_sha256` verifiable coordinates, intent→target ranking (lexical, git-heat, failure-memory, structural), and compact budgeted packets.
  - The C++ arena (in-memory, NVIDIA/Docker-oriented) is less useful. Its role would be taken by Postgres tables + pgvector/turbovec, rather than running the C++ server as a separate always-on service.

## MDEMG

- **Much bigger than the prompt implies:** ~220k LOC of Go (go 1.26) with 172 HTTP routes. Storage has **no abstraction**: ~480 inline Cypher `tx.Run` sites across ~100 files.
- **Faithful port to Postgres: estimated 6–10 engineer-weeks.** Recommendation (to confirm in `docs/code-layer.md`): don't port MDEMG; **re-implement its core algorithms** directly in the merged code layer on Postgres. That means Hebbian CO_ACTIVATED_WITH updates, semantic ASSOCIATED_WITH edges, L1/L2 clustering consolidation, weighted RRF, and spreading activation (later PPR). These are each a few hundred lines; the rest of MDEMG (jiminy, ape, conversation, gaps, …) is out of scope.
- `LISTEN_ADDR` defaults to `:9999` (all interfaces). `serve` refuses to start without a reachable LLM unless `MDEMG_ALLOW_NO_LLM=1`.
- The OpenAI embedding client hard-codes 3072 dims and sends no `dimensions` field.
- One GDS call (`gds.similarity.cosine`) is used, but compose installs only APOC, so that path is likely broken upstream.
- Code parsing is regex-based for 28 languages; tree-sitter is used only for symbols in 7 languages.

## PageIndex (0.2.10)

- Three modes: **flash** (default; no LLM for structure, uses layout/bookmarks), classic (LLM-heavy TOC pipeline), and markdown (heading-based).
- The LLM goes through litellm. Point it at oMLX with `openai/<model>` + `OPENAI_BASE_URL`.
- **There is no tree-search algorithm in the OSS repo.** Search is agentic tool use, which is exactly what we want, since Claude walks the tree via `doc_tree`/`doc_read`.
- `extract_json` is fragile: it replaces every `None` and silently returns `{}`. We'll use oMLX `json_schema` constrained decoding for summaries instead.
- Hidden fetch: litellm's model-cost map is downloaded from GitHub in a thread. Set `LITELLM_LOCAL_MODEL_COST_MAP=True`.
- Local mode handles text PDFs only (no OCR).

## SCIP indexers (installed 2026-11-22 under ~/brain/tools)

- scip-python 0.6.8 (npm), scip-clang 0.4.1 and the scip CLI v0.10.0 (GitHub release binaries, sha256-verified for scip).
- **scip-python embeds the git commit as the package version in every symbol string,** so raw SCIP symbols are *not* stable across commits. `graphkv_core.scip_reader.stable_key()` normalises this.
- scip-python leaves `SymbolInformation.kind` unspecified and `display_name` empty; kind is derived from the descriptor grammar. Function/class definitions do carry `enclosing_range` (full body).
- Without the project's virtualenv, third-party imports are "unable to resolve" (external edges missing). Internal symbols, which are what the code layer needs, resolve fine.
- stratakinesis: ~93 C/H files, of which 88 are vendored Box2D. scip-clang is set up but not needed for the first corpus.

## turbovec (1.1.2)

- **`pg_turbovec` is not in the repo** and I couldn't verify that it exists. The §4.5 benchmark will compare in-process turbovec vs pgvector `halfvec` HNSW; that comparison is enough.
- Brute-force scan over 2/3/4-bit codes with NEON, inner product only (normalize first), and dims must be a multiple of 8. `IdMapIndex` provides u64 ids with O(1) remove. ~772 B/vector at d=1536 4-bit.

## Reranker verification (2026-11-22; `eval/checks/`)

- **oMLX's Qwen3-Reranker recipe is correct.** With identical weights, oMLX `/v1/rerank` matches the official recipe run directly in MLX: mean |Δ| 0.0002 for `Qwen3-Reranker-4B` 8-bit and 0.007 for `0.6B-4bit` (`reranker_mlx_direct.py`).
- **The 0.6B 4-bit quant is lossy.** Against the official transformers fp32 reference on `Qwen/Qwen3-Reranker-0.6B`, the same ranking held on 3/3 test queries, but scores are compressed (0.85→0.19, 0.97→0.62; mean |Δ| 0.14; `reranker_reference.py`). The fast fallback should be 0.6B at 8-bit/bf16 (~0.6–1.2 GB), not 4-bit. Added to the bake-off.
- **zerank-2 is Apache-2.0** (MLX build, `zeroentropy/zerank-2`, and `zerank-2-reranker`; card text confirms). Its **scoring recipe differs from Qwen3-Reranker**: system=query, user=document, generation prompt, score = raw logit of token 9454 "Yes" (`sigmoid(score/5)` for 0–1). oMLX would silently apply the Qwen3 template, so it's benchmarked via direct MLX scoring. oMLX gets patched only if zerank wins.

## Models (checked on HF 2026-11-22)

- All named candidates exist.
- **`jinaai/jina-code-embeddings-1.5b` is CC-BY-NC-4.0** (non-commercial) and has no MLX conversion. It needs a conversion and your OK on the license.
- `zerank-2` HF metadata says apache-2.0. The model card text still needs reading before adoption (as you asked).
- Extraction-LLM candidates current as of Nov 2026: `gemma-4-12B-it-qat-4bit`, `Qwen3.5-9B-4bit`, `Qwen3-14B-4bit`.
- **Bake-off losers moved to the Trash (2026-12-05, the user's request), about 31 GB:** gemma4-12b-it-qat-4bit, qwen3-14b-4bit, qwen3-embed-0.6b-8bit, qwen3-embed-8b-4bit-dwq, qwen3-rerank-0.6b-4bit, qwen3-rerank-0.6b-8bit, qwen3-rerank-4b-8bit, zerank2-rerank-8bit. Their oMLX settings were dropped. `~/brain/models` now holds only the three locked models. To re-run a bake-off: `scripts/fetch_models.py <name>` re-downloads a candidate. qwen3-rerank-0.6b-8bit was brain's own conversion: rebuild it from `models-ref/Qwen3-Reranker-0.6B`, which is kept because the locked bf16 reranker is converted from it.
- **Budget tension:** 4B-8bit embedder + 4B-8bit reranker ≈ 8.6 GB of weights. With Postgres + Hindsight + gateway, steady state will likely be ~10–11 GB, at or above the 10 GB cap, and a 12B-4bit LLM (~7 GB) would push the peak past 16 GB. The bake-off measures real RSS. The likely outcome is a 0.6B reranker or a 9B-class LLM; I'll show the trade-off table.

## Claude Code integration (checked 2026-11-22, Claude Code 2.1.311)

- **MCP scope:** `claude mcp add` supports `local` (default), `user` and `project`; precedence local > project > user. **Deviation from the prompt:** `brain add-repo` registers a **local-scope** `brain` entry (with `X-Brain-Repo: <slug>`) instead of writing `.mcp.json` into the repo. It's the same override behaviour, it adds no untracked file to the user's working tree, and there's no project-server approval prompt.
- **Hooks:** command hooks calling `curl … http://127.0.0.1:7777/hooks/<event> || true`, which are fail-open, with short timeouts. The user already has `claudefx-signal` hooks on several events; `brain hooks-install` appends next to them, never edits foreign entries, and backs up `settings.json` first.
- **PreCompact:** the hook's stdout becomes compaction instructions. The gateway also saves a deterministic working-state snapshot (from the transcript JSONL), which SessionStart(`compact`/`resume`) re-injects.
- **No global `~/.claude/CLAUDE.md` existed.** The brain section is staged at `config/CLAUDE.global.md` and will be installed together with MCP and hooks.

## han (testdouble/han, installed 2026-11-24 at the user's request)

- **What it is:** Test Double's suite of Claude Code skills and agents (MIT). It covers evidence-based planning, investigation, TDD/refactor loops, code review, ADRs, runbooks and project docs, plus 22 adversarial specialist agents the skills dispatch. It is prompts and a few read-only shell helpers: no hooks, no MCP servers, nothing that runs at install time.
- **Installed (user scope):** `han-documentation`, `han-coding`, `han-planning`, `han-research`, plus their dependencies `han-core` and `han-communication`. Left out:
  - `han-github`: posts PR reviews and creates issues, which is outward-facing;
  - `han-reporting`: stakeholder summaries for a team, not a solo repo;
  - the opt-ins: feedback posts to testdouble/han; atlassian and linear need external MCP servers.
- **Reviewed at commit abba73a** (the marketplace's main). `autoUpdate: false` is set on the `han` marketplace in `~/.claude/settings.json`, so new versions arrive only on purpose (`claude plugin marketplace update han`) and get read before use. That matters because a future version could add hooks, which run code on every tool call.
- **Permissions it grants itself:** while one of its skills runs, it may run `git *`, `gh *`, `npx *`, test runners and build tools without a prompt. Brain's PreToolUse gates still apply: secrets in a commit are denied, and a protected-branch push asks. `npx` and `gh` reads count as remote fetches for taint.
- **Cost:** ~12.8k tokens always-on in every session (`claude plugin details`). `han-core`'s agent roster is 5.6k of that. With han, the skill listing passed Claude Code's default budget: 1% of the context window × 4 chars/token, which is 10k tokens at 1M. Past that budget, the least-used skills drop to names only, among them han's planning/research skills and the claude.ai ones (docx, chrome, computer-use). `skillListingBudgetFraction: 0.016` (16k tokens; the full listing is 13.7k) keeps every description. `settings.json` was backed up first.
- **How it meets brain:**
  - han's ADR skill writes `docs/adr/*.md` (MADR-like: Considered Options, Decision, Consequences). Brain's ADR reader now keeps "Considered Options" (what was ruled out) and drops "Decision Drivers". The nightly job queues ADRs that are new or edited since the last run (`sync_adr_decisions`, keyed on the file hash), so they become decision memories without a re-bootstrap.
  - Its plan and investigation artifacts are markdown under the repo and reach recall through the docs layer.
  - The research-analyst agent's web reads sit in subagent transcripts, which the taint scan now covers.

## Gateway decisions

- **Rerank once.** Hindsight's reranker provider is set to `rrf`. `RecallRequest.rerank` is a *decision-model* option, not a cross-encoder switch, so the provider is the only way. The gateway runs the single Qwen3-Reranker pass across memory, code and docs.
- **Governance:** one Hindsight document per retain. Reject means `DELETE /documents/{id}` (true delete); approve means a status change in `brain.memory_docs`.
- **Postgres hardening:** SCRAM password auth on TCP (was `trust`), one role per service (`brain_hindsight`, `brain_gateway`), per-service schemas, `public` CREATE revoked. Unix-socket auth for the OS user is unchanged. The original `pg_hba.conf` is backed up next to it.

## Memory budget (changed by the user, 2026-11-22)

- **Original prompt:** steady ≤ 10 GB, peak ≤ 16 GB.
- **User, mid-build:** *"we can raise the cap a bit even 6GB free in total is completely fine at peak"*.
- **Now enforced** (`gateway/brain/config.py`, `brain doctor`):
  - **peak ≤ 18 GB** (6 GB free on the 24 GB machine);
  - **steady ≤ 12 GB.** "A bit" was my interpretation, leaving 12 GB free for normal work.

## Measuring memory on Apple Silicon

**RSS does not count MLX model weights.** MLX allocates them as Metal (`IOAccelerator`, graphics) memory. Measured 2026-11-22: oMLX with the 8B embedder and 4B reranker loaded showed **RSS 0.35 GB vs `phys_footprint` 8.41 GB** (7.35 GB IOAccelerator). Every RAM number in this project (`brain doctor`, bake-off footprints, budget tests) uses `footprint -p <pid>` summed over the process tree. The bake-off's per-model `model_footprint_gb` was footprint-based from the start; its early `omlx_peak_rss_gb` fields are invalid and ignored.

## ai-stack critique (the user's repo, 2026-11-22): what was adopted and why

Source: a subagent read ~30 files via `gh api`, read-only. Its findings were verified where they touch brain.

**Adopted:**
1. **Endpoint auth.** The "unauthenticated localhost HTTP is reachable from web pages" warning applied to brain's own `/hooks/*`: a plain POST works cross-site, and `session-end` read any `transcript_path`.
   - Fixed: a per-install token, rejection of browser `Origin`, a loopback-only `Host`, and MCP DNS-rebinding protection.
   - Tested: 403 for no token, browser Origin, or foreign Host.
2. **Provenance taint instead of classifiers.** Sessions that read untrusted content (web, browser, external MCP reads, remote-fetching shell commands) are tainted. Their retains, session-end condensates and historic-session backfills are **quarantined**: kept for review, but out of recall, briefs, guardrail context and auto-promotion.
   - The session binding is tamper-proof: the PreToolUse(retain) hook records the content hash with Claude Code's session id.
   - Instruction-shaped text is flagged deterministically, as a review signal.
3. **Deterministic gates with uniform verdicts** (Stop verification gate, commit secret deny, protected-push ask). These were already built and are validated by the critique.

**Rejected:**
- **Regex → classifier → warning injection guard.** Bypassed by all 14 probes: the regex caps what the classifier sees, the window budget can be exhausted, it runs too late, and it's advisory only.
- **An always-on classifier with agent-editable labels.** It costs RAM, their own numbers show it's unreliable, and its labels can be poisoned.
- **Writing config into repos; 0.0.0.0 binds; passwords in argv.**

**Queued (ROADMAP), done 2026-11-28:**
- the job lease and memory-pressure gate (`brain/jobs.py`; see "ROADMAP pass" below for the threshold);
- the `doctor` checks: every `brain` MCP entry's URL and token (read from `~/.claude.json`, faster than `claude mcp list`), hook matchers vs the tools the gateway serves, index staleness, backup age with a weekly restore test, review-queue size.
- gitleaks still waits for a Homebrew install; the built-in patterns guard commits meanwhile.

## Latency targets: how they are met (and one deviation)

- **`code_context`:** adaptive rerank. When ≥2 independent arms agree on #1, the reranker is skipped. p50 147 ms, p95 535 ms on the eval mix, with no quality loss (EVAL.md).
- **`recall`:** one rerank of the MDEMG-gated **top 8** (× 400 chars), not "the top 50" as the prompt says. **Update 2026-11-23:** the quality cost is now measured (EVAL.md "recall quality"): the gate is the bottleneck. Per the prompt ("show me the trade-off table and let me choose"), the user chose **balanced** (gate 16 × 300 chars: p50 409 ms, p95 441 ms, hit@1 0.82) on 2026-11-23; deep stays available per call. Reranking 50 costs ~0.8 s on this Mac with the 0.6B reranker, and 10 already cost ~220 ms. Result: p50 240 ms, p95 267 ms. The quality impact will be measured on the memory and docs evals; if it costs recall, a two-tier mode (fast default, `token_budget`-triggered deep rerank) is the fallback.
- **Batched rerank scoring** was tried as an oMLX patch and reverted (1.1–1.2×, unstable rankings on bf16; PATCHES.md O1).

## ROADMAP pass (2026-11-28): where the plan met reality

- **Memory-pressure gate = "not critical", not "normal".** This Mac sits at `kern.memorystatus_vm_pressure_level` 2
  ("warning") in its steady state: every sample on 2026-11-28, swap 3.2 of 4 GB, compressor ~12 GB, while brain's whole
  stack used 6.7 GB of its 12 GB budget (the rest was the browser and the Claude app). Waiting for "normal" would have
  stalled the nightly job; a heavy job adds 1-2 GB at most. Critical (4) still blocks.
- **Coverage map runs in place, not in a snapshot.** stratakinesis is an editable install with a compiled Box2D
  binding: a copy of the tree would still import the original. The run keeps its data file (`COVERAGE_FILE`) and
  pytest's cache out of the repo instead.
- **PDF docs: PageIndex's flash-mode idea, not PageIndex.** Running vendor/pageindex needs litellm, openai, openai-agents,
  mcp, PyPDF2, pypdfium2 and more; brain needs one parser (pypdfium2) plus its own section tree and local summaries.
- **scip-clang 0.4.1 emits no enclosing ranges**, so brain brace-matches C/C++ bodies itself (comments and literals
  skipped) before reading the graph; otherwise every function spans one line and every call is credited to its file.
- **Claude Code 2.1.330 (desktop) facts this relied on, checked in the binary and live:** plugins installed mid-session
  and hook changes in settings.json reach running sessions without a restart; PreToolUse input carries `agent_id` only
  for subagent calls; PostToolUseFailure sends `tool_name, tool_input, tool_use_id, error, is_interrupt`; and tool
  results can be cleared mid-session ("microcompact") with no hook firing, which is why the evidence bundle only reuses
  serves from the last 10 minutes.
- **Eval sets for brain and graphkv were written by a subagent** that read the docs and verified every expected
  phrase against its source; it found three retrieval defects (escaped docstrings, a 1,500-char docs window, brain's
  config/skill docs not indexed), fixed the same day (EVAL.md).
- **Installed with the user's OK (2026-11-28):** gitleaks 8.30.1 and rust-analyzer (Homebrew); pypdfium2, pytest-cov,
  tree-sitter and tree-sitter-language-pack 1.28 (brain's venv). The language pack downloads a grammar the first time it
  is asked to parse that language (it fetched Rust once that way during the trial), so brain only parses languages
  already in its cache, `~/brain/var/treesitter` (14 grammars, 62 MB; moved there because ~/Library/Caches can be
  purged): indexing stays offline. rust-analyzer runs with `CARGO_NET_OFFLINE=true`; a crate whose dependencies aren't
  in the local cargo registry (stratakinesis' rapier spike) can't be analysed and falls to tree-sitter definitions.
- **Hindsight keeps a deleted bank's queued operations.** Recreating a bank under the same name picked ~95 of them back
  up; cancel them first (`DELETE /v1/default/banks/{bank}/operations/{op}`). The operations list caps `limit` at 100:
  the first `lme_ku.drop_bank` asked for 200, got a 422, read it as "nothing queued" and cancelled nothing, so work
  still running after the delete left rows under bank ids with no bank: 336 units, 34 documents, 61 chunks, 518
  entities and 5,466 links under 9 ids after three runs (the third started before the fix). A running operation is
  cancelled cooperatively and can still write, so `drop_bank` now waits until nothing is pending or processing, and
  the eval re-creates and deletes each of its scratch banks once more at the end (`--sweep` for leftovers). That
  works on orphans: a bank delete purges every table by `bank_id` (`purge_bank_rows` in the vendored Hindsight), not
  through the bank row. Claude Code's removal check stops the sweep when Claude runs it: the user runs it.
- **Hindsight observations have no document of their own.** Recall returns observations (Hindsight's consolidation of
  several facts) with `document_id: null`, and brain's quarantine filter was keyed on document ids, so a quarantined
  retain came back through its observation (found when a recency trial moved one to the top of a recall-set query).
  Recall now asks for `include.source_facts` (unlimited) and an observation takes the worst status of its sources
  (`server.memory_status`). Hindsight's own reflect reads the whole bank, quarantined facts included, so `reflect`
  is brain's now: the same governed recall, then the local LLM.
- **Hindsight embeds a recall query with an instruction in front** (`HINDSIGHT_API_EMBEDDINGS_QUERY_PREFIX`, set in
  `scripts/run-hindsight.sh` because it needs a literal newline), so a plain embedding of the query is another vector
  (cosine 0.915). brain's `memory_query` instruction reproduces it bit for bit, and `tests/test_query_vector.py` pins
  the two (and the model and dims) together: change one, change both.
- **oMLX runs concurrent embedding requests one after another**: two single-query requests at once take 112 ms, one
  request carrying both 66 ms. Share or batch a vector rather than firing requests in parallel.
- **The LongMemEval eval reads the S set** (`longmemeval_s_cleaned.json`, about 50 sessions per question, most of them
  unrelated), not the oracle file its first docstring named: hence 10-15 minutes of extraction per question. Its first
  scorer (keyword overlap) counted "every two weeks" as the answer "every week"; the local LLM judges each fact now.

