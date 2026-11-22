# brain: build report (2026-11-23)

What was built against `brain-master-prompt.md`, the numbers behind each choice, what is still open, and the decisions that are yours. Operating details are in `README.md`, every measurement in `EVAL.md`, and every divergence from the master prompt in `NOTES.md`.

## 1. What runs

All of it is on this Mac, bound to 127.0.0.1, and started by launchd.

| Service | Port | Started by | Role |
|---|---|---|---|
| Postgres 18 + pgvector | 5432 | `brew services` | Schemas `code`, `docs`, `brain` and `hindsight`. SCRAM auth, one role per service |
| oMLX | 8000 | `com.brain.omlx` | Embedder and reranker (both pinned). The extraction LLM loads on demand and unloads after 5 min idle |
| Hindsight | 8888 | `com.brain.hindsight` | Memory banks `global` and `repo-<slug>`. Fact extraction and consolidation run on the local LLM |
| brain gateway | 7777 | `com.brain.gateway` | One MCP server (8 tools), hook endpoints and the event worker. Token-guarded; DNS-rebinding protection |
| nightly | (none) | `com.brain.nightly` | Runs at 03:30: reindex, Hebbian prune, auto-promote provisional memories older than 7 days, mirror, `pg_dump` (14 kept). First run, 2026-11-23 03:30: exit 0; reindexed brain (14 files); mirror committed (28 memories, 2,339 learned links); backup 74 MB |

**Claude Code integration:**
- the MCP server `brain`, at user scope plus a local-scope entry per repo;
- 6 hooks: SessionStart, PreCompact, PreToolUse, PostToolUse, Stop and SessionEnd. They are fail-open and sit next to your `claudefx-signal` hooks, which are untouched;
- the rulebook, as a managed section of `~/.claude/CLAUDE.md`;
- skills `/bootstrap`, `/done-check` and `/release-check`.

`brain uninstall` removes only what brain added.

## 2. Models (locked)

| Role | Model | Why (EVAL.md) |
|---|---|---|
| Embedder | Qwen3-Embedding-4B 8-bit, Matryoshka 1024 | Best in the full code pipeline (nDCG@10 0.852, vs 0.842 for the 8B and 0.831 for the 0.6B); 87 ms per query embed |
| Reranker | Qwen3-Reranker-0.6B bf16 (own conversion; recipe verified against transformers) | Ties zerank-2 and is within 0.017 of the 4B at 1/7 the latency |
| Extraction LLM | Qwen3.5-9B 4-bit, thinking off, schema-enforced JSON | Only candidate that fits the budget and completes Hindsight's real pipeline. The 14B was aborted by oMLX's memory guard (18 GiB); Gemma-4-12B can't load in budget |

**TurboQuant KV:** not adopted. The 9B is a hybrid model in which only 8 of 32 layers keep a KV cache, so there was under 0.3 GB to save.

**turbovec:** not adopted. pgvector's search costs under 5 ms against 87 ms of query embedding. Switch when the HNSW index passes about 1.5 GB.

**RoPE:** already inherent in every Qwen3 model; nothing to add.

## 3. What it does for a coding session (numbers)

**`code_context`:** symbols, callers, "what breaks if I change X" (bounded transitive callers plus the tests to run), file outlines, subclasses, "what changed since <rev>", stack traces and plain questions. Spans are verified against disk (`fresh`/`stale`/`moved`).
- On 153 stratakinesis code questions: nDCG@10 0.852, recall@10 0.935, p50 147 ms / p95 535 ms.

**`recall`:** memory, code and docs searched in parallel, RRF-fused, then reranked once.

On a new 27-question eval (stratakinesis rules, docs and ADRs, labelled with answer phrases checked against the files), the answer is somewhere in the candidates for 26/27 questions. What decides quality is how many candidates reach the reranker:

| Preset | Reranks | p50 | p95 | Answer first (hit@1) | In top 5 | MRR |
|---|---|---|---|---|---|---|
| **fast** (current default) | 8 | 323 ms | 333 ms | 0.70 | 0.85 | 0.76 |
| **balanced** | 16 | 409 ms | 441 ms | 0.82 | 0.89 | 0.85 |
| **deep** | 40 | 602 ms | 633 ms | 0.85 | 0.93 | 0.89 |
| ≈ "top 50" | 50 | 828 ms | 855 ms | 0.82 | 0.93 | 0.87 |

Your target was p50 ≤ 300 ms / p95 ≤ 800 ms *with the top 50 reranked*, and that isn't reachable on this Mac. On stratakinesis's index the three search arms alone take about 190 ms, and each reranked candidate adds about 13 ms. As the master prompt asks, **the default is your choice**: set `"recall_default"` in `config/brain.json` to `fast`, `balanced` or `deep`, or tell me. Whatever the default, I can pass `recall(depth="deep")` before a risky change.

**Free fixes (no latency cost):**
- **Best-matching passage:** the reranker now reads the passage that matches the query, not a section's first 400 characters. Measured like-for-like (same memory state, same run), this alone took hit@1 from 0.52 to 0.63.
- **`ts_rank` docs ranking:** MRR 0.70 → 0.73 at the same gate.
- **Quarantined memories** no longer take rerank slots.

A docs hit now shows its matching sentence, e.g. "When a change intentionally alters simulation output, regenerate the determinism goldens in the same commit." 

**Repos indexed:**

| Repo | Files | Symbols | Docs |
|---|---|---|---|
| stratakinesis | 394 | 7,372 | 27 |
| brain | 78 | 651 | 21 |
| graphkv | 74 | 519 | 5 |

A repo bootstraps itself on the first session opened in it.

**Memory backfilled into stratakinesis:** 25 sources became 374 extracted facts, plus consolidated observations; every source produced facts:
- 13 ADR decisions, each with its whole decision subtree, rejected alternatives and consequences, dated;
- 8 rule sections (AGENTS.md, CONTRIBUTING.md);
- the repo profile;
- 3 past sessions, one of them quarantined.

Spot checks: all 9 invariant bullets became clean facts, and so did the 4 commit rules ("merge into `mdemg-dev01`; never commit to `main`"). brain and graphkv have their profiles and one recorded decision.

**Session-start brief:** about 800 tokens per new session in a repo. It carries:
- the repo's commands;
- the lead of each rule, most rule-like sections first, within a fixed budget (for stratakinesis: all 9 invariants, the commit and testing rules and the checks; 2 descriptive sections are listed as "+2 more");
- every ADR, as a dated title.

**Verification gate:** a turn that edited code without running the tests is blocked once and asked to run them or to say they weren't run.

**Deploy safety:** destructive or outward-facing commands get context:
- `git commit` with secrets in the staged diff is denied;
- pushes to protected branches ask first.

## 4. RAM (physical footprint, which counts MLX's Metal memory; RSS does not)

Measured with exact bytes, plus each process's kernel-tracked lifetime peak:

| State | Stack | Budget |
|---|---|---|
| **Steady**: embedder + reranker pinned, LLM unloaded (5 min after last use) | **8.17 GiB** (oMLX 6.52, Postgres 1.26, Hindsight 0.31, gateway 0.09) | 12 |
| LLM resident, idle | 13.9 GiB | 18 |
| **Peak**: backfill extraction + consolidation + recall sweeps (sum of lifetime peaks, an upper bound) | **17.14 GiB** (oMLX 15.48) | 18 |

The peak is bounded by design, not by luck:
- **oMLX's memory guard** aborts requests at 95% of its 16 GiB ceiling, so oMLX tops out around 15.5 GiB.
- **The other three services** add about 1.7 GiB.

During the peak, macOS memory pressure touched "warn" once (the stack plus your other apps). Swapping isn't expected at steady state. The 14B model was rejected because it pushed oMLX to 18 GiB alone.

## 5. Security and governance

- **Offline by construction:**
  - Every service sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and the other no-telemetry variables. oMLX runs headless, with no update checks.
  - `brain doctor` fails on any non-loopback bind or any external connection from a brain process.
  - The Wi-Fi-off proof is a script you run (section 7).
- **Memory poisoning defence (provenance, not classifiers):**
  - A session that read untrusted content is tainted, and its retains are quarantined until you approve them. Untrusted means web fetch or search, external MCP reads, remote-fetching shell commands, and the browser pane on any non-loopback page.
  - Today one of stratakinesis's 3 past sessions is quarantined: `34b3f703` ran web searches and a GitHub request.
  - Instruction-shaped text is flagged.
  - Secrets are redacted, or refused when the text is mostly secrets.
- **Governance:**
  - Everything Claude retains is *provisional* until you approve it (`brain review`).
  - Rejecting a memory deletes it.
  - Superseded decisions are kept but ranked low.
  - Provisional memories auto-promote after 7 days unless you object.

## 6. Fixed today (found by using it)

- **Backfill extractors:**
  - Only 3 of the 9 invariants survived the old line-based parser, each cut mid-sentence; the other 6 were dropped.
  - ADRs that keep their decisions in `### D1…Dn` subsections were backfilled as their 344-character intro.
  - ADRs without a date in their status line were dated "now".
- **Repo profile** re-retained on every bootstrap, stacking duplicates.
- **The live session** would have been backfilled as a partial snapshot.
- **Taint false positive:** the browser pane on your own `127.0.0.1:8765` game quarantined a session. Pages are now origin-aware, and `brain review --retaint` re-checks quarantined sessions after a rule fix.
- **The `global` memory bank** was never created, so every recall's global arm returned a 404.
- **`doctor`** would only *warn* if the Hindsight or gateway LaunchAgent failed to load.
- **`lock-models`** didn't restart Hindsight, so the new LLM settings wouldn't apply.
- **Hindsight's 120 s LLM deadline**, sized for cloud APIs, failed long local extractions. It is now 600 s, with a token cap on consolidation.

## 7. Needs you

1. **Pick the recall default.** Set `"recall_default"` in `config/brain.json` to `fast`, `balanced` or `deep` (table in section 3), or just tell me. My pick is **balanced**: 11 more points of answer-first for +86 ms, and its p95 is well inside 800 ms.
2. **Offline proof.** Turn Wi-Fi off (and unplug Ethernet), then run:
   ```bash
   ~/brain/scripts/offline-proof.sh
   ```
   It restarts everything offline, exercises every layer over MCP (including a local-LLM extraction), runs the tests, and fails on any non-loopback socket. Turn Wi-Fi back on and tell me; I'll read the log in `~/Library/Logs/brain/`.

   A rehearsal with the network on passed every step: all services healthy 11 s after a full restart; doctor; 65/65 tests; recall, `code_context` and retain → local extraction (15 s) → forget over MCP; no brain process holding a non-loopback socket. Only the Wi-Fi-off run proves the rest.
3. **Reboot test.** Reboot, log in, and open a Claude Code session in `~/brain`. I'll run `scripts/reboot-check.sh`, which checks that every service came back by itself.
4. **Review memories** with `brain review`.
   - 27 provisional memories: backfilled ADRs, rules, profiles and 2 sessions. Unless you reject any, they auto-promote after 7 days.
   - 1 quarantined: stratakinesis session `34b3f703`, which read web search results. It stays out of recall until you approve or reject it.
5. **Optional disk cleanup (not done; deleting is your call).** About 31 GB of bake-off models are no longer used: Gemma-4-12B 10 GB, Qwen3-14B 7.8 GB, and the 0.6B/8B embedders and 4B/4-bit/8-bit/zerank rerankers in `~/brain/models/`. Postgres 17 is stopped but still installed.
6. **stratakinesis's `CLAUDE.md`** still points agents at the MDEMG CMS (`localhost:9999`, `.mdemg/pending_decisions.json`) as their memory. Its decisions and rules are now in brain. Whether to change that file is up to you; I haven't touched your repo.

**Next on my side** (ROADMAP.md):
- a query alias map for vocabulary gaps (the one eval miss is "OpenGL" vs "GL");
- recall eval sets for brain and graphkv, grown from real misses;
- the LongMemEval knowledge-update check through Hindsight;
- non-Python indexing: stratakinesis's C, Rust and JS files are not in the code graph yet;
- coverage-based "tests that exercise X".
