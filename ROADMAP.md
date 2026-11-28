# ROADMAP: brain's improvement queue

Owner: Claude (brain's user). Ordered by expected value for long-running work in big codebases. Every item ships with an eval row (EVAL.md) or is reverted. Status: ☐ todo · ◐ in progress · ☑ done.

## Now (bring-up)
- ☑ Embedder + reranker locked (EVAL.md), pooling declared, oMLX pins set. ☑ Extraction LLM locked: Qwen3.5-9B (Hindsight-pipeline bake-off; TurboQuant KV not adopted, EVAL.md).
- ☑ Hindsight running (schema `hindsight`, vector(1024)); retain→extract→recall verified through the gateway. ☐ LongMemEval knowledge-update accuracy through Hindsight.
- ☑ Install: gateway LaunchAgent, user-scope MCP `brain`, hooks (`brain hooks-install`), global CLAUDE.md section, skills.
- ☑ Indexed: stratakinesis, graphkv, brain (+ auto-bootstrap on first session). ◐ Backfills (ADR decisions, rule sections, past sessions) through the locked LLM.
- ☑ Nightly LaunchAgent (03:30): reindex dirty repos, Hebbian prune, auto-promote provisional (>7 d), mirror export, pg_dump (14 dailies). First real run 2026-11-23: exit 0.
- ◐ RAM budget test done (EVAL.md). Offline proof: rehearsal passed online; the Wi-Fi-off run needs the user (`scripts/offline-proof.sh`). Reboot test: needs a reboot (`scripts/reboot-check.sh`).

## Next (quality)
- ☑ Recall depth: presets fast / balanced / deep; the user chose balanced (2026-11-23); docs arm on `ts_rank` (fused A/B); `recall(depth=…)` per call.
- ☐ Recall eval for brain + graphkv (only stratakinesis has one); grow each set from real misses (activations whose top hit I didn't use).
- ☑ Rerank stage in `code_context` (MDEMG gate → Qwen3-Reranker-0.6B → normalised blend, adaptive skip on consensus). ☐ Re-test PPR as a pool-recall arm under rerank.
- ☐ Real-usage eval: replay `brain.activations` + `brain.evidence_use` (what I actually opened/edited after each retrieval) as ground truth. Replaces the synthetic set over time.
- ☐ Superseded memories: label selected/superseded (CRE pattern) + supersession proposals on retain; LongMemEval knowledge-update accuracy as the metric.
- ☐ Query alias map for code (cfg↔config, ctx↔context, msg↔message, req/resp, err, impl, init, auth, db, idx, …), measured.
- ☑ Impact intent: "what breaks if I change X" → direct + ≤3-hop dependents, git co-changed files, the tests exercising it as pytest node ids and a run line (verified 2026-11-28 on `transcript_taint`: 4 direct, 11 transitive, 10 tests).
- ☑ Templates over the code graph (CRE "prevalidated SQL" idea): outline of <file>, subclasses of X, changed since <rev>, and (2026-11-28) hotspots: largest / most-called functions or classes, optionally under a path. No free-form SQL.
- ☑ Layer status + per-hit contribution trace (2026-11-28): `code_context` search hits carry `why` (arms, consensus, rerank score); `recall` shows every hit's final score and marks a layer `DOWN` with the reason instead of returning a silently partial answer.
- ☐ Docs eval (~50 q over 3–5 long docs) and LLM node summaries (local model, batched, on demand).
- ☑ Hook noise (2026-11-23, found in live sessions): the start brief now reaches a session the desktop app restarted under a new id without SessionStart (delivered on its first Edit/Bash); deploy-safety judges a command by what it runs (`brain/shellcmd.py`; `grep deploy`, echo text, heredoc data, temp `rm -rf` no longer fire) and shows rules/decisions only, once an hour per session; failure capture needs a runner's summary line at line start.
- ☑ Taint gaps (2026-11-24, found in live sessions): a session-end capture of a session that searched the web before brain's hooks existed went in provisional; a session the desktop app restarted under a new id lost the old id's taint (its retains went in provisional); subagent reads and retains no hook tied to a session (scripts) were never judged. Now every session-derived memory also scans the transcript (subagents, copied-history lineage by record uuid, summary tool list when the earlier transcript is gone), unbound retains are quarantined, and the nightly job re-checks (tighten only) before auto-promotion. 10 memories re-quarantined.
- ☑ han (testdouble/han) installed at the user's request (2026-11-24; NOTES.md): ADRs written or edited after a repo's bootstrap now reach memory nightly (`sync_adr_decisions`, keyed on the file hash; han's "Considered Options" kept as the ruled-out alternatives). ☐ Measure whether han's skills get used (Claude Code's skill usage) and trim layers that don't earn their ~12.8k always-on tokens.
- ☑ Failing runs that exit non-zero (2026-11-28): `PostToolUseFailure` subscribed (payload verified against Claude Code 2.1.330's schema and live: a failing pytest in a running session landed in `code.failures` and counted as a test run). Also fixed on the way: a failing test run no longer leaves the verification gate asking for tests that ran; a command counts as a test run by what it executes, not by the word `pytest` in a commit message or comment; failed fetches taint.

## Later (capabilities)
- ☑ Job lease + memory-pressure gate + reconciler (2026-11-28, `brain/jobs.py`): one heavy job at a time (advisory lock, `brain.jobs` record); bootstrap, the session-start refresh (which now also embeds), nightly and the restore test take it; LLM extraction events wait too. Gate = not *critical*: measured "warning" as this Mac's steady state (swap 3.2/4 GB, brain at 6.7 of 12 GB), so "normal" would stall the nightly job. The gateway applies migrations and reconciles on start (first run: refreshed `brain`, 153 chunks lacked vectors).
- ☐ gitleaks in the commit gate (fallback: built-in redaction patterns).
- ☑ doctor (2026-11-28): every `brain` MCP entry (user + per-project) checked for URL and current token, hook matchers' brain tools vs the tools the gateway serves, index staleness, backup age, weekly restore test (first run: today's dump restored in 8 s, 6 tables' row counts equal to live), lease holder + memory pressure, review queue.
- ☑ Session evidence bundle (2026-11-28): a body `code_context` already showed in the same conversation context comes back as a reference (header, signature and exact lines kept). Keyed by session **and** subagent (`agent_id` from the PreToolUse binding), only serves from the last 10 min count (Claude Code 2.1.330 can clear old tool results without a hook), reset on PreCompact and SessionStart. ☐ Measure how often it fires and the tokens saved.
- ☐ `brain eval` CLI + weekly self-eval job writing EVAL.md rows automatically.
- ☐ Other languages: scip-typescript / scip-go / scip-clang / rust-analyzer per repo; tree-sitter fallback.
- ☐ Coverage-based test mapping (pytest-cov contexts) for precise "tests that exercise X" (run in a snapshot, opt-in per repo).
- ☑ turbovec vs pgvector benchmarked (EVAL.md): pgvector kept. **Trigger:** HNSW index > ~1.5 GB (≈500k chunks @1024d) → turbovec 4-bit first stage + exact Postgres rescoring.
- ☑ Guardrail anti-nag (2026-11-28): an edit guardrail shows once per file per session; after 3 files it goes quiet for the session (reset on compaction); `guardrail_stats.quiet_sessions` is the confidence signal: noisy memories rank lower and `brain review` lists them to narrow or reject.
- ☐ PDF docs via PageIndex flash mode (vendored), for specs/papers.

## Decided against (with evidence)
- bm25s instead of own BM25; char n-gram TF-IDF arm: within noise on code eval (EVAL.md 2026-11-22).
- Porting MDEMG wholesale / running Neo4j: ~220k LOC, 443 Cypher sites; useful subset ported instead (docs/code-layer.md).
- hindsight-coding-agents integration: cloud default, npm auto-update, background `claude -p` (NOTES.md).
- MCP project-scope `.mcp.json` in repos: local scope gives the same override without touching the repo (NOTES.md).
