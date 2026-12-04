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
                                    oMLX (:8000): embedder + reranker + extraction LLM, all on demand
                                    mirror/ (git, Markdown) + backups/ (pg_dump ×14) = source of truth
```

## Models (locked 2026-11-22/23; see EVAL.md)

| Role | Model | Resident |
|---|---|---|
| Embedder | Qwen3-Embedding-4B 8-bit, Matryoshka 1024 dims (code chunks, memories, queries) | on demand, 10 min idle unload, 4.2 GB |
| Reranker | Qwen3-Reranker-0.6B bf16 (converted from the official checkpoint; recipe verified against transformers) | on demand, 10 min idle unload, 1.3 GB |
| Extraction LLM | Qwen3.5-9B 4-bit, thinking off, schema-enforced JSON (won the bake-off on Hindsight's real retain pipeline; the 14B and Gemma-4-12B don't fit the RAM budget) | on demand, 5 min idle unload, 5.6 GB |

Measured (EVAL.md):
- **`code_context`:** p50 147 ms / p95 535 ms (adaptive rerank), nDCG@10 0.852 on 153 code questions.
- **`recall`** on stratakinesis (27 questions), by preset:
  - fast: p50 323 ms, hit@1 0.70;
  - balanced: p50 409 ms, hit@1 0.82;
  - deep: p50 602 ms, hit@1 0.85.

  The default is **balanced** (the user's choice; `recall_default` in `config/brain.json`), and `recall(depth=…)` overrides it per call.
- **RAM** (physical footprint, GiB): 1.9 idle (no model loaded), 8.2 while searching and 17.1 at peak (sum of lifetime peaks), against budgets of 12 steady and 18 peak.
- **Cold start:** the embedder and reranker unload after 10 idle minutes (since 2026-12-05, the user's choice). The first search after that pays the load: recall 1.9 s instead of 0.43 s (EVAL.md).

## Tools (MCP `brain`)

| Tool | Use |
|---|---|
| `code_context(query_or_symbol)` | Exact navigation (Python and C/C++). Takes a symbol (`Class.method`), "what calls X", "what breaks if I change X" / "tests for X" (the tests that actually execute it when the repo has a coverage map), "outline of <file>", "subclasses of X", "largest / most-called functions [under <path>]", a stack trace or `file:line`, or a plain question. Returns verified spans (`ev:` evidence id; `fresh`/`stale`/`moved` checked against disk) and, for search hits, which arms found each (`why`). **Evidence bundle:** a body already shown in the same conversation context (main thread or one subagent, told apart by the PreToolUse hook's `agent_id`) within 10 minutes comes back as a reference with its exact lines; compaction and session start reset it. |
| `recall(query, scope, token_budget, depth)` | Memory + code + docs in parallel, RRF-fused, reranked **once** by the cross-encoder on each candidate's best-matching passage. `depth`: fast / balanced / deep (8 / 16 / 40 candidates). Provisional memories rank slightly lower; repo items slightly higher. Docs hits show the matching sentence. Every hit shows its final score; the header counts each layer and says `DOWN` (with the reason) when a layer failed, so missing memories never look like an empty answer. |
| `retain(content, kind, scope)` | Store a fact / decision / preference / observation / constraint. Secrets are redacted or refused; stored as *provisional*. A rule that looks like an earlier one is judged by the local LLM in the background; a replacement opens a supersede proposal (`brain review`, `review()`). |
| `reflect(question, scope)` | Synthesised answer over memories (local LLM). |
| `doc_tree(doc)` / `doc_read('<doc>:<node>')` | Walk a document's section tree (one-line LLM summaries of long sections, written in the background the first time a tree is asked for), read a section. Markdown and PDF (`brain index-doc`). |
| `forget(id)` / `review()` | Governance: delete your own retain; list proposals and provisional items. |

Scope: inside a repo registered with `brain add-repo`, a local-scope MCP entry sends `X-Brain-Repo`, so the tools default to `global + repo-<slug>`. Elsewhere, the user-scope entry means `global` only.

## Hooks (installed with `brain hooks-install`)

| Hook | What it does |
|---|---|
| SessionStart | Unknown git repo: bootstraps it in the background (index, docs, profile, backfills). Known repo: injects the last working-state snapshot (after compaction/resume: the exact one), index status + repo commands, and an index of the repo's rules (lead of each) and ADR decisions. |
| PreCompact | Saves a deterministic working-state snapshot from the transcript (requests, plan + statuses, files edited/read, failing commands). Returns compaction instructions that preserve them. Clears the session's guardrail and evidence-bundle state, since the earlier notes and bodies leave the context. |
| PreToolUse | **First Edit/Bash of a session that never got the SessionStart brief** (the desktop app can restart a session under a new id without running SessionStart): delivers the brief once. **Edits:** warns with recorded constraints/decisions that mention the file, once per file per session; a memory shown for 3 files goes quiet for the session, and memories that keep going quiet rank lower (`brain review` lists them). **Bash:** commands that would delete, publish, deploy, migrate or rewrite shared history (force-push, publish, deploy, migrations, `rm -rf` outside temp, …) get deploy-safety context: the repo's rules and decisions, deploy-related first, plus failing test runs from the last 12 h (once an hour per session). A command is judged by what it runs (`brain/shellcmd.py`): words in heredoc data, quoted arguments or read-only viewers (`grep deploy`, `echo …`) don't count. `git commit` with secrets in the staged diff (brain's patterns plus gitleaks, when installed) is denied; pushes to protected branches ask. **retain:** binds the content hash to the session (taint). |
| PostToolUse | Records which spans were read/edited (feeds Hebbian learning), test runs, failing test runs (a runner's own summary line, e.g. `pytest | tail` whose exit status the pipe hid), and untrusted reads (web, external MCP, remote fetches; the browser pane only off-loopback), which quarantine that session's retains. Every memory derived from a session also scans its transcript (`taint.transcript_taint`: its subagents, and an earlier session whose history a restart copied in), which catches reads the hooks missed; a retain no hook tied to a session is quarantined too. |
| PostToolUseFailure | A call that failed, which PostToolUse never sees: for Bash, every command that exited non-zero. A failing test run counts as a test run for the verification gate and lands in `code.failures`; output the model still saw (a failing `curl`) taints the session, even when the call was interrupted. A command counts as a test run by what it executes (`shellcmd.runs_tests`): `git commit -m "fix pytest"`, `pip install pytest` and comments don't. |
| Stop | Verification gate: code edited in a registered repo after the last test run blocks the stop once, asking for the affected tests or an explicit "not run". |
| SessionEnd | Snapshot plus a queued, redacted conversation condensate, retained as a provisional observation (decisions get extracted by Hindsight); quarantined when the session's transcript shows untrusted reads. |

## Operate

```
brain doctor          services, 127.0.0.1-only binds, physical-footprint RAM vs budget, external-connection check, hooks,
                      index staleness, governance queue, backup age + last restore test, heavy-job lease + memory
                      pressure, every `brain` MCP entry's URL/token and the hook matchers' tools vs what the gateway serves
brain status          + repos, vectors, memory governance counts
brain add-repo PATH   index code (SCIP: Python via scip-python, C/C++ via scip-clang, Rust via rust-analyzer; tree-sitter
                      definitions for JS/TS, Go, Java, Ruby, shell and more) + docs (+ vectors once models are locked), create the bank, register MCP (local scope)
brain reindex SLUG    incremental (unchanged files untouched; history kept via valid_to)
brain bootstrap [PATH] index + profile + backfill a repo (ADR decisions, rule sections, past sessions); --dry-run
brain review          list provisional/quarantined memories, open supersede proposals and noisy guardrails;
                      --approve ID… / --reject ID… (reject = delete); --accept-proposal N… / --dismiss-proposal N…;
                      --retaint re-checks session memories (provisional and quarantined) against their transcripts
brain eval [SUITE]    code | recall | docs | usage | all on the real pipeline; --record appends dated rows to EVAL.md
                      (the nightly job runs all of them weekly)
brain coverage-map S  map tests to the lines they execute (the repo's own tests under pytest-cov); --enable = weekly
brain index-doc FILE  index a Markdown or PDF spec/paper outside any repo as a global doc (--summarize: summaries now)
brain docs-summarize  one-line local-LLM summaries for long doc sections (--doc X | --repo R)
brain backup          Markdown mirror commit + pg_dump (14 dailies); --restore-test restores the newest dump into a scratch
                      database and compares row counts with the live one (the nightly job does it weekly)
brain nightly         under the heavy-job lease: reindex code + docs + missing vectors, queue ADRs new or edited since the last run
                      as decisions; then prune decayed Hebbian
                      links, re-check session memories' taint (tighten only), then auto-promote
                      provisional > 7 days, mirror, backup, weekly restore test (LaunchAgent 03:30)
brain lock-models     write the model choice to models.json + hindsight.env + oMLX settings; restarts oMLX and Hindsight
brain rotate-token    new gateway token in secrets.env, the MCP entries (user + per-repo) and hooks; restarts the gateway; proves the old token gets 403.
                      Hooks switch at once; sessions already running lose brain's tools until they restart or resume (it lists them)
scripts/offline-proof.sh   with Wi-Fi OFF: restart everything offline, exercise every layer, fail on any non-loopback socket
scripts/reboot-check.sh    after a reboot: every service came back by itself, doctor, live recall
```

Heavy jobs (bootstrap, the session-start refresh when HEAD moved, nightly, restore test) hold one lease, a Postgres advisory
lock that a crashed holder releases, and never start under *critical* memory pressure; LLM extraction events wait the same
way. ("Warning" is this Mac's steady state with the models resident, so gating on "normal" would stall the nightly job.)
On start the gateway applies pending migrations and reconciles: runs a restart cut short are marked interrupted, and their
repos, plus any repo with chunks missing vectors, are refreshed.

Services are LaunchAgents (`launchd/*.plist`, installed by `scripts/install-launchd.sh`). Logs go to `~/Library/Logs/brain/`. Postgres runs via `brew services` (postgresql@18).

## Where things are

`NOTES.md` (reality vs the master prompt) · `PATCHES.md` (every vendored-source change) · `EVAL.md` (every measured decision) · `ROADMAP.md` (improvement queue) · `docs/` (design: code-layer, gateway events, agent capabilities) · `gateway/` (the `brain` package) · `eval/` (harness + datasets) · `vendor/` (pinned forks; GraphKV on `brain/code-layer`).
