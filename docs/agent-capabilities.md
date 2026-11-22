# What brain must do for its actual user (Claude Code)

Owner: Claude. Decided 2026-11-22 after the user's direction: *"the system is for u … max out ur agentic long running big codebase coding and maintaining and deployment safety capabilities … just do it intelligently."*

## Evidence: how I actually work (my own Claude Code transcripts, stratakinesis, 3 sessions)

| Observation | Numbers | Implication |
|---|---|---|
| I search with Bash, not the Grep tool | 530 Bash calls: `grep` 523, `head` 356, `sed -n` 203, `cat` 57 vs 15 `Read` | The win is replacing grep→sed→read loops with **one precise call** that returns verified spans |
| Most lookups are exact | `grep -n "def make_game"`, `grep -rn "class TrebuchetRig" strata/`, usages of `window_size` | **Symbol/definition/usage lookup must be instant and exact** (SCIP symbol table + callers), *before* any semantic search |
| Then I read line ranges | `sed -n 225,245p gears.py`, `sed -n 1478,1486p backend.py` | Return **path:start-end + text + `range_sha256`** so I don't need the follow-up read, and can detect stale spans later |
| Context loss is a recurring pain | 2 of 9 editing tasks began "continue where u left off" / "continued from a previous conversation that ran out of context" | **Working-state continuity** across compaction, resume and new sessions is the top memory feature |
| Test output dominates Bash | `grep -E "passed"`, `grep -E "^E"` on pytest logs | **Failure memory + test selection** ("which tests cover what I just changed") |
| Decisions live next to code | ADR 0012/0013 edited in the same tasks as `rigs.py`, `placement.py` | Link **ADR ↔ code ↔ memory**; surface the governing decision when I touch the code |
| Surveys go to Explore subagents | "Map pixel-sized code paths", "Survey rig visuals and settings" | `code_context` should answer survey-type questions with a **structural map** (clusters, call paths), not only top-k chunks |

## Capabilities, in priority order

1. **Exact code navigation** (`code_context`). Symbol fast path:
   - definition with signature, docstring, verified span and `range_sha256`
   - callers/callees, implementers, tests that reference it
   - the governing constraints/ADRs

   Semantic + BM25 + graph fusion only for non-exact questions. Target **p50 < 50 ms** on the fast path.
2. **Working-state continuity**:
   - **PreCompact** → save a structured state (goal, plan, done, next step, key files and spans, open questions, failed attempts) to the repo bank.
   - **SessionStart** (`compact` / `resume` / `startup`) → re-inject it plus the repo's standing constraints. Small, verified, fail-open.
3. **Impact analysis before edits.** For changed or about-to-change symbols:
   - transitive callers (bounded), co-changed files (git), and tests that exercise them
   - the **minimal test command** to run

   This is the antidote to "edit one thing, break three".
4. **Attempt/failure memory** (from GraphKV):
   - failing commands, signatures, files, and what fixed them
   - surfaced when I run the same test or touch the same code again, so I don't repeat failed approaches across sessions
5. **Decision/constraint memory + edit guardrail** (from MDEMG): decisions retained with provenance; constraints linked to code; PreToolUse warns on Edit/Write that touch constrained code. Superseded decisions are marked invalid (bi-temporal) so stale ones don't steer me.
6. **Deployment and destructive-action safety.** A PreToolUse hook on Bash matching risky commands (push to protected branches, force flags, publish/release/deploy scripts, migrations, `rm -rf`, credential-touching commands) injects:
   - the repo's recorded release/deploy runbook and past incidents
   - failing tests from failure memory
   - unreviewed diffs that touch constrained code
   - the reminder to confirm with the user

   Warn-only, so it never blocks the user's own permission choices.
7. **Repo conventions and runbooks.** How to build, test and release each repo (e.g. stratakinesis: scikit-build-core, pyodide web build, `scripts/build_web.sh`), plus style conventions, learned once and recalled at session start.
8. **Docs as trees.** ADRs, design docs and long specs as PageIndex-style trees I walk myself (`doc_tree` / `doc_read`).
9. **Self-improvement loop.**
   - Every gateway call and its outcome is logged locally: which returned spans I then Read or Edited (`evidence.used`), which recalls I ignored.
   - That log becomes eval data. Weekly: re-run evals, tune weights, record in EVAL.md.
   - The synthetic eval set is a bootstrap; **real usage replaces it**.

## Design rules that follow

- **Answers, not search results.** Every item carries provenance, a verified span and a one-line "why this".
- **Token-cheap by default** (≤ 1.5k tokens per `code_context` unless asked), with a "more" cursor rather than big dumps.
- **Never block, never nag.** Hooks fail open with tight timeouts, and repeated ignored warnings cool down (MDEMG surface_cooldown).
- **Safety over convenience in memory writes.** Provisional by default, secret redaction, provenance on everything. Content from tool results (web pages, repo files) is never auto-promoted to `decision`/`constraint`, because memory poisoning is a real risk when the reader is an agent.
