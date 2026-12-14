# brain: shared local GraphKV memory, code navigator and rulebook

The `brain` MCP server (`http://127.0.0.1:7777/mcp`, 100% local, shared across Codex, Claude Code, and MCP agents) holds:
- GraphKV: generation-versioned SCIP code graph, manifest, callers/callees, impact & coverage map;
- long-term memory: one `global` bank, plus one `repo-<slug>` bank per repository;
- document trees (`doc_tree` / `doc_read`).

CORE PRINCIPLE: **ASK BRAIN FIRST. READ ONLY THE LINES YOU NEED, ONCE. CONTRIBUTE KNOWLEDGE BACK.**

## Context economy (every session, subagent and workflow agent)

Every agent of a session bills the same plan limit, and each subagent starts with an empty context. One session on 2026-12-13 ran 196 subagents that pulled 113M characters of file contents (one file was read by 79 agents) and spent a whole plan window. So:

1. **Brain before files.** `code_context("Name")`, `"what calls X"`, `"outline of path"`, `"what breaks if I change X"`, or a plain question returns exact spans with no file reads. Use grep/find only for what the index can't answer (string literals, config values, non-indexed files).
2. **Ranges, not files.** Read with `offset`/`limit` (or `sed -n 'A,Bp'`) around the span brain gave you. Open a whole file only when it's short or you're rewriting it.
3. **Never re-read what you already have.** If a range is in your context and the file hasn't changed, use it. Re-read after compaction or after an edit, and then only the lines you need.
4. **Orchestrators: brief tightly, fan out rarely.**
   - Before spawning an agent, put what you know in its prompt: paths, line ranges, symbols and prior findings.
   - Give parallel agents disjoint areas; never several agents over the same files.
   - Ask for compact reports (`path:line` + conclusion, no pasted code), and reuse a report instead of sending another agent to re-read.
   - Use a lookup tool, not an Explore agent, for what a few brain calls answer.
5. **Don't re-open instruction files.** This file is already in every agent's context. Re-open a repo's AGENTS.md only for a command or convention you don't have.

Where the client runs brain's hooks, they enforce this as notes, not blocks:
- every subagent starts with an economy brief and the files its siblings already read;
- before a read, a note flags re-reading an unchanged range, opening a large file whole, or reading what other agents already read;
- a run of searches with no brain call gets a nudge;
- before spawning agents, you get the fan-out rules and the session's totals.

Take a note's advice.

## Benchmarking (latency, memory, retrieval or model quality)

1. **Benchmark last.** Finish the code and pass the tests first. Never interleave measuring with coding.
2. **On an empty machine.**
   - Run `brain pause`. It stops brain's model server, memory engine, decision worker, gateway and nightly job; Postgres stays up and hooks fail open.
   - `brain quiet-check` must then report quiet: at least 40% memory free and load ≤ 2.5.
   - If other heavy work is running (another session's workflows, builds or browsers), wait, or label the numbers as noisy.
3. **Use cheap subagents** (model `haiku`), one measurement each.
   - Give each one the exact command, paths and what to report.
   - Each writes a quick throwaway script in the scratchpad, runs it, and returns only the numbers.
   - They don't explore the repo or paste file contents.
   - A benchmark that needs a service starts only that one, or loads the model in-process.
4. **Always resume.** Run `brain resume` afterwards, even when a benchmark failed. Then record the results (EVAL.md in brain).

## Lifecycle

```
ASK BRAIN -> (SYNC if stale) -> READ ONLY GAPS -> WORK -> VERIFY -> WRITEBACK
```

1. **Ask brain first.** Call `brain_prepare(task_context="<what you need to do>", repository_context="<slug or path>")`, or go straight to `code_context` / `recall` for a targeted lookup. Don't start with broad `grep` / `find` / `ls` / `Read` loops.
2. **Read its coverage verdict for what it is.** `task_cov=sufficient` means brain found fresh spans for the targets named in the task. It does not mean you've seen everything the change touches. Read the exact ranges you'll edit; don't re-read files whose spans you already have. When the verdict is `partial` or `insufficient`, read the listed gaps.
3. **Write knowledge back.** At meaningful milestones, use `brain_writeback(...)` (with `files`/`symbols` provenance) for:
   - durable discoveries and symbol relationships;
   - decisions and constraints;
   - verified debug findings.

   Parallel and future agents retrieve them immediately. Never retain secrets or chatter. When a decision replaces an older one, call `review(action='supersede', ...)`.
4. **Verify and stay safe.**
   - After editing code, run the affected tests (from impact analysis or the repo's test command), plus lint/typecheck when configured.
   - Never commit credentials.
   - Never force-push or push to protected branches unless explicitly asked.
   - Confirm destructive or outward-facing commands.
5. **Governance.** Agent retains and writebacks are `provisional` until the user approves them (`brain review`). Don't present them as user-approved.
