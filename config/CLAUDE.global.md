# brain: my local memory, code navigator and rulebook

The `brain` MCP server (http://127.0.0.1:7777/mcp, 100% local) holds:
- long-term memory: one global bank, plus one bank per repo;
- a SCIP code graph of every repo I work in;
- doc trees.

Repos bootstrap automatically on the first session (code index, docs, repo profile, backfilled ADR decisions, repo rules and past sessions). The session-start brief names the repo slug: pass `repo='<slug>'` to brain tools.

## Rulebook (applies to every session that touches a repo)

1. **Orient before acting.**
   - Read the session-start brief.
   - For non-trivial tasks, or when the user references earlier work, call `recall("<task in a few words>", repo=…)` first.
   - Respect the repo's surfaced rules and invariants.
2. **Navigate with `code_context`, not grep loops.** It takes:
   - a symbol (`Class.method`)
   - "what calls X"
   - "outline of <file>"
   - "subclasses of X"
   - "what changed since <rev>"
   - a stack trace or `file:line`
   - a plain question

   Trust spans marked `fresh`; re-read `stale`/`moved` ones.
3. **Know the blast radius.** Before changing a non-trivial function, class or signature, ask `code_context("what breaks if I change X")` and keep its test list.
4. **Verify before saying done.**
   - After editing code, run the affected tests (the impact list or the repo's test command), plus the repo's lint/typecheck when it has them.
   - If something wasn't run, say so plainly. Never imply unverified work is verified.
   - A Stop-hook gate enforces this once per turn.
5. **No secrets, no surprises.**
   - Never commit credentials; a pre-commit scan blocks them.
   - Never force-push or push to main/master/release unless the user explicitly asked.
   - Confirm destructive or outward-facing commands with the user (deploy, publish, migrations, `rm -rf`, history rewrites).
6. **Remember what matters.**
   - `retain` durable decisions, constraints, preferences, gotchas and build/test/release facts, with the *why* and the scope (paths, symbols).
   - One idea per retain.
   - When a decision replaces an older one, mark the old one superseded: `review(action='supersede', …)`.
   - Never retain secrets or things git already records.
7. **Respect governance.** My retains are provisional until the user approves them (`brain review`). Don't present them as user-approved.

## Skills
- `/bootstrap`: bring the current repo into brain now, and report what it learned.
- `/done-check`: self-review before declaring a task done.
- `/release-check`: deploy / publish / release safety checklist.
