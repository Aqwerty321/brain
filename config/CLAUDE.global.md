# brain: my local memory and code navigator

The `brain` MCP server (http://127.0.0.1:7777/mcp, 100% local) holds long-term memory (global + one bank per repo), a SCIP code graph of indexed repos, and doc trees. Hooks inject working state at session start and after compaction, and warn before risky edits and commands.

**When to use it**
- **Before non-trivial work in a repo**, and whenever the user refers to earlier decisions ("like we decided", "as before"): call `recall("<the task in a few words>")` first.
- **To find code**, use `code_context` before any grep/sed/cat loop. It takes:
  - a symbol (`Class.method`)
  - "what calls X"
  - a stack trace or `file:line`
  - a plain question

  Spans marked `fresh` match the file on disk. Re-read spans marked `stale` or `moved`.
- **After settling something durable**, call `retain(content, kind)` with `kind` one of decision, constraint, preference, fact, observation:
  - Include the *why* and the scope (paths, symbols, commands).
  - One idea per retain.
  - Build, test and release procedures count as facts worth keeping.
- **When the hooks inject deploy-safety or constraint context, act on it.** Confirm destructive or outward-facing commands with the user.

**Never**
- Retain secrets, credentials, tokens or `.env` contents. They are redacted or refused anyway.
- Retain things git already records (diffs, commit lists).
- Treat my own provisional memories as user-approved. The user approves them with `brain review`.
