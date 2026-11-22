# brain-gateway design (part 1: events: "when memory changes, everything downstream runs")

Status: DRAFT. Covers the event pipeline. The MCP tool surface (§5 of the master prompt) is specified in part 2, written in Phase 6.

## Goal

When anything changes (a memory is retained, a file is edited, Claude uses a piece of code, a night passes), every dependent derivation runs by itself. Claude Code is the reasoner for the judgments that need intelligence, and it does them **inside the conversation you're already having**, without spawning headless sessions and without a local LLM doing work Claude does better.

## Verified Claude Code capabilities this relies on

Checked against the current hooks/MCP docs (code.claude.com/docs/en/hooks, /mcp, /channels), Nov 2026:

| Capability | Use here |
|---|---|
| `http` hooks: POST the event JSON to a URL; 2xx JSON parsed like command output; errors and timeouts are **non-blocking** (fail-open by default) | All hooks POST to `http://127.0.0.1:7777/hooks/<event>`, with no shell scripts to maintain |
| `additionalContext` from SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, Stop | Inject recall summaries, pending proposals, constraint warnings |
| `async: true` command hooks deliver their context on the next turn; **`asyncRewake: true` wakes Claude when the hook exits 2**, with stderr as a system reminder | Background derivations that finish mid-conversation can surface **without you typing**. Waking an *idle* session is still unverified; I'll test it in Phase 6 |
| PreToolUse/PostToolUse get `tool_name`, `tool_input`, `tool_response`, `session_id`, `cwd` | Know which files and spans Claude actually read or edited |
| SessionEnd: output is discarded, with a 1.5 s default budget | Only a quick hand-off to the gateway; the work runs there |
| MCP channels (`notifications/claude/channel`) | **Not used.** Research preview, and it needs Team/Enterprise enablement plus dev flags |
| Scope precedence local > project > user; HTTP entries take `headers` | Project `.mcp.json` `brain` (with `X-Brain-Repo`) overrides the user-scope `brain` inside repos. Project servers prompt once; `brain add-repo` adds them to `enabledMcpjsonServers` in your user settings |

## Event bus: a Postgres outbox, not a new service

```
brain.events(id bigserial, ts, kind, scope, payload jsonb, status, attempts, session_id)
INSERT ... ; NOTIFY brain_events        -- same transaction as the write that caused it
```

The gateway runs a worker (asyncio) that `LISTEN`s, claims rows (`FOR UPDATE SKIP LOCKED`), and runs handlers. Events are durable, retried, replayable for eval, and in the nightly mirror. No Redis or NATS, so no extra RAM.

## Producers → events

| Producer | Event |
|---|---|
| gateway `retain` / `forget` / `review` | `memory.retained`, `memory.invalidated`, `memory.approved` |
| gateway `code_context` / `recall` | `retrieval.served` (the activation set) |
| http hook PostToolUse `Read\|Edit\|Write\|MultiEdit` | `evidence.used` (path + line span, matched against recently served evidence ids) |
| FSEvents watcher in the gateway, for registered repos, debounced 2 s | `code.file_changed` |
| http hooks SessionStart / Stop / SessionEnd | `session.started`, `session.turn_ended`, `session.ended` |
| launchd nightly | `maintenance.nightly` |

## Handlers

### Deterministic, immediate, no LLM

| Event | Handler |
|---|---|
| `code.file_changed` | Fast path: tree-sitter re-parse of that file, re-chunk, re-embed only changed chunks, update edges. Mark the repo dirty so a full SCIP pass runs on commit or after 10 min idle |
| `retrieval.served` | Hebbian co-activation update (ported MDEMG learning: η, μ, tanh cap, maturity schedule) |
| `evidence.used` | Stronger Hebbian reinforcement for spans Claude actually opened or edited (the outcome signal MDEMG's eventgraph/jiminy track). It also marks those recall items "useful" for eval |
| `memory.retained` | **Link to code**: paths/symbols mentioned in the memory become `applies_to` edges between memory and code nodes |
| `memory.retained` | **Supersession candidates**: same scope, same subject, semantically close, older decision → candidate pair |
| `memory.retained` | **Promotion candidates** (the meta / cross-space idea): a repo-scoped item that's near-duplicated in ≥2 other repo banks, or `kind=preference` → candidate for `global` |
| `maintenance.nightly` | Edge decay and prune, L1/L2 cluster refresh, auto-promote provisional items older than 7 days, mirror export, backup |

### Judgments: done by Claude, in your conversation

Candidates from above become **proposals** (`brain.proposals`, each with evidence and a suggested action). They reach Claude through three channels, from least to most intrusive:

1. **In the tool result.** `retain` returns `followups`, e.g. "this looks like it supersedes decision d-41 from 2026-09-03; invalidate it?" Claude decides right there.
2. **At your next prompt.** The UserPromptSubmit http hook injects a one-line note when proposals are pending ("brain: 2 pending (1 supersession, 1 promotion)"). Claude calls `review()` when relevant.
3. **Mid-conversation wake-up** (`asyncRewake`), only for high-priority items. Example: an edit about to land in code linked to a constraint that was just superseded. It's rate-limited, a few per hour at most, so it never nags.

Claude acts through the normal tools (`retain(scope=global, …)`, `forget(id)`). Everything it writes is still `source=claude-code, status=provisional`, so your `brain review` stays the final say.

### Bulk generation: local LLM, on demand, TTL-unloaded

Hindsight's own retain extraction and consolidation, cluster summaries and doc-tree summaries are throughput work, so they go to the local model. Claude isn't spent on them.

## Guardrail (ported idea from MDEMG `internal/guardrail`)

A PreToolUse http hook on `Edit|Write|MultiEdit` (timeout 1 s, fail-open):
- The gateway looks up constraints and decisions linked (`applies_to`) to the file or symbols being edited.
- If any match, it returns `additionalContext`: "Constraint d-17 (2026-08-02): never call the payments API synchronously from request handlers."
- **Warn only, never block.** MDEMG's LLM evaluator is dropped, because Claude reads the constraint and judges it itself.

## Why Claude for judgments, and not headless `claude -p` or the local LLM

- **Headless sessions** spend your usage in the background without you seeing them (that's what hindsight-coding-agents' "codebase survey" does, and I rejected it).
- **A 9–12B local model** is weaker than Claude at "does this decision supersede that one?", and loading it costs ~6–7 GB.
- **Doing it in-session** costs a few hundred tokens per proposal, happens while you're there, and is visible and correctable.
