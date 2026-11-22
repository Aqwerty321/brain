"""brain-gateway: one MCP server (streamable HTTP, 127.0.0.1:7777/mcp) + hook endpoints.

Tools (small surface): recall, retain, reflect, code_context, doc_tree, doc_read, forget, review.
Hooks: POST /hooks/<event> receives Claude Code's hook JSON (via a tiny curl command hook) and
returns hook output JSON (or plain compaction instructions for pre-compact). Every hook path is
fail-open: errors return an empty 200.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response

from .code.search import CodeContext
from .db import aconnect
from .memory import Memory, bank_for
from .models import Models, cfg
from .transcript import extract_state, render_state

log = logging.getLogger("brain.gateway")
STATE: dict = {}


# ---------------------------------------------------------------------------- repo / scope resolution
async def repo_for_path(path: str | None) -> str | None:
    """The registered repo whose root contains `path` (longest root wins)."""
    if not path:
        return None
    async with await aconnect() as conn:
        cur = await conn.execute(
            "SELECT slug FROM code.repos WHERE %s = root OR %s LIKE root || '/%%' ORDER BY length(root) DESC LIMIT 1",
            (path, path))
        row = await cur.fetchone()
    return row[0] if row else None


def header_repo(ctx: Context | None) -> str | None:
    try:
        h = ctx.headers if ctx else None
        return (h or {}).get("x-brain-repo") or None
    except Exception:
        return None


def banks(scope: str, repo: str | None) -> list[str]:
    if scope == "global" or not repo:
        return ["global"]
    if scope == "repo":
        return [f"repo-{repo}"]
    return [f"repo-{repo}", "global"]  # auto / all


def code_ctx(repo: str) -> CodeContext:
    cache = STATE.setdefault("cc", {})
    if repo not in cache:
        cache[repo] = CodeContext(repo)
    return cache[repo]


# ---------------------------------------------------------------------------- fusion
def _short(t: str, n: int) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[: n - 1] + "…"


async def fused_recall(query: str, scope: str, repo: str | None, token_budget: int, session_id: str | None = None) -> str:
    t0 = time.perf_counter()
    mem: Memory = STATE["memory"]
    models: Models = STATE["models"]
    cands: list[dict] = []

    async def mem_arm(bank: str):
        try:
            res = await mem.recall(bank, query, max_tokens=3000)
        except Exception as e:  # memory layer down -> degrade, never fail the call
            log.warning("recall %s failed: %s", bank, e)
            return []
        return [{"layer": "memory", "bank": bank, "id": r["id"], "doc": r.get("document_id"), "text": r["text"],
                 "type": r.get("type"), "when": r.get("mentioned_at") or r.get("occurred_start"), "rank": i}
                for i, r in enumerate(res[:30])]

    async def code_arm():
        if not repo or scope == "global":
            return []
        try:
            cc = code_ctx(repo)
            intent, hits = await asyncio.to_thread(cc.rank, query, 15)
        except Exception as e:
            log.warning("code arm failed: %s", e)
            return []
        out = []
        async with await aconnect() as conn:
            for i, h in enumerate(hits):
                cur = await conn.execute(
                    "SELECT qualname, kind, path, start_line, end_line, signature, doc FROM code.symbols WHERE repo=%s AND key=%s AND valid_to IS NULL",
                    (repo, h.key))
                row = await cur.fetchone()
                if row:
                    q, kind, path, s, e, sig, doc = row
                    out.append({"layer": "code", "id": f"{path}:{s}-{e}", "text": f"{path} :: {q}\n{sig or ''}\n{doc or ''}",
                                "display": f"{kind} {q}  {path}:{s}-{e}" + (f" — {_short(doc, 120)}" if doc else ""), "rank": i})
        return out

    async def docs_arm():
        from .docs.store import search_nodes
        def run():
            from .db import connect
            with connect() as conn:
                return search_nodes(conn, query, repo if scope != "global" else None, 12)
        try:
            rows = await asyncio.to_thread(run)
        except Exception as e:
            log.warning("docs arm failed: %s", e)
            return []
        return [{"layer": "docs", "id": f"{r[0]}:{r[1]}", "text": f"{r[2]} › {r[3]}\n{r[9]}",
                 "display": f"{r[2]} › {r[3]}  ({r[5]}:{r[6]}-{r[7]}) doc_read('{r[0]}:{r[1]}')" + (f" — {_short(r[4], 140)}" if r[4] else ""),
                 "rank": i} for i, r in enumerate(rows)]

    arms = [mem_arm(b) for b in banks(scope, repo)] + [code_arm(), docs_arm()]
    for res in await asyncio.gather(*arms):
        cands.extend(res)
    if not cands:
        return f"recall: nothing found for {query!r} (scope={scope}, repo={repo or '-'})"
    # RRF across arms (k=60), then ONE cross-encoder rerank over the top 40
    for c in cands:
        c["rrf"] = 1.0 / (60 + c["rank"] + 1)
    pool = sorted(cands, key=lambda c: -c["rrf"])[:40]
    try:
        scores = await models.rerank(query, [c["text"] for c in pool])
    except Exception as e:
        log.warning("rerank failed (%s); using RRF order", e)
        scores = [c["rrf"] for c in pool]
    statuses = await mem.statuses([c["doc"] for c in pool if c.get("doc")])
    for c, s in zip(pool, scores):
        st = statuses.get(c.get("doc") or "", "approved")
        c["status"] = st
        c["score"] = s * {"provisional": 0.9, "superseded": 0.4}.get(st, 1.0) * (1.1 if (c.get("bank", "").startswith("repo-") or c["layer"] in ("code", "docs")) else 1.0)
    pool.sort(key=lambda c: -c["score"])
    lines, used = [], 0
    budget_chars = token_budget * 4
    for c in pool:
        if c["layer"] == "memory":
            when = (c.get("when") or "")[:10]
            flag = {"provisional": " provisional", "superseded": " SUPERSEDED"}.get(c["status"], "")
            line = f"- [mem {c['bank']} {c.get('type') or ''} {when}{flag} id:{c['id'][:12]}] {_short(c['text'], 400)}"
        else:
            line = f"- [{c['layer']}] {c['display']}"
        if used + len(line) > budget_chars:
            break
        lines.append(line)
        used += len(line)
    ms = (time.perf_counter() - t0) * 1000
    await log_activation("recall", session_id, repo, query, pool[: len(lines)], ms)
    return f"recall scope={scope} repo={repo or '-'} ({ms:.0f} ms, {len(lines)}/{len(cands)} items)\n" + "\n".join(lines)


async def log_activation(tool: str, session_id: str | None, repo: str | None, query: str, items: list[dict], ms: float) -> None:
    try:
        async with await aconnect() as conn:
            await conn.execute(
                "INSERT INTO brain.activations (session_id, tool, repo, query, items, latency_ms) VALUES (%s,%s,%s,%s,%s::jsonb,%s)",
                (session_id, tool, repo, query[:2000],
                 json.dumps([{k: c.get(k) for k in ("layer", "id", "bank", "score")} for c in items]), ms))
    except Exception as e:
        log.debug("activation log failed: %s", e)


# ---------------------------------------------------------------------------- MCP server
@asynccontextmanager
async def lifespan(_server):
    from .worker import run_forever
    STATE["models"] = Models()
    STATE["memory"] = Memory()
    stop = asyncio.Event()
    task = asyncio.create_task(run_forever(stop))
    try:
        yield {}
    finally:
        stop.set()
        await task
        await STATE["models"].close()
        await STATE["memory"].close()


INSTRUCTIONS = """brain: Claude's local long-term memory + code navigation (all on this Mac).
- code_context: FIRST choice to find code in an indexed repo: exact symbol/definition, callers ("what calls X"),
  stack traces/file:line, or a plain question. Returns verified spans (ev: evidence id, fresh/stale) so you can
  edit without re-reading. Cheaper and more precise than grep+sed loops.
- recall: before non-trivial work and whenever past decisions/constraints/preferences matter. Fuses memory
  (global + this repo) and code, reranked once.
- retain: decisions, constraints, preferences, gotchas, how-to-build/test/release facts. Never secrets
  (they are redacted/refused). Stored as provisional until reviewed.
- reflect: synthesized answer over memories. forget/review: governance."""

mcp = MCPServer(name="brain", instructions=INSTRUCTIONS, lifespan=lifespan)


@mcp.tool(structured_output=False)
async def recall(query: str, scope: str = "auto", token_budget: int = 1500, repo: str | None = None, ctx: Context = None) -> str:
    """Retrieve relevant memories (decisions, constraints, preferences, facts), code and docs for a query.
    scope: auto (repo + global when in a repo) | repo | global. repo: the repo slug from the session-start
    brief (defaults to the X-Brain-Repo header). token_budget caps the answer size."""
    repo = repo or header_repo(ctx)
    return await fused_recall(query, scope, repo, max(200, min(token_budget, 6000)))


@mcp.tool(structured_output=False)
async def retain(content: str, kind: str = "fact", scope: str = "auto", source: str = "claude-code",
                 repo: str | None = None, ctx: Context = None) -> str:
    """Store a memory. kind: fact | decision | preference | observation | constraint.
    scope: auto (this repo if in one, else global) | repo | global. repo: slug from the session-start brief.
    Secrets are redacted or refused."""
    repo = repo or header_repo(ctx)
    sc = "global" if scope == "global" else ("repo" if repo else "global")
    res = await STATE["memory"].retain(content, kind=kind, scope=sc, repo=repo, source=source if source in ("claude-code", "user") else "claude-code")
    if not res.get("stored"):
        return f"not stored: {res.get('reason')}"
    note = f" (redacted: {', '.join(res['redacted'])})" if res.get("redacted") else ""
    out = f"stored {res['document_id']} in {res['bank']} as {res['status']}{note}"
    if kind in ("decision", "constraint", "preference"):
        sims = await STATE["memory"].similar_rules(res["bank"], content, res["document_id"])
        if sims:
            out += ("\nSimilar earlier rules. If the new one replaces any, call "
                    f"review(action='supersede', ids=[...], by='{res['document_id']}'):\n"
                    + "\n".join(f"  {d} [{k} {str(ts)[:10]}] {_short(c, 200)}" for d, k, ts, c in sims))
    return out


@mcp.tool(structured_output=False)
async def reflect(question: str, scope: str = "auto", repo: str | None = None, ctx: Context = None) -> str:
    """Synthesized answer over the scoped memory banks (slower; uses the local LLM)."""
    repo = repo or header_repo(ctx)
    outs = []
    for b in banks(scope, repo):
        try:
            outs.append(f"[{b}] " + await STATE["memory"].reflect(b, question))
        except Exception as e:
            outs.append(f"[{b}] unavailable: {e}")
    return "\n\n".join(outs)


@mcp.tool(structured_output=False)
async def code_context(query_or_symbol: str, repo: str | None = None, token_budget: int = 1500, ctx: Context = None) -> str:
    """Navigate code in an indexed repo: a symbol (`Class.method`), "what calls X", a stack trace or
    file:line, or a natural-language question. Returns definitions with signature/doc, callers, tests,
    callees and verified line spans (evidence id + fresh/stale against the file on disk)."""
    repo = repo or header_repo(ctx)
    if not repo:
        return "code_context: no repo in scope (call with repo=<slug>, or run `brain add-repo` in the project)."
    try:
        cc = code_ctx(repo)
    except ValueError as e:
        return str(e)
    return await asyncio.to_thread(cc.query, query_or_symbol, max(800, min(token_budget, 8000)) * 4)


@mcp.tool(structured_output=False)
async def doc_tree(doc_id: str, ctx: Context = None) -> str:
    """Table-of-contents tree of an indexed document: node ids, line ranges, one-line summaries.
    doc_id: numeric id, repo-relative path (docs/adr/0012-x.md), or a title fragment ("ADR 0012").
    Walk it, then doc_read('<doc>:<node_id>') the sections you need."""
    from .docs.store import render_tree
    return await asyncio.to_thread(render_tree, doc_id, header_repo(ctx))


@mcp.tool(structured_output=False)
async def doc_read(node_id: str, ctx: Context = None) -> str:
    """Full text of one document section: node_id as '<doc_id>:<node_id>' from doc_tree (e.g. '12:0003')."""
    from .docs.store import read_node
    return await asyncio.to_thread(read_node, node_id, header_repo(ctx))


@mcp.tool(structured_output=False)
async def forget(memory_id: str, reason: str = "", ctx: Context = None) -> str:
    """Delete a memory you retained (gateway document id 'brain-…') or invalidate a memory unit id."""
    return await STATE["memory"].forget(memory_id, reason)


@mcp.tool(structured_output=False)
async def review(action: str = "list", ids: list[str] | None = None, by: str | None = None, ctx: Context = None) -> str:
    """Governance. action='list' (default): open proposals + your provisional memories.
    action='supersede', ids=[old document ids], by=<new document id>: mark older decisions/constraints/preferences
    as superseded (kept for history, ranked far lower). Approving provisional memories is the user's call (`brain review`)."""
    if action == "supersede":
        if not ids or not by:
            return "review(action='supersede') needs ids=[old ids] and by=<new id>"
        return await STATE["memory"].supersede(ids, by)
    pend = await STATE["memory"].pending(20)
    async with await aconnect() as conn:
        cur = await conn.execute("SELECT id, kind, priority, summary FROM brain.proposals WHERE status='open' ORDER BY priority DESC, ts DESC LIMIT 20")
        props = await cur.fetchall()
    out = [f"open proposals: {len(props)}"] + [f"  #{p[0]} [{p[1]} p{p[2]}] {p[3]}" for p in props]
    out += [f"provisional memories: {len(pend)}"] + [f"  {d[0]} {d[1]} {d[2]} {str(d[4])[:16]}: {_short(d[5], 160)}" for d in pend]
    return "\n".join(out)


# ---------------------------------------------------------------------------- hooks
def _ctx_out(event: str, text: str) -> Response:
    if not text:
        return Response(status_code=200)
    return JSONResponse({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}})


BOOTSTRAPS: dict[str, asyncio.Task] = {}


def _brain_cfg() -> dict:
    p = Path.home() / "brain/config/brain.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


async def ensure_repo(cwd: str | None) -> tuple[str | None, str | None]:
    """(slug, note). Registered repo -> maybe a background incremental reindex when HEAD moved.
    Unknown git repo -> background bootstrap (index + docs + profile + backfill) unless excluded."""
    import fnmatch
    import subprocess
    from .bootstrap import bootstrap, git_root
    from .code.indexer import repo_slug
    if not cwd:
        return None, None
    root = await asyncio.to_thread(git_root, Path(cwd))
    if root is None:
        return await repo_for_path(cwd), None
    slug = await repo_for_path(str(root))
    cfg = _brain_cfg()
    if slug is None:
        if not cfg.get("auto_bootstrap", True) or any(fnmatch.fnmatch(str(root), os.path.expanduser(pat)) for pat in cfg.get("bootstrap_exclude", [])):
            return None, None
        slug = repo_slug(root)
        if slug not in BOOTSTRAPS or BOOTSTRAPS[slug].done():
            BOOTSTRAPS[slug] = asyncio.create_task(asyncio.to_thread(bootstrap, root, slug, True, False))
        return slug, (f"brain: first session in `{slug}` ({root}). Bootstrapping it in the background (code index, docs, "
                      f"repo profile, backfill of ADR decisions / repo rules / past sessions). code_context works once indexing "
                      f"finishes (usually < 1 min); pass repo='{slug}' to brain tools.")
    head = (await asyncio.to_thread(subprocess.run, ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)).stdout.strip()
    async with await aconnect() as conn:
        cur = await conn.execute("SELECT head_commit FROM code.repos WHERE slug=%s", (slug,))
        row = await cur.fetchone()
    if row and head and row[0] != head and (slug not in BOOTSTRAPS or BOOTSTRAPS[slug].done()):
        from .code.indexer import index_repo
        BOOTSTRAPS[slug] = asyncio.create_task(asyncio.to_thread(index_repo, root, slug, None, False))
        return slug, f"brain: `{slug}` moved to {head[:8]} since the last index; reindexing changed files in the background."
    return slug, None


async def hook_session_start(data: dict) -> Response:
    cwd = data.get("cwd")
    source = data.get("source") or "startup"
    parts: list[str] = []
    try:
        repo, note = await ensure_repo(cwd)
    except Exception as e:  # never block a session start
        log.warning("ensure_repo failed: %s", e)
        repo, note = await repo_for_path(cwd), None
    if note:
        parts.append(note)
    async with await aconnect() as conn:
        if source in ("compact", "resume", "clear"):
            cur = await conn.execute(
                "SELECT text, ts FROM brain.session_state WHERE (session_id=%s OR repo=%s) ORDER BY ts DESC LIMIT 1",
                (data.get("session_id"), repo))
            row = await cur.fetchone()
            if row:
                parts.append(row[0])
        elif repo:
            cur = await conn.execute(
                "SELECT text, ts FROM brain.session_state WHERE repo=%s AND ts > now() - interval '3 days' ORDER BY ts DESC LIMIT 1", (repo,))
            row = await cur.fetchone()
            if row:
                parts.append(f"(from the previous session in this repo, {str(row[1])[:16]})\n" + row[0][:2500])
        if repo:
            cur = await conn.execute("SELECT indexed_at, head_commit, settings->'profile'->'commands' FROM code.repos WHERE slug=%s", (repo,))
            r = await cur.fetchone()
            if r:
                cmds = r[2] or {}
                parts.append(f"brain: repo `{repo}` (pass repo='{repo}' to brain tools) indexed {str(r[0])[:16]} @ {str(r[1] or '')[:8]}. "
                             "Use code_context for navigation."
                             + ("\nrepo commands: " + "; ".join(f"{k}: `{v}`" for k, v in cmds.items()) if cmds else ""))
        cur = await conn.execute(
            "SELECT kind, left(content, 220) FROM brain.memory_docs WHERE status <> 'rejected' AND kind IN ('constraint','decision') "
            "AND (repo=%s OR bank='global') ORDER BY created_at DESC LIMIT 8", (repo,))
        rules = await cur.fetchall()
        if rules:
            parts.append("Standing decisions/constraints:\n" + "\n".join(f"  - [{k}] {c}" for k, c in rules))
        cur = await conn.execute("SELECT count(*) FROM brain.proposals WHERE status='open'")
        n = (await cur.fetchone())[0]
        if n:
            parts.append(f"brain: {n} open proposal(s); call review() when convenient.")
    return _ctx_out("SessionStart", "\n\n".join(parts))


async def hook_pre_compact(data: dict) -> Response:
    """Save a deterministic working-state snapshot, and return compaction instructions (plain text)."""
    cwd = data.get("cwd")
    repo = await repo_for_path(cwd)
    st = await asyncio.to_thread(extract_state, data.get("transcript_path", ""), cwd)
    if st:
        text = render_state(st, "## brain: working state saved before compaction")
        async with await aconnect() as conn:
            await conn.execute(
                "INSERT INTO brain.session_state (session_id, repo, cwd, trigger, state, text) VALUES (%s,%s,%s,%s,%s::jsonb,%s)",
                (data.get("session_id"), repo, cwd, f"precompact:{data.get('trigger', '')}", json.dumps(st), text))
    return PlainTextResponse(
        "When summarizing, preserve precisely: the user's current goal and latest instructions; the active plan with "
        "step statuses; decisions made and their reasons; files edited (paths) and the specific functions/line ranges "
        "involved; commands/tests that failed and their error lines; what was tried and did not work; open questions; "
        "and the exact next step. Drop verbose tool output.")


EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
RISKY = re.compile(
    r"\bgit\s+push\b.*(--force|-f\b|--mirror)|\bgit\s+push\b.*\b(main|master|release)\b|\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r|"
    r"\b(npm|pnpm|yarn)\s+publish\b|\btwine\s+upload\b|\bcargo\s+publish\b|\bgh\s+release\s+create\b|"
    r"\b(terraform|tofu)\s+(apply|destroy)\b|\bkubectl\s+(apply|delete|rollout)\b|\bhelm\s+(upgrade|install|uninstall)\b|"
    r"\b(alembic|prisma|flyway|liquibase)\b.*\b(upgrade|downgrade|migrate|deploy)\b|\bDROP\s+(TABLE|DATABASE|SCHEMA)\b|"
    r"\bdeploy\b|\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-[a-z]*f", re.I)


async def hook_pre_tool(data: dict) -> Response:
    """Warn-only guardrail: constraints touching the file being edited; deploy/destructive context for Bash."""
    tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
    cwd = data.get("cwd")
    repo = await repo_for_path(cwd)
    notes: list[str] = []
    async with await aconnect() as conn:
        if tool in EDIT_TOOLS and inp.get("file_path"):
            fp = inp["file_path"]
            base = Path(fp).name
            cur = await conn.execute(
                "SELECT kind, left(content, 260), created_at FROM brain.memory_docs WHERE status <> 'rejected' "
                "AND kind IN ('constraint','decision') AND (repo=%s OR bank='global') AND (content ILIKE %s OR content ILIKE %s) "
                "ORDER BY created_at DESC LIMIT 4", (repo, f"%{base}%", f"%{fp}%"))
            for k, c, ts in await cur.fetchall():
                notes.append(f"[{k} {str(ts)[:10]}] {c}")
            if notes:
                notes.insert(0, f"brain guardrail: recorded constraints/decisions mention {base}:")
        elif tool == "Bash" and RISKY.search(inp.get("command", "")):
            cur = await conn.execute(
                "SELECT kind, left(content, 260) FROM brain.memory_docs WHERE status <> 'rejected' AND (repo=%s OR bank='global') "
                "AND (content ILIKE '%%deploy%%' OR content ILIKE '%%release%%' OR content ILIKE '%%publish%%' OR content ILIKE '%%runbook%%' "
                "OR content ILIKE '%%never%%' OR kind='constraint') ORDER BY created_at DESC LIMIT 5", (repo,))
            rows = await cur.fetchall()
            cur = await conn.execute(
                "SELECT command, excerpt, last_seen FROM code.failures WHERE repo=%s ORDER BY last_seen DESC LIMIT 3", (repo,))
            fails = await cur.fetchall()
            notes.append("brain deploy-safety: this command is destructive or outward-facing. Confirm the user asked for "
                         "exactly this, check the working tree and tests first.")
            notes += [f"  [{k}] {c}" for k, c in rows]
            notes += [f"  recent failure ({str(ts)[:16]}): {cmd[:120]} → {(ex or '')[:160]}" for cmd, ex, ts in fails]
    return _ctx_out("PreToolUse", "\n".join(notes))


async def hook_post_tool(data: dict) -> Response:
    """Record evidence use (files read/edited) and failing commands; cheap inserts only."""
    tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
    resp = data.get("tool_response")
    cwd = data.get("cwd")
    try:
        repo = await repo_for_path(cwd)
        async with await aconnect() as conn:
            if tool in EDIT_TOOLS | {"Read"} and inp.get("file_path"):
                fp = inp["file_path"]
                root = cwd.rstrip("/") + "/" if cwd else ""
                rel = fp[len(root):] if root and fp.startswith(root) else fp
                start = inp.get("offset")
                end = (start or 1) + inp["limit"] if start and inp.get("limit") else None
                await conn.execute(
                    "INSERT INTO brain.evidence_use (session_id, item_id, action, path, start_line, end_line) VALUES (%s,%s,%s,%s,%s,%s)",
                    (data.get("session_id"), repo, "read" if tool == "Read" else "edit", rel, start, end))
            elif tool == "Bash" and repo and isinstance(resp, dict):
                out = f"{resp.get('stdout', '')}\n{resp.get('stderr', '')}"
                if re.search(r"\b\d+ failed\b|^FAILED |Traceback \(most recent call last\)", out, re.M):
                    tail = "\n".join(l for l in out.splitlines() if re.search(r"failed|FAILED|Error|^E ", l))[-600:]
                    sig = re.sub(r"\d+", "N", tail)[-300:]
                    await conn.execute(
                        """INSERT INTO code.failures (repo, signature, command, excerpt) VALUES (%s, md5(%s), %s, %s)
                           ON CONFLICT (repo, signature) DO UPDATE SET seen_count = code.failures.seen_count + 1,
                             last_seen = now(), command = EXCLUDED.command, excerpt = EXCLUDED.excerpt""",
                        (repo, sig, inp.get("command", "")[:500], tail))
    except Exception as e:
        log.debug("post_tool: %s", e)
    return Response(status_code=200)


async def hook_session_end(data: dict) -> Response:
    """Snapshot state; queue the transcript for provisional decision extraction (worker, async)."""
    cwd = data.get("cwd")
    repo = await repo_for_path(cwd)
    st = await asyncio.to_thread(extract_state, data.get("transcript_path", ""), cwd)
    async with await aconnect() as conn:
        if st:
            await conn.execute(
                "INSERT INTO brain.session_state (session_id, repo, cwd, trigger, state, text) VALUES (%s,%s,%s,'session-end',%s::jsonb,%s)",
                (data.get("session_id"), repo, cwd, json.dumps(st), render_state(st, "## brain: state at end of the last session")))
        await conn.execute("INSERT INTO brain.events (kind, scope, session_id, payload) VALUES ('session.ended', %s, %s, %s::jsonb)",
                           (repo, data.get("session_id"), json.dumps({"transcript_path": data.get("transcript_path"), "cwd": cwd})))
    return Response(status_code=200)


HOOKS = {"session-start": hook_session_start, "pre-compact": hook_pre_compact, "pre-tool": hook_pre_tool,
         "post-tool": hook_post_tool, "session-end": hook_session_end}


@mcp.custom_route("/hooks/{event}", methods=["POST"])
async def hooks(request: Request) -> Response:
    event = request.path_params["event"]
    fn = HOOKS.get(event)
    if fn is None:
        return Response(status_code=200)
    try:
        data = json.loads(await request.body() or b"{}")
        return await asyncio.wait_for(fn(data), timeout=4.0)
    except Exception as e:  # fail open, always
        log.warning("hook %s failed: %s", event, e)
        return Response(status_code=200)


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    return JSONResponse({"ok": True, "memory": await STATE["memory"].healthy() if "memory" in STATE else False})


def main() -> None:
    import uvicorn
    logging.basicConfig(level=os.getenv("BRAIN_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = mcp.streamable_http_app(host="127.0.0.1")
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("BRAIN_PORT", "7777")), log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
