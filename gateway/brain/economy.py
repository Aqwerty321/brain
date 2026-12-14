"""Context economy: notes that keep agents, and fan-outs of subagents, from pulling the same code into context again
and again (2026-12-13).

Why: one stratakinesis session ran 196 subagents through workflows. They made 13,485 tool calls that returned 113M
characters: 10,796 Bash calls (grep / head / sed loops), 3,341 re-reads within one agent, session.py read by 79
agents, AGENTS.md by 51. Brain was called about a dozen times. Instructions alone hadn't changed that, so the hooks
now say it at the moment it happens, to the context doing it:

  SubagentStart        every subagent (workflow agents included) starts with the economy brief and the files its
                       siblings already read
  PreToolUse Read/Bash a re-read of an unchanged range in the same context; a whole large file; a file other agents
                       of this session already read; a run of searches without a brain call
  PreToolUse Agent/... the orchestrator, before it spawns: fan-out rules and this session's totals so far
  PostToolUse          records reads and tool-output volume per context (brain.read_log, brain.agent_volume)

Everything is advisory (additionalContext), never a block: Claude Code may clear old tool results, so a re-read can
be legitimate. Each note fires once per context and file (anti-nag); compaction resets the context's read log.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

REREAD_WINDOW = "90 minutes"
SIBLING_WINDOW = "3 hours"
LARGE_FILE_LINES = 400          # a whole read above this gets the outline/symbol suggestion
SIBLINGS_NOTE_AT = 2            # other agents of the session that already read the file
SEARCH_NUDGE_AT = 6             # repo searches in one context with no brain call yet
FANOUT_AGENTS = 8               # session totals that make the orchestrator note show its numbers
FANOUT_CHARS = 1_500_000
SPAWN_TOOLS = ("Agent", "Task", "Workflow")
BRIEF_SCOPE_FLAG = 0.5             # P(scoped) below this gets the open-ended-brief note

SUBAGENT_BRIEF = """brain context economy (this subagent shares the user's plan limit with every other agent of this session):
- Ask brain before reading: `code_context("Name")` returns one definition with its exact span, callers and tests;
  `code_context("what calls X")`, `code_context("outline of path/to/file.py")` (symbols with line ranges),
  `code_context("what breaks if I change X")`; `recall("topic", repo=...)` for decisions and rules.
- Read line ranges (Read offset/limit, `sed -n 'A,Bp'`), not whole files; never re-read a range you already have.
- Your instructions (CLAUDE.md) are already in your context: don't open them again. Re-open the repo's AGENTS.md
  only when your task needs a command or convention you don't already have.
- Report compactly: findings with `path:line` and the evidence, not file contents, so nobody has to re-read them."""

ORCHESTRATOR_RULES = """brain context economy, before spawning agents (subagents bill the same plan; each starts with an empty context):
- Put what you already know in the prompt: exact paths, line ranges, symbol names, prior findings. A subagent told
  "look at session.py:120-180, Session.restore" reads 60 lines; one told "investigate restore" reads the repo.
- Don't fan out several agents over the same files; give each a disjoint area, or let one reader report to the rest.
- Ask for compact reports (`path:line` + conclusion), not pasted code, and reuse them instead of re-reading.
- Prefer brain (code_context / recall) over an Explore agent for lookups a few calls answer."""


_PATH_LINE = re.compile(r"[\w./-]+\.\w{1,5}:\d+(?:-\d+)?")
_EXT = "py|ts|tsx|js|jsx|c|cc|cpp|h|hpp|rs|go|java|rb|swift|kt|md|json|toml|yaml|yml|sql|sh"
_PATH = re.compile(rf"(?<![\w/])(?:[\w.-]+/)*[\w-]+\.(?:{_EXT})\b")
_SYMBOL = re.compile(r"`[^`\n]{2,80}`|\b[A-Z][a-z0-9]+[A-Z]\w*(?:\.\w+)?\b|\b\w+\.\w+\(\)|\b[a-z]+_[a-z_]+\(\)")
_OPEN = re.compile(r"\b(investigate|explore|survey|audit|look (?:around|through|into)|find (?:all|every|out)|review the "
                   r"(?:code|repo|codebase)|understand (?:how|the)|map (?:the|out)|go through|thorough(?:ly)?)\b", re.I)


def brief_anchors(prompt: str) -> float:
    """Concrete anchors in a subagent brief: path:line ranges weigh 2, file paths 1, symbols 0.5 (each counted once)."""
    lines = set(_PATH_LINE.findall(prompt))
    paths = set(_PATH.findall(prompt)) - {pl.split(":")[0] for pl in lines}
    syms = set(_SYMBOL.findall(prompt))
    return 2 * len(lines) + len(paths) + 0.5 * min(len(syms), 12)


def brief_scope_heuristic(prompt: str) -> float:
    """P(scoped) from anchors, lowered by open-ended verbs (investigate, survey, audit, ...)."""
    import math
    z = 0.6 * brief_anchors(prompt) - 1.0 - 0.8 * len(_OPEN.findall(prompt))
    return 1 / (1 + math.exp(-z))


def read_targets(tool: str, inp: dict, cwd: str | None) -> list[tuple[str, int | None, int | None, bool]]:
    """[(absolute path, start, end, whole_file)] a Read or a viewing Bash command will show. head/tail show a part
    whose length the parser doesn't know: kept as a partial read with no range (never "whole", never a re-read)."""
    if tool == "Read" and inp.get("file_path"):
        off, lim = inp.get("offset"), inp.get("limit")
        start = int(off) if off else None
        end = (int(off or 1) + int(lim) - 1) if lim else None
        return [(os.path.abspath(inp["file_path"]), start, end, not off and not lim)]
    if tool == "Bash" and cwd:
        from .shellcmd import viewed_ranges
        cmd = inp.get("command", "")
        # `sed -n 'A,Bp' f | grep x` shows only what the filter lets through: a partial read, never "already seen"
        piped = bool(re.search(r"(?<!\|)\|(?!\|)", cmd))
        out = []
        for p, s, e, reader in viewed_ranges(cmd, cwd):
            whole = reader in ("cat", "bat", "less", "more", "nl") and not piped
            out.append((p, s, e, whole) if reader not in ("head", "tail") and not piped else (p, -1, -1, False))
        return out
    return []


def covers(prev: tuple[int | None, int | None], cur: tuple[int | None, int | None]) -> bool:
    """Does an earlier read (start, end) contain the lines of this one? None = file start / file end; (-1, -1) is a
    head/tail of unknown length, which covers nothing and is covered by nothing."""
    if -1 in (prev[0], cur[0]):
        return False
    ps, pe = prev[0] or 1, prev[1] if prev[1] is not None else float("inf")
    cs, ce = cur[0] or 1, cur[1] if cur[1] is not None else float("inf")
    return ps <= cs and ce <= pe


def line_count(path: str) -> int:
    try:
        if os.path.getsize(path) > 8_000_000:
            return 10**6
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _mtime(path: str) -> float | None:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _rng(s: int | None, e: int | None) -> str:
    if s == -1:
        return " (head/tail)"
    if s is None and e is None:
        return ""
    return f":{s or 1}-{e if e is not None else 'end'}"


async def _once(conn, key: str, interval: str) -> bool:
    cur = await conn.execute("SELECT updated_at > now() - %s::interval FROM brain.kv WHERE k=%s", (interval, key))
    row = await cur.fetchone()
    if row and row[0]:
        return False
    await conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, '{}'::jsonb) ON CONFLICT (k) DO UPDATE SET updated_at=now()",
                       (key,))
    return True


async def read_notes(conn, sid: str, aid: str, root: str, targets) -> list[str]:
    """Notes for files about to be read inside the repo at `root`: re-read, whole large file, sibling reads."""
    notes: list[str] = []
    for path, s, e, whole in targets[:3]:
        if not path.startswith(root) or not os.path.isfile(path):
            continue
        rel = path[len(root):]
        mt = _mtime(path)
        cur = await conn.execute(
            "SELECT start_line, end_line, mtime, ts FROM brain.read_log WHERE session_id=%s AND agent_id=%s AND path=%s "
            "AND ts > now() - %s::interval ORDER BY ts DESC LIMIT 50", (sid, aid, path, REREAD_WINDOW))
        prior = [r for r in await cur.fetchall() if r[2] == mt and covers((r[0], r[1]), (s, e))]
        if prior:
            await conn.execute("UPDATE brain.agent_volume SET rereads = rereads + 1, updated = now() "
                               "WHERE session_id=%s AND agent_id=%s", (sid, aid))
            if await _once(conn, f"econ.reread.{sid}.{aid}.{path}", "15 minutes"):
                notes.append(f"brain context economy: you already read {rel}{_rng(s, e)} at {prior[0][3]:%H:%M} in this "
                             f"context ({len(prior)}x) and the file hasn't changed since. Use what you have; if that output "
                             f"left your context, re-read only the lines you need.")
            continue
        if whole:
            n = line_count(path)
            if n > LARGE_FILE_LINES and path.endswith((".py", ".ts", ".tsx", ".js", ".c", ".cc", ".cpp", ".h", ".hpp",
                                                         ".rs", ".go", ".java", ".rb", ".swift", ".kt", ".md")) \
                    and await _once(conn, f"econ.large.{sid}.{aid}.{path}", "6 hours"):
                notes.append(f"brain context economy: {rel} is {n:,} lines. `code_context(\"outline of {rel}\")` lists its "
                             f"symbols with line ranges and `code_context(\"Name\")` returns one body; then Read just that "
                             f"range (offset/limit).")
        cur = await conn.execute(
            "SELECT count(DISTINCT agent_id) FROM brain.read_log WHERE session_id=%s AND path=%s AND agent_id<>%s "
            "AND ts > now() - %s::interval", (sid, path, aid, SIBLING_WINDOW))
        others = (await cur.fetchone())[0]
        if others >= SIBLINGS_NOTE_AT and await _once(conn, f"econ.sib.{sid}.{aid}.{path}", "6 hours"):
            notes.append(f"brain context economy: {others} other agents of this session already read {rel}. If you need "
                         f"one symbol from it, `code_context(\"Name\")` returns just that span.")
    return notes[:2]


async def search_note(conn, sid: str, aid: str) -> str | None:
    """Count a repo search for this context; after SEARCH_NUDGE_AT with no brain call, say once what brain answers."""
    cur = await conn.execute(
        "INSERT INTO brain.agent_volume (session_id, agent_id, searches) VALUES (%s,%s,1) ON CONFLICT (session_id, agent_id) "
        "DO UPDATE SET searches = agent_volume.searches + 1, updated = now() RETURNING searches, brain_calls", (sid, aid))
    searches, brain_calls = await cur.fetchone()
    if searches >= SEARCH_NUDGE_AT and brain_calls == 0 and await _once(conn, f"econ.search.{sid}.{aid}", "2 hours"):
        return (f"brain context economy: {searches} text searches in this context and no brain call yet. "
                f"`code_context(\"Name\")`, `code_context(\"what calls X\")`, `code_context(\"outline of path\")` and "
                f"`code_context(\"<plain question>\")` answer from the index with exact spans, without reading files.")
    return None


async def note_brain_call(conn, sid: str, aid: str) -> None:
    await conn.execute(
        "INSERT INTO brain.agent_volume (session_id, agent_id, brain_calls) VALUES (%s,%s,1) ON CONFLICT (session_id, agent_id) "
        "DO UPDATE SET brain_calls = agent_volume.brain_calls + 1, updated = now()", (sid, aid))


async def session_totals(conn, sid: str) -> tuple[int, int, list[tuple[str, int]]]:
    """(subagents, characters of tool output across subagents, [(file, agents that read it)] most shared first)."""
    cur = await conn.execute("SELECT count(*) FILTER (WHERE agent_id<>''), coalesce(sum(result_chars) FILTER (WHERE agent_id<>''), 0) "
                             "FROM brain.agent_volume WHERE session_id=%s", (sid,))
    agents, chars = await cur.fetchone()
    cur = await conn.execute(
        "SELECT path, count(DISTINCT agent_id) n FROM brain.read_log WHERE session_id=%s AND ts > now() - %s::interval "
        "GROUP BY path HAVING count(DISTINCT agent_id) >= 2 ORDER BY n DESC LIMIT 5", (sid, SIBLING_WINDOW))
    return int(agents), int(chars), [(p, n) for p, n in await cur.fetchall()]


def _short(path: str, root: str | None) -> str:
    return path[len(root):] if root and path.startswith(root) else os.path.basename(path)


def _brief_scorer() -> str:
    """Off by default: on 247 real subagent briefs neither scorer predicted the expensive agents (AUROC heuristic 0.32,
    System 1 0.35, both below chance: detailed briefs are the big tasks). EVAL.md 2026-12-14."""
    try:
        return json.loads((Path.home() / "brain/config/brain.json").read_text()).get("brief_scope_scorer", "off")
    except Exception:
        return "off"


async def brief_scope(prompt: str) -> float | None:
    """P(scoped) for a subagent brief by the configured scorer (config/brain.json brief_scope_scorer: heuristic |
    system1 | off); System 1 falls back to the heuristic when it is slow or down."""
    scorer = _brief_scorer()
    if scorer == "off" or not prompt.strip():
        return None
    if scorer == "system1":
        try:
            import asyncio
            from .system1.engine import get_engine
            res = await asyncio.wait_for(get_engine().apredict(prompt[:6000], task_type="brief_scope"), timeout=2.5)
            p = ((res.get("scores") or {}).get("scoped") or {}).get("true")
            if p is not None and res.get("model") != "heuristic-fallback":
                return float(p)
        except Exception:
            pass
    return brief_scope_heuristic(prompt)


async def spawn_note(conn, sid: str, root: str | None, prompt: str = "") -> str | None:
    """For the context about to spawn agents: the rules once an hour; an open-ended brief; this session's totals once
    they are large."""
    parts = []
    scope = await brief_scope(prompt) if prompt else None
    if scope is not None and scope < BRIEF_SCOPE_FLAG:
        parts.append(f"brain context economy: this brief names no files, line ranges or symbols to start from "
                     f"(scope {scope:.2f}); an agent briefed like this explores the repo. Add the paths, ranges, symbols "
                     f"or findings you already have, or answer it yourself with code_context.")
    if await _once(conn, f"econ.spawn.{sid}", "1 hour"):
        parts.append(ORCHESTRATOR_RULES)
    agents, chars, hot = await session_totals(conn, sid)
    if (agents >= FANOUT_AGENTS or chars >= FANOUT_CHARS) and await _once(conn, f"econ.totals.{sid}", "15 minutes"):
        shared = ", ".join(f"{_short(p, root)} ({n} agents)" for p, n in hot)
        parts.append(f"brain context economy, this session so far: {agents} subagents, {chars:,} characters "
                     f"(~{chars // 4:,} tokens) of tool output pulled into their contexts"
                     + (f"; files read by several agents: {shared}" if shared else "") + ".")
    return "\n".join(parts) or None


async def subagent_brief(conn, sid: str, aid: str, agent_type: str | None, repo: str | None, root: str | None,
                         test_cmd: str | None) -> str:
    await conn.execute(
        "INSERT INTO brain.agent_volume (session_id, agent_id, agent_type) VALUES (%s,%s,%s) ON CONFLICT (session_id, agent_id) "
        "DO UPDATE SET agent_type = EXCLUDED.agent_type, updated = now()", (sid, aid, agent_type))
    lines = [SUBAGENT_BRIEF]
    if repo:
        lines.append(f"- Repo: `{repo}` (pass repo='{repo}')" + (f"; tests: `{test_cmd}`" if test_cmd else "") + ".")
    _, _, hot = await session_totals(conn, sid)
    if hot:
        lines.append("- Already read by other agents of this session (ask code_context for the part you need): "
                     + ", ".join(f"{_short(p, root)} ({n})" for p, n in hot) + ".")
    return "\n".join(lines)


async def record(conn, sid: str, aid: str, targets, result_chars: int) -> None:
    """PostToolUse: the reads this call made (with the file's mtime, for re-read detection) and its output volume."""
    for path, s, e, _whole in targets[:5]:
        if os.path.isfile(path):
            await conn.execute(
                "INSERT INTO brain.read_log (session_id, agent_id, path, start_line, end_line, mtime, chars) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (sid, aid, path, s, e, _mtime(path), result_chars // max(1, len(targets))))
    await conn.execute(
        "INSERT INTO brain.agent_volume (session_id, agent_id, calls, result_chars) VALUES (%s,%s,1,%s) "
        "ON CONFLICT (session_id, agent_id) DO UPDATE SET calls = agent_volume.calls + 1, "
        "result_chars = agent_volume.result_chars + EXCLUDED.result_chars, updated = now()", (sid, aid, result_chars))


async def reset_context(conn, sid: str, aid: str) -> None:
    """Compaction: earlier reads left this context, so re-reading them is fair again."""
    await conn.execute("DELETE FROM brain.read_log WHERE session_id=%s AND agent_id=%s", (sid, aid))
