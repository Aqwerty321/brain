"""Deterministic working-state extraction from a Claude Code transcript (JSONL), no LLM.

Used by PreCompact / SessionEnd hooks: what was asked, the latest plan, files edited/read (with line
ranges), commands that failed, and the last thing the assistant said. Bounded: reads at most the
last ~4 MB of the file."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

MAX_BYTES = 4_000_000
TEST_FAIL = re.compile(r"\b\d+ failed\b|^FAILED |^E\s{3}", re.M)
NOT_A_PROMPT = re.compile(
    r"^(Another Claude session sent a message|\[Image:|<|This session is being continued|\[SYSTEM NOTIFICATION"
    r"|Base directory for this skill|\[Request interrupted|Caveat: The messages below|\[Pasted text|The user sent a new message while you were working"
    r"|# \S+\n\nBase directory|Stop hook feedback|PreToolUse:|PostToolUse:)")


def _tail_lines(path: Path) -> list[str]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > MAX_BYTES:
            f.seek(size - MAX_BYTES)
            f.readline()
        return f.read().decode("utf-8", errors="replace").splitlines()


def extract_state(transcript_path: str, cwd: str | None = None) -> dict:
    p = Path(transcript_path)
    if not p.exists():
        return {}
    prompts: list[str] = []
    plan: list[dict] = []
    edited: dict[str, int] = {}
    read: dict[str, str] = {}
    failing: list[str] = []
    last_assistant = ""
    tool_cmd: dict[str, str] = {}
    root = (cwd.rstrip("/") + "/") if cwd else ""
    rel = lambda fp: fp[len(root):] if root and fp.startswith(root) else fp  # noqa: E731
    for line in _tail_lines(p):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = e.get("message") or {}
        c = m.get("content")
        if e.get("type") == "user":
            if isinstance(c, str) and c.strip() and not NOT_A_PROMPT.match(c.strip()):
                prompts.append(c.strip())
            elif isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text" and b.get("text", "").strip() and not NOT_A_PROMPT.match(b["text"].strip()):
                        prompts.append(b["text"].strip())
                    if b.get("type") == "tool_result" and b.get("is_error") is not None:
                        cmd = tool_cmd.get(b.get("tool_use_id", ""))
                        text = b.get("content") if isinstance(b.get("content"), str) else json.dumps(b.get("content"))[:4000]
                        if cmd and (b.get("is_error") is True or TEST_FAIL.search(text or "")):
                            failing.append(f"{cmd[:160]}  →  {(text or '').strip().splitlines()[-1][:200] if text else ''}")
        elif e.get("type") == "assistant" and isinstance(c, list):
            for b in c:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip():
                    last_assistant = b["text"].strip()
                if b.get("type") != "tool_use":
                    continue
                name, inp = b.get("name", ""), b.get("input") or {}
                if name in ("Edit", "Write", "MultiEdit", "NotebookEdit") and inp.get("file_path"):
                    f = rel(inp["file_path"])
                    edited[f] = edited.get(f, 0) + 1
                elif name == "Read" and inp.get("file_path"):
                    off = inp.get("offset")
                    lim = inp.get("limit")
                    read[rel(inp["file_path"])] = f"{off}-{(off or 1) + lim}" if off and lim else ""
                elif name == "Bash" and inp.get("command"):
                    tool_cmd[b.get("id", "")] = inp["command"]
                elif name in ("TodoWrite", "mcp__ccd_turn__update_plan") and isinstance(inp.get("items") or inp.get("todos"), list):
                    plan = [{"content": t.get("content", ""), "status": t.get("status", "")} for t in (inp.get("items") or inp.get("todos"))]
    return {
        "goal": prompts[0][:600] if prompts else "",
        "prompts": [q[:400] for q in prompts[-6:]],
        "plan": plan,
        "files_edited": sorted(edited, key=lambda f: -edited[f])[:25],
        "files_read": list(read)[-25:],
        "failing": failing[-8:],
        "last_assistant": last_assistant[-1500:],
    }


def render_state(state: dict, header: str) -> str:
    if not state:
        return ""
    out = [header]
    if state.get("prompts"):
        out.append("Recent requests (oldest→newest):")
        out += [f"  - {q.replace(chr(10), ' ')[:300]}" for q in state["prompts"]]
    if state.get("plan"):
        out.append("Plan:")
        out += [f"  [{t['status'] or ' '}] {t['content']}" for t in state["plan"]]
    if state.get("files_edited"):
        out.append("Files edited: " + ", ".join(state["files_edited"][:15]))
    if state.get("files_read"):
        out.append("Files read (recent): " + ", ".join(state["files_read"][-12:]))
    if state.get("failing"):
        out.append("Recently failing commands:")
        out += [f"  - {f}" for f in state["failing"][-5:]]
    if state.get("last_assistant"):
        out.append("Last assistant message (tail): " + state["last_assistant"][-600:].replace("\n", " "))
    return "\n".join(out)


def condense(transcript_path: str, max_chars: int = 7000) -> str:
    """Conversation-only condensate of a session for provisional decision extraction: the user's
    requests and the assistant's prose (no tool calls/results, no system/agent notifications).
    Newest material is kept when over budget. Callers must redact before storing."""
    p = Path(transcript_path)
    if not p.exists():
        return ""
    turns: list[str] = []
    for line in _tail_lines(p):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = e.get("message") or {}
        c = m.get("content")
        if e.get("type") == "user":
            texts = [c] if isinstance(c, str) else [b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text"]
            for t in texts:
                t = (t or "").strip()
                if t and not NOT_A_PROMPT.match(t):
                    turns.append(f"USER: {t[:1500]}")
        elif e.get("type") == "assistant" and isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text", "").strip():
                    turns.append(f"ASSISTANT: {b['text'].strip()[:2000]}")
    out, size = [], 0
    for t in reversed(turns):
        if size + len(t) > max_chars:
            break
        out.append(t)
        size += len(t) + 1
    return "\n".join(reversed(out))
