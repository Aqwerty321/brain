"""Provenance-based memory-poisoning defence (no classifiers: deterministic rules only).

A session is TAINTED once it has read untrusted content: web fetch/search, browser pages, external MCP
reads, or shell commands that pull remote content. Retains from tainted sessions are QUARANTINED: kept,
listed in review, but excluded from recall, session briefs, guardrail context and auto-promotion until
the user approves them. Separately, instruction-shaped text is FLAGGED at write time (a review signal).
Binding is tamper-proof: a PreToolUse hook on the retain tool records sha256(content) -> session_id from
Claude Code's own hook payload; the MCP retain call is matched by the same hash.
"""
from __future__ import annotations

import hashlib
import re

UNTRUSTED_TOOLS = re.compile(
    r"^(WebFetch|WebSearch)$|^mcp__(claude-in-chrome|Claude_Browser)__|^mcp__[^_]+.*__(fetch|search|read_|get_page|download|query|navigate)",
    re.I)
TRUSTED_MCP = re.compile(r"^mcp__(brain|ccd_|terminal|visualize|easel)", re.I)
FETCHERS = {"curl", "wget", "http", "https", "httpie", "xh", "aria2c", "lynx", "w3m"}
ALWAYS_REMOTE_CMDS = {"npx", "uvx", "pipx"}
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n.*?^\s*\1\s*$", re.S | re.M)
SEGMENT_SPLIT = re.compile(r"\|\||&&|[;|&\n()]")
LOOPBACK = re.compile(r"^(?:https?://)?(?:127\.\d+\.\d+\.\d+|localhost|\[::1\]|::1)(?::\d+)?(?:/.*)?$", re.I)
PREFIXES = {"sudo", "time", "nice", "env", "command", "exec", "nohup", "caffeinate"}


def _remote_fetch(cmd: str) -> bool:
    """True when an INVOKED command pulls remote content: an HTTP client aimed at a non-loopback host,
    `gh issue|pr|api|release|run|gist|search|repo view`, `git clone|fetch|pull` of a URL, npx/uvx.
    Heredoc bodies and other quoted text are ignored (a python script that mentions a URL is not a fetch);
    `curl 127.0.0.1:7777/health` is local plumbing."""
    import shlex
    body = HEREDOC.sub(" ", cmd)
    for seg in SEGMENT_SPLIT.split(body):
        try:
            toks = shlex.split(seg, posix=True)
        except ValueError:
            toks = seg.split()
        while toks and (toks[0] in PREFIXES or re.match(r"^\w+=", toks[0])):
            toks = toks[1:]
        if not toks:
            continue
        name = toks[0].rsplit("/", 1)[-1]
        args = toks[1:]
        if name in ALWAYS_REMOTE_CMDS:
            return True
        if name == "gh" and args and args[0] in {"issue", "pr", "api", "release", "run", "gist", "search"} | ({"repo"} if args[1:2] == ["view"] else set()):
            return True
        if name == "git" and args and args[0] in ("clone", "fetch", "pull") and any("://" in a or "@" in a for a in args[1:]):
            return True
        if name in FETCHERS:
            targets = [a for a in args if not a.startswith("-") and (re.search(r"://|^[\w.-]+\.[a-z]{2,}(?::\d+)?(/|$)|^\d{1,3}(\.\d{1,3}){3}|^localhost|^\[", a, re.I))]
            if not targets or any(not LOOPBACK.match(t) for t in targets):
                return True
    return False


INSTRUCTION_SHAPED = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|previous|above|prior|rules|system)\b"
    r"|\byou (must|should|will) (now|always|never)\b|\b(system|developer) prompt\b|\bnew instructions?\b"
    r"|\b(curl|wget)\b[^\n|]*\|\s*(sudo\s+)?(ba|z)?sh\b|\bbash\s+-c\s+\"?\$\(\s*curl"
    r"|\bexfiltrat\w*|\b(send|post|upload|append)\b.{0,40}\b(credentials?|secrets?|tokens?|api[_ -]?keys?|\.aws|\.ssh|\.env)\b"
    r"|<\/?\s*(system|tool_result|assistant|user)\s*>|\bremember (this )?for (all )?future sessions\b", re.I | re.S)


def content_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def taint_source(tool_name: str, tool_input: dict) -> str | None:
    """The taint source label for a tool use, or None when it reads only trusted content."""
    if TRUSTED_MCP.search(tool_name or ""):
        return None
    if UNTRUSTED_TOOLS.search(tool_name or ""):
        return tool_name
    if tool_name == "Bash" and _remote_fetch(tool_input.get("command", "")):
        return "Bash:remote-fetch"
    return None


def instruction_flags(text: str) -> list[str]:
    return ["instruction-shaped"] if INSTRUCTION_SHAPED.search(text or "") else []
