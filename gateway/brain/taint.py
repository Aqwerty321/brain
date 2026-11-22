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
FETCH_CMD = re.compile(r"\b(curl|wget|http|https|httpie|xh|aria2c)\b", re.I)
ALWAYS_REMOTE = re.compile(r"\bgh\s+(issue|pr|api|release|run|gist|search|repo\s+view)\b|\bgit\s+clone\b|\bnpx\b|\buvx\b", re.I)
HOSTS = re.compile(r"(?:https?://)?(?:\[[0-9a-f:]+\]|[a-z0-9.-]+\.[a-z]{2,}|\d{1,3}(?:\.\d{1,3}){3}|localhost)(?::\d+)?", re.I)
LOOPBACK = re.compile(r"^(?:https?://)?(?:127\.\d+\.\d+\.\d+|localhost|\[::1\]|::1)(?::\d+)?$", re.I)


def _remote_fetch(cmd: str) -> bool:
    """Remote content enters the session: gh/git clone/npx/uvx, or an HTTP client aimed at a non-loopback host.
    `curl 127.0.0.1:7777/health` is local plumbing, not untrusted content."""
    if ALWAYS_REMOTE.search(cmd):
        return True
    if not FETCH_CMD.search(cmd):
        return False
    hosts = [h for h in HOSTS.findall(cmd) if "." in h or "localhost" in h.lower() or h.startswith("[")]
    urls = [h for h in hosts if re.match(r"https?://", h, re.I) or re.search(r":\d+$", h) or LOOPBACK.match(h)]
    if not urls:  # an HTTP client with no recognisable target: be conservative
        return True
    return any(not LOOPBACK.match(u) for u in urls)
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
