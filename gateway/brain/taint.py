"""Provenance-based memory-poisoning defence (no classifiers: deterministic rules only).

A session is TAINTED once it has read untrusted content: web fetch/search, browser pages (the built-in
pane is exempt only while every page it opened was the user's own loopback dev server), external MCP
reads, or shell commands that pull remote content. Retains from tainted sessions are QUARANTINED: kept,
listed in review, but excluded from recall, session briefs, guardrail context and auto-promotion until
the user approves them. Separately, instruction-shaped text is FLAGGED at write time (a review signal).
Binding is tamper-proof: a PreToolUse hook on the retain tool records sha256(content) -> session_id from
Claude Code's own hook payload; the MCP retain call is matched by the same hash. A retain with no binding has
unknown provenance and is quarantined. The live hooks are not the whole record (see `transcript_taint`): every
memory derived from a session also scans the session's transcript files.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import mmap
import re
from pathlib import Path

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
    """The taint source label for a STATELESS tool use, or None when it reads only trusted content.
    Built-in browser-pane tools are stateful (trust depends on the page open): use `taint_step`."""
    if TRUSTED_MCP.search(tool_name or ""):
        return None
    if BROWSER_PANE.match(tool_name or ""):
        return tool_name          # no session state available: conservative
    if UNTRUSTED_TOOLS.search(tool_name or ""):
        return tool_name
    if tool_name == "Bash" and _remote_fetch(tool_input.get("command", "")):
        return "Bash:remote-fetch"
    return None


# ----------------------------------------------------------------- built-in browser pane: origin-aware
# The pane is how Claude previews the user's OWN dev servers (127.0.0.1:<port>); a page it serves is the
# repo's code, as trusted as reading the repo's files (the same reasoning as `curl 127.0.0.1` above).
# Rule: browser reads are trusted only while EVERY page the pane opened in this session was loopback and a
# navigation preceded the first read. Anything else (an external URL, an unresolvable preview, a tab
# switch, a read before any navigation) taints the session for good. Claude in Chrome (the user's real
# browser, arbitrary tabs and sign-ins) stays always-untrusted via UNTRUSTED_TOOLS.
# Residual risk, accepted: a link clicked inside a loopback page that navigates off-host is not seen.
BROWSER_PANE = re.compile(r"^mcp__Claude_Browser__(\w+)$")
BROWSER_NO_CONTENT = {"tabs_context", "tabs_close", "tabs_create", "resize_window", "preview_list", "preview_stop",
                      "preview_logs"}   # preview_logs = the user's dev server stdout


def loopback_url(url: str) -> bool:
    from urllib.parse import urlsplit
    if not url or url.startswith("file:"):
        return False
    host = (urlsplit(url if "://" in url else "http://" + url).hostname or "").lower()
    return bool(re.fullmatch(r"127(\.\d{1,3}){3}|localhost|[\w.-]+\.localhost|::1", host))


def _launch_config_url(cwd: str | None, name: str) -> tuple[str, str | None]:
    """Where a `preview_start{name}` goes, from the project's .claude/launch.json:
    ("url", <its url, else http://localhost:<port>>), ("none", None) when there is no launch.json or no
    such configuration (the tool fails and opens nothing), ("unknown", None) when the config can't be read
    or names neither a url nor a port."""
    import json
    from pathlib import Path
    for d in [Path(cwd), *Path(cwd).parents] if cwd else []:
        f = d / ".claude/launch.json"
        if f.is_file():
            try:
                configs = json.loads(f.read_text()).get("configurations", [])
            except (OSError, ValueError, AttributeError):
                return "unknown", None
            for c in configs if isinstance(configs, list) else []:
                if isinstance(c, dict) and c.get("name") == name:
                    url = c.get("url") or (f"http://localhost:{c['port']}" if c.get("port") else None)
                    return ("url", url) if url else ("unknown", None)
            return "none", None
    return "none", None


def _browser_action(state: dict, name: str, inp: dict, cwd: str | None) -> bool:
    """Apply one pane action to `state` ({"nav": bool, "external": bool}); True when it read page content
    while the session's pages are not all loopback."""
    if name in ("navigate", "preview_start"):
        url = inp.get("url")
        if name == "preview_start" and not url:
            kind, url = _launch_config_url(cwd, inp.get("name", ""))
            if kind == "none":
                return False         # no such dev-server config: the call fails and opens no page
        if url in ("back", "forward"):
            state["external"] = state["external"] or not state["nav"]
        else:
            state["nav"] = True
            state["external"] = state["external"] or not loopback_url(url or "")
        return False
    if name == "tabs_select":
        state["external"] = True     # a tab this session may not have opened
        return False
    if name in BROWSER_NO_CONTENT:
        return False
    return state["external"] or not state["nav"]


def taint_step(state: dict | None, tool_name: str, tool_input: dict, cwd: str | None = None) -> tuple[dict, str | None]:
    """Stateful taint over a session's tool uses, in order. Returns (state, label-or-None)."""
    state = dict(state or {"nav": False, "external": False})
    m = BROWSER_PANE.match(tool_name or "")
    if not m:
        return state, taint_source(tool_name, tool_input)
    name = m.group(1)
    if name == "browser_batch":
        tainted = False
        for a in tool_input.get("actions") or []:
            if isinstance(a, dict):
                tainted |= _browser_action(state, str(a.get("name", "")), a.get("input") or {}, cwd)
        return state, (tool_name if tainted else None)
    return state, (tool_name if _browser_action(state, name, tool_input, cwd) else None)


def instruction_flags(text: str) -> list[str]:
    return ["instruction-shaped"] if INSTRUCTION_SHAPED.search(text or "") else []


# ----------------------------------------------------------------- transcripts: the complete record
# The live hooks record taint as it happens, but they miss reads made before brain's hooks existed, while the
# gateway was down or restarting, and under an EARLIER session id: the desktop app can restart a session under
# a new id with the old conversation copied in (same record uuids, original timestamps), and session_taint is
# keyed by id. The transcript files are the complete record, so every memory derived from a session scans them.
CLAUDE_PROJECTS = Path.home() / ".claude/projects"
UNBOUND = "unbound (no session binding)"
COPY_SLACK = dt.timedelta(minutes=5)


def transcript_for(session_id: str | None) -> Path | None:
    """A session's main transcript, in whichever project folder Claude Code put it."""
    if not session_id or not re.fullmatch(r"[\w-]+", session_id):
        return None
    files = list(CLAUDE_PROJECTS.glob(f"*/{session_id}.jsonl"))
    return files[0] if len(files) == 1 else None


def _when(e: dict) -> dt.datetime | None:
    t = e.get("timestamp")
    try:
        return dt.datetime.fromisoformat(t.replace("Z", "+00:00")) if isinstance(t, str) else None
    except ValueError:
        return None


def _scan(path: Path, until: dt.datetime | None, found: set[str], suffix: str) -> tuple[str | None, dt.datetime | None, list[str]]:
    """Untrusted tool uses in ONE transcript file (records after `until` skipped) -> `found`. Returns the first
    record's uuid and time (to spot copied history) and the tools listed in `tools-used` records (what a
    compaction summary says was used before it)."""
    state = cwd = first = first_at = None
    listed: list[str] = []
    try:
        fh = open(path, errors="replace")
    except OSError:
        return None, None, listed
    with fh:
        for line in fh:
            want_first = first is None and '"uuid"' in line
            if not (want_first or '"tool_use"' in line or '"tools-used"' in line):
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(e, dict):
                continue
            if want_first and e.get("uuid"):
                first, first_at = str(e["uuid"]), _when(e)
            if e.get("type") == "tools-used":
                listed += [t for t in e.get("tools") or [] if isinstance(t, str)]
                continue
            at = _when(e)
            if until and at and at > until:
                continue
            cwd = e.get("cwd") or cwd
            content = (e.get("message") or {}).get("content")
            for b in content if isinstance(content, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    state, src = taint_step(state, str(b.get("name", "")), b.get("input") or {}, cwd)
                    if src:
                        found.add(src + suffix)
    return first, first_at, listed


def _contains(path: Path, needle: bytes) -> bool:
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return mm.find(needle) != -1
    except (OSError, ValueError):   # ValueError: an empty file can't be mapped
        return False


def _born(path: Path) -> dt.datetime | None:
    try:
        return dt.datetime.fromtimestamp(path.stat().st_birthtime, dt.UTC)
    except (OSError, AttributeError):
        return None


def _walk(path: Path, until: dt.datetime | None, found: set[str], seen: set[Path], suffix: str, depth: int) -> None:
    if path in seen or depth > 4:
        return
    seen.add(path)
    first, first_at, listed = _scan(path, until, found, suffix)
    sub = path.with_suffix("") / "subagents"   # a subagent's reads reach the conversation through its report
    for f in sorted(sub.glob("*.jsonl")) if sub.is_dir() else []:
        _scan(f, until, found, suffix)
    born = _born(path)
    if not (first and first_at and born and first_at < born - COPY_SLACK):
        return                                  # opens with its own records: no copied history
    # copied history: the earlier transcript(s) holding its first record, up to when this one was created
    needle = f'"uuid":"{first}"'.encode()
    cutoff = min(until, born) if until else born
    parents = [s for s in sorted(path.parent.glob("*.jsonl"))
               if s not in seen and (_born(s) or born) < born and _contains(s, needle)]
    for p in parents:
        _walk(p, cutoff, found, seen, f" (earlier session {p.stem[:8]})", depth + 1)
    if not parents:   # earlier transcript gone (Claude Code prunes old ones): judge the summary's tool list by name
        found.update(f"{src} (before a summary)" for src in {taint_source(t, {}) for t in listed} if src)


def transcript_taint(path: str | Path, until: dt.datetime | None = None) -> list[str]:
    """Untrusted sources a session's conversation drew on, from its transcript files, up to `until` (an aware
    datetime; None = everything): its own tool uses and its subagents' (same rules and order-dependent
    browser state as the live hooks), and, for a session that opens with history copied from an earlier one,
    that earlier session's reads before the copy."""
    found: set[str] = set()
    _walk(Path(path), until, found, set(), "", 0)
    return sorted(found)
