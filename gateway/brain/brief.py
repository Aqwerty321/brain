"""Session-start brief: the repo's standing rules and decisions as a compact INDEX, not truncated excerpts.

What a fresh session needs is to know every rule and decision exists (and its gist), so it can recall/doc_read
the detail when it touches that area. A 220-char prefix of each memory showed one invariant of ten, cut
mid-word, and 8 rule sections crowded out every ADR. Here:
  repo rules (backfill:rules)  -> one line per section: each rule's lead sentence, " · "-joined
  checks (code block)          -> the bare commands
  ADR decisions (backfill:adr) -> one line: "0013 Rig visuals and placement (2026-11-20) · …", newest first
  anything else retained       -> its first sentence(s), short
under a fixed character budget (the brief is paid for in every session's context).
"""
from __future__ import annotations

import re

BUDGET_RULES = 1800
BUDGET_ADRS = 900
BUDGET_OTHER = 900
LEAD_CHARS = 110
PRIORITY = [re.compile(p, re.I) for p in (r"invariant|constraint|must|never|rule", r"check|commit|branch|release|security",
                                           r"test|convention|style")]
FIRST_SENTENCE = re.compile(r"^(.+?[.!?])(?:\s|$)")
ADR_HEAD = re.compile(r"^(?:ADR[ -]?)?0*(\d+)\s*[—:-]+\s*(.+?)\s*\((?:[^()]*)\)\s*(?:\[STATUS:\s*([^\]]*)\])?", re.I)
DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
SESSION_START_RECORD = re.compile(rb'"hookEvent":\s*"SessionStart"')


def brief_seen(transcript_path: str | None, repo: str) -> bool:
    """Does this session's transcript record a SessionStart hook that carried brain's brief for `repo`?
    (The PreToolUse fallback uses it to skip sessions that got the brief before brain tracked delivery.)"""
    if not transcript_path:
        return False
    mark = f"brain: repo `{repo}`".encode()
    try:
        with open(transcript_path, "rb") as f:
            return any(mark in line and SESSION_START_RECORD.search(line) for line in f)
    except OSError:
        return False


def _lead(item: str) -> str:
    """First sentence of a rule, else its first LEAD_CHARS chars at a word boundary."""
    item = MD_LINK.sub(r"\1", item.strip())
    m = FIRST_SENTENCE.match(item)
    s = m.group(1) if m and len(m.group(1)) >= 12 else item
    if len(s) > LEAD_CHARS:
        s = s[:LEAD_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s


def rules_line(content: str) -> tuple[str, str]:
    """(section title, compact line) for a `Repo rules from FILE › Title:` memory."""
    head, _, body = content.partition("\n")
    title = head.split("›", 1)[-1].rstrip(":").strip()
    parts: list[str] = []
    in_code = False
    for line in body.splitlines():
        s = line.strip()
        if s.startswith(("```", "~~~")):
            in_code = not in_code
            continue
        if in_code:
            cmd = s.split("#", 1)[0].strip()
            if cmd:
                parts.append(f"`{cmd}`")
        elif s.startswith("- "):
            parts.append(_lead(s[2:]))
    return title, f"{title}: " + " · ".join(parts)


def adr_entry(content: str) -> tuple[str, str]:
    """(sort key, "0013 Title (date)") from a backfilled ADR decision's first line. ADR numbers are
    assigned in order, so the number is the sort key (a status line may carry no date)."""
    first = content.split("\n", 1)[0]
    m = ADR_HEAD.match(first)
    if not m:
        return "", _lead(first)
    num, title, status = m.group(1), m.group(2), m.group(3) or ""
    d = DATE.search(status)
    return num.zfill(6), f"{num.zfill(4)} {title}" + (f" ({d.group(1)})" if d else "")


def _fit(lines: list[str], budget: int) -> tuple[list[str], int]:
    out, used = [], 0
    for ln in lines:
        if used + len(ln) > budget:
            break
        out.append(ln)
        used += len(ln) + 1
    return out, len(lines) - len(out)


def render(rows: list[tuple[str, str, str]]) -> str:
    """rows: (kind, source, content) of live (approved/provisional) decision/constraint memories, newest first."""
    rules, adrs, other = [], [], []
    for kind, source, content in rows:
        if (source or "").startswith("backfill:rules:"):
            rules.append(rules_line(content))
        elif (source or "").startswith("backfill:adr:"):
            adrs.append(adr_entry(content))
        else:
            flat = " ".join(content.split())
            other.append(f"[{kind}] " + (flat if len(flat) <= 240 else flat[:240].rsplit(" ", 1)[0] + "…"))
    out: list[str] = []
    if rules:
        def prio(t: str) -> int:
            return next((i for i, p in enumerate(PRIORITY) if p.search(t)), len(PRIORITY))
        lines = [f"  - {line}" for _, line in sorted(rules, key=lambda r: prio(r[0]))]
        lines = [ln if len(ln) <= 420 else ln[:420].rsplit(" · ", 1)[0] + " · …" for ln in lines]
        kept, dropped = _fit(lines, BUDGET_RULES)
        out.append("Repo rules (lead of each; recall(…) or doc_read for the full text):\n" + "\n".join(kept)
                   + (f"\n  (+{dropped} more rule sections in memory)" if dropped else ""))
    if adrs:
        entries = [e for _, e in sorted(adrs, reverse=True)]
        line, n = "", 0
        for e in entries:
            if len(line) + len(e) + 3 > BUDGET_ADRS:
                break
            line, n = (line + " · " if line else "") + e, n + 1
        out.append("Decisions (ADRs, newest first): " + line + (f" · (+{len(entries) - n} older)" if n < len(entries) else ""))
    if other:
        kept, dropped = _fit([f"  - {o}" for o in other], BUDGET_OTHER)
        out.append("Retained decisions/constraints:\n" + "\n".join(kept) + (f"\n  (+{dropped} more)" if dropped else ""))
    return "\n".join(out)
