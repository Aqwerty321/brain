"""Secret redaction on the retain path: never store credentials in memory.

Returns the redacted text plus the kinds found; callers refuse to store when the content is
mostly secrets. Patterns cover common provider token formats, private keys, JWTs, credentialed
URLs and KEY=VALUE assignments with secret-ish names."""
from __future__ import annotations

import re

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----")),
    ("aws_key", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("stripe_key", re.compile(r"\b(sk|rk)_(live|test)_[A-Za-z0-9]{16,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    ("url_credentials", re.compile(r"\b([a-z][a-z0-9+.\-]*://)[^\s:/@]+:[^\s@/]{3,}@", re.I)),
    ("assignment", re.compile(
        r"(?i)\b([A-Z0-9_]*(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CLIENT_?SECRET|AUTH)[A-Z0-9_]*)"
        r"(\s*[:=]\s*)(['\"]?)([^\s'\"]{8,})(\4)")),
]


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for kind, pat in PATTERNS:
        def sub(m: re.Match, kind=kind) -> str:
            found.append(kind)
            if kind == "assignment":
                return f"{m.group(1)}{m.group(3)}{m.group(4)}[REDACTED]{m.group(6)}"
            if kind == "url_credentials":
                return f"{m.group(1)}[REDACTED]@"
            return f"[REDACTED:{kind}]"
        text = pat.sub(sub, text)
    return text, sorted(set(found))


def mostly_secret(original: str, redacted: str) -> bool:
    """True when redaction removed most of the substance (store nothing then)."""
    core = re.sub(r"\[REDACTED(:[a-z_]+)?\]", "", redacted)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", core) if not re.fullmatch(r"[A-Z0-9_]+", w)]
    return len(words) < 5
