"""Secret redaction on the retain path: never store credentials in memory.

Returns the redacted text plus the kinds found; callers refuse to store when the content is
mostly secrets. Patterns cover common provider token formats, private keys, JWTs, credentialed
URLs and KEY=VALUE assignments with secret-ish names."""
from __future__ import annotations

import os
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
    ("url_credentials", re.compile(r"\b([a-z][a-z0-9+.\-]*://)([^\s:/@]+):([^\s@/]{3,})@", re.I)),
    ("assignment", re.compile(
        r"(?i)\b([A-Z0-9_]*(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CLIENT_?SECRET|AUTH)[A-Z0-9_]*)"
        r"(\s*[:=]\s*)(['\"]?)([^\s'\"]{8,})(\4)")),
]


# names that contain TOKEN but count or configure tokens (LLM context accounting, tokenizers, regexes)
_TOKEN_WORDS = re.compile(r"TOKENS\b|TOKEN_?(BUDGET|PATH|RE|COUNT|LIMIT|IDS?|LEN|TYPE)\b|TOKENIZ", re.I)
_CODE_VALUE = re.compile(r"[()\[\]{},]|^\w+(\.\w+)+$")


def _not_a_secret(kind: str, m: re.Match) -> bool:
    """Code that only looks like a secret (2026-12-14, the commit gate on antigravity's System 1 code):
    `cache_read_tokens = sum(...)`, `token_budget=token_budget`, `TOKEN_PATH = Path.home() / ...`, and a URL whose
    password is a placeholder filled at runtime (`postgresql://user:{pw}@host`, `$PASS`, `%s`). A quoted literal, or an
    unquoted value with no code shape, is still a secret."""
    if kind == "url_credentials":
        return m.group(3)[:1] in "{$%<"
    if kind == "assignment":
        name, quote, value = m.group(1), m.group(4), m.group(5)
        if value.startswith("[REDACTED"):   # an earlier pattern already caught the value: it is a secret
            return False
        if _TOKEN_WORDS.search(name):
            return True
        if not quote and (_CODE_VALUE.search(value) or (value.isidentifier() and not any(c.isdigit() for c in value))):
            return True
    return False


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for kind, pat in PATTERNS:
        def sub(m: re.Match, kind=kind) -> str:
            if _not_a_secret(kind, m):
                return m.group(0)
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


def gitleaks_staged(repo_dir: str, timeout: float = 3.0) -> list[tuple[str, str, int]] | None:
    """gitleaks' findings in the staged changes as (rule, file, line), never the secret; [] when clean; None when
    gitleaks isn't installed or doesn't finish (the commit gate then relies on brain's own patterns). The repo's own
    .gitleaks.toml (allowlists) applies."""
    import json
    import shutil
    import subprocess
    exe = shutil.which("gitleaks") or ("/opt/homebrew/bin/gitleaks" if os.path.exists("/opt/homebrew/bin/gitleaks") else None)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "git", "--pre-commit", "--staged", "--no-banner", "--redact", "--log-level", "error",
                            "-f", "json", "-r", "-", "--exit-code", "0", repo_dir], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return None
        return [(f.get("RuleID", "?"), f.get("File", "?"), int(f.get("StartLine") or 0)) for f in json.loads(r.stdout or "[]")]
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def gitleaks_allowlisted(repo_dir: str) -> list[re.Pattern]:
    """The path regexes of the repo's .gitleaks.toml [allowlist] (the user chose, 2026-12-14, that brain's own patterns
    honor the same allowlist as gitleaks: one list of files whose secrets are fixtures on purpose). [] without one."""
    import tomllib
    f = os.path.join(repo_dir or ".", ".gitleaks.toml")
    try:
        with open(f, "rb") as fh:
            cfg = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return []
    out = []
    for rx in (cfg.get("allowlist") or {}).get("paths") or []:
        try:
            out.append(re.compile(rx))
        except re.error:
            pass
    return out
