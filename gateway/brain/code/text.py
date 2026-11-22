"""Code-aware tokenisation shared by indexing and querying: identifiers are kept whole AND split
on snake_case / camelCase, so `validate_token` matches "validate token" and vice versa."""
from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = frozenset(
    "the a an of to in on for and or is are be by with what where how which does do this that it from as at "
    "self cls none true false return def class import if else elif not".split()
)


def tokens(text: str) -> list[str]:
    out: list[str] = []
    for w in _WORD.findall(text):
        lw = w.lower()
        parts = [p.lower() for chunk in w.split("_") for p in _CAMEL.findall(chunk)]
        if lw not in STOP:
            out.append(lw)
        out.extend(p for p in parts if p != lw and p not in STOP and len(p) > 1)
    return out


# Query-time alias expansion (CRE-Knowledge-Engine idea, adapted to code): common identifier
# abbreviations <-> words, applied to QUERY tokens only. Enabled by BRAIN_CODE_ALIASES=1 (measured in EVAL.md).
_ALIAS_PAIRS = [
    ("cfg", "config"), ("conf", "config"), ("ctx", "context"), ("msg", "message"), ("req", "request"), ("resp", "response"),
    ("res", "result"), ("err", "error"), ("exc", "exception"), ("init", "initialize"), ("impl", "implementation"),
    ("auth", "authentication"), ("db", "database"), ("idx", "index"), ("num", "number"), ("str", "string"),
    ("val", "value"), ("args", "arguments"), ("params", "parameters"), ("param", "parameter"), ("util", "utility"),
    ("utils", "utilities"), ("mgr", "manager"), ("btn", "button"), ("img", "image"), ("pos", "position"),
    ("vel", "velocity"), ("acc", "acceleration"), ("dir", "directory"), ("env", "environment"), ("tmp", "temporary"),
    ("len", "length"), ("max", "maximum"), ("min", "minimum"), ("prev", "previous"), ("cur", "current"),
    ("src", "source"), ("dst", "destination"), ("obj", "object"), ("fn", "function"), ("func", "function"),
    ("cb", "callback"), ("evt", "event"), ("cnt", "count"), ("buf", "buffer"), ("pkg", "package"), ("lib", "library"),
    ("spec", "specification"), ("doc", "document"), ("docs", "documentation"), ("repo", "repository"),
    ("calc", "calculate"), ("gen", "generate"), ("del", "delete"), ("rm", "remove"), ("ws", "websocket"),
]
ALIASES: dict[str, set[str]] = {}
for a, b in _ALIAS_PAIRS:
    ALIASES.setdefault(a, set()).add(b)
    ALIASES.setdefault(b, set()).add(a)


def expand_query_tokens(toks: list[str]) -> list[str]:
    out = list(toks)
    for t in toks:
        out.extend(ALIASES.get(t, ()))
    return out
