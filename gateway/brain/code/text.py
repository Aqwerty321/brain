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
