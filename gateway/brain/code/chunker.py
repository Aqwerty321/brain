"""Symbol-level code chunks from a SCIP graph + a frozen source snapshot.

One chunk per function/method/class (classes: header up to the first member), plus one module
chunk per file (docstring/imports head). Long bodies are split into windows that repeat a
header line. Every chunk maps to one symbol key, so eval ground truth is symbol keys."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from graphkv_core.scip_reader import ScipGraph

MAX_LINES = 60
MODULE_HEAD_LINES = 40


@dataclass(frozen=True)
class Chunk:
    id: str
    key: str  # symbol key, or "file:<path>"
    path: str
    start_line: int
    end_line: int
    text: str


def qualified_name(graph: ScipGraph, key: str) -> str:
    parts, k, seen = [], key, set()
    while k and k in graph.symbols and k not in seen:   # a parent cycle must end the name, not fill the memory
        seen.add(k)
        s = graph.symbols[k]
        if s.kind == "module":
            break
        parts.append(s.name)
        k = s.parent_key
    return ".".join(reversed(parts))


def build_chunks(graph: ScipGraph, src_root: Path, include_kinds=("function", "method", "class")) -> list[Chunk]:
    lines_cache: dict[str, list[str]] = {}

    def lines_of(path: str) -> list[str]:
        if path not in lines_cache:
            try:
                lines_cache[path] = (src_root / path).read_text(errors="replace").splitlines()
            except OSError:
                lines_cache[path] = []
        return lines_cache[path]

    first_child: dict[str, int] = {}
    for s in graph.symbols.values():
        if s.parent_key and s.kind in ("function", "method", "class"):
            first_child[s.parent_key] = min(first_child.get(s.parent_key, 10**9), s.start_line)

    chunks: list[Chunk] = []
    for s in graph.symbols.values():
        if s.kind not in include_kinds or s.start_line <= 0:
            continue
        src = lines_of(s.path)
        if not src:
            continue
        start, end = s.start_line, min(s.end_line, len(src))
        if s.kind == "class" and s.key in first_child:
            end = max(start, min(end, first_child[s.key] - 1))
        header = f"# {s.path} :: {qualified_name(graph, s.key)}"
        body = src[start - 1 : end]
        for w in range(0, max(1, len(body)), MAX_LINES):
            seg = body[w : w + MAX_LINES]
            if not any(l.strip() for l in seg):
                continue
            lead = [] if w == 0 else [body[0]]  # repeat the signature line in later windows
            chunks.append(Chunk(f"{s.key}#{w // MAX_LINES}", s.key, s.path, start + w, start + w + len(seg) - 1,
                                "\n".join([header, *lead, *seg])))
    for path in sorted(graph.files):
        src = lines_of(path)
        if not src:
            continue
        head = src[:MODULE_HEAD_LINES]
        chunks.append(Chunk(f"file:{path}#0", f"file:{path}", path, 1, len(head), "\n".join([f"# {path}", *head])))
    return chunks
