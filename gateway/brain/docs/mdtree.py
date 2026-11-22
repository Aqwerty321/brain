"""Markdown -> section tree (PageIndex page_index_md.py approach: ATX + bold-line headings outside
code fences; one node per heading; a node's own text runs to the next heading; its subtree runs to
the next heading of the same or higher level)."""
from __future__ import annotations

import re
from dataclasses import dataclass

ATX = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
BOLD = re.compile(r"^\*\*(.+?)\*\*\s*:?\s*$")
FENCE = re.compile(r"^(```|~~~)")


@dataclass
class Node:
    node_id: str
    parent: str | None
    level: int
    title: str
    start_line: int
    end_line: int
    subtree_end: int
    text: str
    lead: str


def lead_of(text: str, limit: int = 220) -> str:
    body = "\n".join(l for l in text.splitlines()[1:] if l.strip() and not l.lstrip().startswith(("|", "```", "<!--")))
    body = re.sub(r"\s+", " ", body).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", body)
    s = m.group(1) if m and len(m.group(1)) > 30 else body
    return s[:limit]


def parse(markdown: str, doc_title: str) -> list[Node]:
    lines = markdown.split("\n")
    heads: list[tuple[int, int, str]] = []  # (line_no 1-based, level, title)
    in_fence = False
    for i, line in enumerate(lines, start=1):
        s = line.strip()
        if FENCE.match(s):
            in_fence = not in_fence
            continue
        if in_fence or not s:
            continue
        m = ATX.match(s)
        if m:
            heads.append((i, len(m.group(1)), m.group(2).strip()))
            continue
        b = BOLD.match(s)
        if b and len(b.group(1)) < 120:
            heads.append((i, 7, b.group(1).strip()))  # bold pseudo-headings sit below every ATX level
    nodes: list[Node] = []
    if not heads or heads[0][0] > 1:
        first = heads[0][0] - 1 if heads else len(lines)
        pre = "\n".join(lines[:first]).strip()
        if pre:
            heads.insert(0, (1, 0, doc_title))  # preamble node
    stack: list[tuple[int, str]] = []
    for idx, (ln, lvl, title) in enumerate(heads):
        nxt = heads[idx + 1][0] - 1 if idx + 1 < len(heads) else len(lines)
        sub_end = len(lines)
        for ln2, lvl2, _ in heads[idx + 1:]:
            if lvl2 <= lvl:
                sub_end = ln2 - 1
                break
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        node_id = f"{idx + 1:04d}"
        text = "\n".join(lines[ln - 1 : nxt]).strip()
        nodes.append(Node(node_id, stack[-1][1] if stack else None, lvl, title, ln, max(ln, nxt), max(ln, sub_end), text, lead_of(text)))
        stack.append((lvl, node_id))
    return nodes
