"""recall says when a layer failed instead of returning a silently partial answer, and every hit carries its score.
Memory layer and reranker stubbed; code and docs arms are real (repo `brain`)."""
import asyncio
import re

import httpx

from brain import server
from brain.db import connect

Q = "pytest probe: verification gate stop hook asks for tests"


class _DownMemory:
    async def recall(self, bank, query, max_tokens=3000, query_vector=None):
        raise httpx.ConnectError("hindsight unreachable")

    async def statuses(self, docs):
        return {}


class _Models:
    async def rerank(self, query, texts):
        return [1.0 - i * 0.05 for i in range(len(texts))]


def test_a_failed_layer_is_reported_and_hits_carry_scores(monkeypatch):
    monkeypatch.setitem(server.STATE, "memory", _DownMemory())
    monkeypatch.setitem(server.STATE, "models", _Models())
    try:
        out = asyncio.run(server.fused_recall(Q, "auto", "brain", 800))
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.activations WHERE query=%s", (Q,))
    header = out.splitlines()[0]
    assert re.search(r"memory=0 \(DOWN: (global|repo-brain) ConnectError hindsight unreachable", header), header
    assert "code=" in header and "DOWN" not in header.split("code=")[1]
    assert all(re.match(r"- \[(code|docs) \d+\.\d\d\]", line) for line in out.splitlines()[1:]), out


def test_a_module_docstring_comes_back_as_a_code_hit(monkeypatch):
    """File-level hits (a module's head chunk: its docstring) used to be dropped by recall's code arm."""
    monkeypatch.setitem(server.STATE, "memory", _DownMemory())
    monkeypatch.setitem(server.STATE, "models", _Models())
    q = "provenance-based memory-poisoning defence for tainted sessions"
    try:
        cands = asyncio.run(server.recall_candidates(q, "repo", "brain"))
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.activations WHERE query=%s", (q,))
    modules = [c for c in cands if c["layer"] == "code" and c["display"].startswith("module ")]
    assert any("gateway/brain/taint.py" in c["display"] for c in modules), [c["display"] for c in cands if c["layer"] == "code"]
