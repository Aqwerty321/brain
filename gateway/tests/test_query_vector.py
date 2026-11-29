"""Recall embeds the memory query once and hands the vector to every bank's Hindsight call (PATCHES.md H1), instead
of Hindsight embedding the same text once per bank. The vector equals Hindsight's own only while brain's
`memory_query` instruction, model and dims match Hindsight's launch config, which the last test pins."""
import asyncio
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest

from brain import server
from brain.memory import Memory

ROOT = Path(__file__).resolve().parents[2]


class _Models:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.fail = fail

    async def embed_query(self, query, instruction_key="code_query"):
        self.calls.append((query, instruction_key))
        if self.fail:
            raise httpx.ConnectError("embedder down")
        return np.asarray([0.6, 0.8, 0.0], dtype=np.float32)


def _memory(sent: list, refuse_vectors: bool = False) -> Memory:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        sent.append((req.url.path.split("/")[4], body))
        if refuse_vectors and "query_embedding" in body:
            return httpx.Response(400, json={"detail": "query_embedding has 3 dimensions; this server embeds with 1024"})
        return httpx.Response(200, json={"results": [{"id": "f1", "type": "world", "document_id": "brain-ok", "text": "t"}]})

    m = Memory()
    m.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(handler))
    m._banks = {"repo-x", "global"}
    return m


def test_recall_embeds_the_query_once_for_every_bank(monkeypatch):
    sent, models = [], _Models()
    monkeypatch.delenv("BRAIN_RECALL_SHARED_VECTOR", raising=False)
    monkeypatch.setitem(server.STATE, "memory", _memory(sent))
    monkeypatch.setitem(server.STATE, "models", models)
    cands = asyncio.run(server.recall_candidates("why balanced", "auto", "x", memory_only=True))
    assert models.calls == [("why balanced", "memory_query")]
    assert sorted(bank for bank, _ in sent) == ["global", "repo-x"]
    assert all(body["query_embedding"] == pytest.approx([0.6, 0.8, 0.0]) for _, body in sent)
    assert all(body["include"]["entities"] is None for _, body in sent)   # Hindsight's entity list: unused
    assert len(cands) == 2


@pytest.mark.parametrize("why", ["embedder down", "switched off"])
def test_without_a_vector_hindsight_embeds_the_query(monkeypatch, why):
    sent, models = [], _Models(fail=why == "embedder down")
    if why == "switched off":
        monkeypatch.setenv("BRAIN_RECALL_SHARED_VECTOR", "0")
    monkeypatch.setitem(server.STATE, "memory", _memory(sent))
    monkeypatch.setitem(server.STATE, "models", models)
    cands = asyncio.run(server.recall_candidates("q", "auto", "x", memory_only=True))
    assert len(sent) == 2 and all("query_embedding" not in body for _, body in sent)
    assert len(cands) == 2
    assert models.calls == ([] if why == "switched off" else [("q", "memory_query")])


def test_a_refused_vector_is_dropped_and_the_recall_retried():
    sent: list = []
    res = asyncio.run(_memory(sent, refuse_vectors=True).recall("global", "q", query_vector=[0.1, 0.2, 0.3]))
    assert ["query_embedding" in body for _, body in sent] == [True, False]
    assert res[0]["id"] == "f1"


def test_the_memory_query_vector_matches_hindsights_launch_config():
    models = json.loads((ROOT / "config/models.json").read_text())
    e = models["embedder"]
    m = re.search(r"HINDSIGHT_API_EMBEDDINGS_QUERY_PREFIX=\$'(.*)'", (ROOT / "scripts/run-hindsight.sh").read_text())
    assert m, "run-hindsight.sh no longer sets Hindsight's query prefix"
    prefix = m.group(1).encode().decode("unicode_escape")   # $'...' quoting: \n is a newline
    assert prefix == e["query_format"].format(instruction=models["instructions"]["memory_query"], query="")
    env = dict(line.split("=", 1) for line in (ROOT / "config/hindsight.env").read_text().splitlines()
               if "=" in line and not line.lstrip().startswith("#"))
    assert env["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == e["model"]
    assert int(env["HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS"]) == e["dims"]
