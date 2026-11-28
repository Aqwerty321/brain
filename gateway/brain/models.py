"""Async oMLX client for the gateway: embeddings (length-sorted batching, query-embedding LRU cache)
and cross-encoder rerank. Config: ~/brain/config/models.json."""
from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

CONFIG = Path.home() / "brain/config/models.json"


@lru_cache(maxsize=1)
def cfg() -> dict:
    return json.loads(CONFIG.read_text())


class Models:
    def __init__(self, timeout: float = 60.0, cache_size: int = 2048):
        c = cfg()
        self.base = c["omlx"]
        self.client = httpx.AsyncClient(base_url=self.base, timeout=timeout)
        self._qcache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._qcache_size = cache_size
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        await self.client.aclose()

    async def chat(self, prompt: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
        """One completion from the locked extraction LLM (thinking off, as Hindsight runs it)."""
        llm = cfg()["extraction_llm"]
        body = {"model": llm["model"], "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}], **llm.get("extra_body", {})}
        r = await self.client.post("/v1/chat/completions", json=body, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    async def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        c = cfg()["embedder"]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[list[float] | None] = [None] * len(texts)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            r = await self.client.post("/v1/embeddings", json={"model": c["model"], "input": [texts[j] for j in idx], "dimensions": c["dims"]})
            r.raise_for_status()
            for d in r.json()["data"]:
                out[idx[d["index"]]] = d["embedding"]
        arr = np.asarray(out, dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr

    async def embed_query(self, query: str, instruction_key: str = "code_query") -> np.ndarray:
        c = cfg()
        key = (instruction_key, query)
        async with self._lock:
            if key in self._qcache:
                self._qcache.move_to_end(key)
                return self._qcache[key]
        text = c["embedder"]["query_format"].format(instruction=c["instructions"][instruction_key], query=query)
        vec = (await self.embed([text]))[0]
        async with self._lock:
            self._qcache[key] = vec
            if len(self._qcache) > self._qcache_size:
                self._qcache.popitem(last=False)
        return vec

    async def rerank(self, query: str, docs: list[str], instruction: str | None = None) -> list[float]:
        c = cfg()
        if not docs:
            return []
        body = {"model": c["reranker"]["model"], "query": query, "return_documents": False,
                "documents": [d[: c["reranker"]["max_chars"]] for d in docs],
                "instruction": instruction or c["instructions"]["rerank"]}
        r = await self.client.post("/v1/rerank", json=body)
        r.raise_for_status()
        scores = [0.0] * len(docs)
        for item in r.json()["results"]:
            scores[item["index"]] = item["relevance_score"]
        return scores
