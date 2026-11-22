"""Minimal oMLX client (127.0.0.1 only): embeddings, rerank, schema-constrained chat, load/unload."""
from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:8000"

# Qwen3-Embedding: queries get an instruction prefix, documents don't (model card recipe).
QWEN_QUERY_FMT = "Instruct: {instruction}\nQuery: {query}"
CODE_INSTRUCTION = "Given a question about a codebase, retrieve the code that answers it"


def _post(path: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def models() -> list[dict]:
    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        return json.load(r)["data"]


def unload(model: str) -> None:
    try:
        _post(f"/v1/models/{model}/unload", {}, timeout=60)
    except Exception:
        pass


def unload_all() -> None:
    for m in models():
        unload(m["id"])


def embed(model: str, texts: list[str], dims: int | None = None, batch: int = 32, sort_by_length: bool = True) -> np.ndarray:
    """Embed texts. Inputs are globally sorted by length before batching (and restored after):
    a batch pads to its longest member, and oMLX only sorts within one request, so mixed-length
    requests spend most compute on padding. Measured in EVAL.md (batching row)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])) if sort_by_length else list(range(len(texts)))
    out: list[list[float] | None] = [None] * len(texts)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        body = {"model": model, "input": [texts[j] for j in idx]}
        if dims:
            body["dimensions"] = dims
        data = _post("/v1/embeddings", body)["data"]
        for d in data:
            out[idx[d["index"]]] = d["embedding"]
    arr = np.asarray(out, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr


def embed_queries(model: str, queries: list[str], instruction: str = CODE_INSTRUCTION, dims: int | None = None) -> np.ndarray:
    return embed(model, [QWEN_QUERY_FMT.format(instruction=instruction, query=q) for q in queries], dims=dims)


def rerank(model: str, query: str, docs: list[str], instruction: str | None = None, max_length: int | None = None) -> list[float]:
    body: dict = {"model": model, "query": query, "documents": docs, "return_documents": False}
    if instruction:
        body["instruction"] = instruction
    if max_length:
        body["max_length"] = max_length
    res = _post("/v1/rerank", body)["results"]
    scores = [0.0] * len(docs)
    for r in res:
        scores[r["index"]] = r["relevance_score"]
    return scores


def chat_json(model: str, messages: list[dict], schema: dict, max_tokens: int = 1024, temperature: float = 0.2) -> tuple[dict | None, dict]:
    """Schema-constrained chat. Returns (parsed_json_or_None, meta{latency, usage, raw})."""
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}},
    }
    t = time.perf_counter()
    res = _post("/v1/chat/completions", body)
    raw = res["choices"][0]["message"].get("content") or ""
    meta = {"latency_s": time.perf_counter() - t, "usage": res.get("usage", {}), "raw": raw}
    try:
        return json.loads(raw), meta
    except json.JSONDecodeError:
        return None, meta
