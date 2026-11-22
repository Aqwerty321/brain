"""Check oMLX's Qwen3-Reranker scores against the official transformers recipe.

Reference (Qwen3-Reranker model card): score = softmax([logit("no"), logit("yes")])[1] at the
last position of: system prompt + "<Instruct>: ..\n<Query>: ..\n<Document>: .." + assistant
prefix with an empty <think></think> block.

usage: ref-venv/python reranker_reference.py <hf_model_dir> <omlx_model_id> [<omlx_model_id> ...]
"""
from __future__ import annotations

import json
import sys
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

INSTR = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
          "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

CASES = [
    ("What is the capital of China?", [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other.",
        "Beijing hosted the 2008 Summer Olympics.",
    ]),
    ("where are session tokens validated", [
        "def validate_token(self, token):\n    if not token:\n        raise ValueError('missing token')\n    if token not in self.sessions:\n        raise KeyError('expired session')\n    return self.sessions[token]",
        "def compute_total(lines):\n    return sum(lines)",
        "class SessionStore:\n    def create_session(self, user_id):\n        token = sha256(str(user_id)).hexdigest()\n        self.sessions[token] = user_id\n        return token",
    ]),
    ("Which database did we decide to use for the memory layer and why?", [
        "Decision (2026-11-22): use Postgres 18 + pgvector as the shared store; Neo4j costs too much RAM.",
        "The renderer draws at the display's pixel density on high-DPI screens.",
        "We considered Neo4j for the graph layer early on.",
    ]),
]


def reference_scores(model_dir: str) -> list[list[float]]:
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    out = []
    for q, docs in CASES:
        texts = [PREFIX + f"<Instruct>: {INSTR}\n<Query>: {q}\n<Document>: {d}" + SUFFIX for d in docs]
        batch = tok(texts, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**batch).logits[:, -1, :]
        pair = torch.stack([logits[:, no], logits[:, yes]], dim=1)
        out.append(torch.softmax(pair.float(), dim=1)[:, 1].tolist())
    return out


def omlx_scores(model_id: str) -> list[list[float]]:
    out = []
    for q, docs in CASES:
        body = json.dumps({"model": model_id, "query": q, "documents": docs, "instruction": INSTR}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/rerank", body, {"content-type": "application/json"})
        res = json.load(urllib.request.urlopen(req, timeout=600))["results"]
        by_idx = {r["index"]: r["relevance_score"] for r in res}
        out.append([by_idx[i] for i in range(len(docs))])
    return out


def main() -> None:
    ref = reference_scores(sys.argv[1])
    print(f"{'case':>4} {'doc':>3} {'reference':>10} " + " ".join(f"{m[:22]:>22}" for m in sys.argv[2:]))
    others = {m: omlx_scores(m) for m in sys.argv[2:]}
    for ci, (q, docs) in enumerate(CASES):
        for di in range(len(docs)):
            print(f"{ci:>4} {di:>3} {ref[ci][di]:>10.4f} " + " ".join(f"{others[m][ci][di]:>22.4f}" for m in others))
    for m, s in others.items():
        flat_r = [x for row in ref for x in row]
        flat_m = [x for row in s for x in row]
        mad = sum(abs(a - b) for a, b in zip(flat_r, flat_m)) / len(flat_r)
        order_ok = sum(sorted(range(len(r)), key=lambda i: -r[i]) == sorted(range(len(o)), key=lambda i: -o[i]) for r, o in zip(ref, s))
        print(f"{m}: mean |Δ| vs reference = {mad:.4f}; same ranking on {order_ok}/{len(ref)} queries")


if __name__ == "__main__":
    main()
