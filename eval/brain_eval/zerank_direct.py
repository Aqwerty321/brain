"""Score the saved rerank pools with zerank-2 using its documented recipe, directly in MLX
(oMLX would apply the Qwen3-Reranker template to it). Run with the oMLX venv:
  ~/brain/.venvs/omlx/bin/python -m brain_eval.zerank_direct <model_dir>
Recipe (model card + 1_LogitScore/config.json): system=query, user=document, assistant
generation prompt; score = raw logit of token 9454 ("Yes") at the last position."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from .bakeoff import RESULTS, score_rows
from .metrics import percentile


def main() -> None:
    model_dir = Path(sys.argv[1])
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 20  # production gates to <= 20 before reranking
    true_id = json.loads((model_dir / "1_LogitScore/config.json").read_text())["true_token_id"]
    model, tok = load(str(model_dir))
    data = json.loads((RESULTS / "rerank_pools.json").read_text())
    ranked, lat = [], []
    for row, pool in zip(data["rows"], data["pools"]):
        pool = pool[:top]
        t = time.perf_counter()
        scores = []
        for d in pool:
            text = f"<|im_start|>system\n{row['query']}<|im_end|>\n<|im_start|>user\n{d['text']}<|im_end|>\n<|im_start|>assistant\n"
            ids = tok.encode(text, add_special_tokens=False)[:8192]
            scores.append(model(mx.array([ids]))[0, -1, true_id].item())
        lat.append(1000 * (time.perf_counter() - t))
        order = sorted(range(len(pool)), key=lambda j: -scores[j])
        ranked.append([pool[j]["key"] for j in order])
    m = score_rows(data["rows"], ranked)
    print(json.dumps({"name": f"rerank-direct:{model_dir.name}@top{top}", "metrics": m,
                      "latency_ms_p50": round(percentile(lat, 50)), "latency_ms_p95": round(percentile(lat, 95)),
                      "note": "unbatched direct MLX loop; latency not comparable to oMLX"}, indent=1))


if __name__ == "__main__":
    main()
