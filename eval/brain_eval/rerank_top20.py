"""Fair reranker comparison on the SAME top-20 pools zerank-2 was scored on (rerank_pools.json)."""
import json
import sys
import time

from .bakeoff import RERANK_INSTRUCTION, RESULTS, score_rows
from . import omlx
from .metrics import percentile

data = json.loads((RESULTS / "rerank_pools.json").read_text())
for model in sys.argv[1:]:
    omlx.unload_all()
    omlx.rerank(model, "warmup", ["x"])
    ranked, lat = [], []
    for row, pool in zip(data["rows"], data["pools"]):
        pool = pool[:20]
        t = time.perf_counter()
        sc = omlx.rerank(model, row["query"], [d["text"] for d in pool], instruction=RERANK_INSTRUCTION)
        lat.append(1000 * (time.perf_counter() - t))
        ranked.append([pool[j]["key"] for j in sorted(range(len(pool)), key=lambda j: -sc[j])])
    m = score_rows(data["rows"], ranked)["all"]
    print(f"{model}@top20: r@10 {m['recall@10']:.4f} nDCG {m['ndcg@10']:.4f} MRR {m['mrr']:.4f} | p50/p95 {percentile(lat,50):.0f}/{percentile(lat,95):.0f} ms", flush=True)
base = [[d["key"] for d in p[:20]] for p in data["pools"]]
m = score_rows(data["rows"], base)["all"]
print(f"no-rerank@top20: r@10 {m['recall@10']:.4f} nDCG {m['ndcg@10']:.4f} MRR {m['mrr']:.4f}")
