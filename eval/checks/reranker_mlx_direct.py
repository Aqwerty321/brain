"""Official Qwen3-Reranker recipe run directly in MLX on a local checkpoint, to compare with
oMLX's /v1/rerank on the *same* weights (isolates prompt/template bugs from quantization loss).
usage: omlx-venv/python reranker_mlx_direct.py <model_dir> <omlx_model_id>"""
import json, math, sys, urllib.request
import mlx.core as mx
from mlx_lm import load

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from reranker_reference import CASES, INSTR, PREFIX, SUFFIX, omlx_scores  # noqa: E402

model, tok = load(sys.argv[1])
yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
direct = []
for q, docs in CASES:
    row = []
    for d in docs:
        ids = tok.encode(PREFIX + f"<Instruct>: {INSTR}\n<Query>: {q}\n<Document>: {d}" + SUFFIX, add_special_tokens=False)
        logits = model(mx.array([ids]))[0, -1, :].astype(mx.float32)
        y, n = logits[yes].item(), logits[no].item()
        row.append(1.0 / (1.0 + math.exp(n - y)))
    direct.append(row)
served = omlx_scores(sys.argv[2])
mad = 0.0
for ci, (r, s) in enumerate(zip(direct, served)):
    for di, (a, b) in enumerate(zip(r, s)):
        print(f"case {ci} doc {di}: mlx-direct {a:.4f}  omlx {b:.4f}")
        mad += abs(a - b)
print(f"{sys.argv[2]}: mean |Δ| oMLX vs MLX-direct (same weights) = {mad / sum(map(len, direct)):.5f}")
