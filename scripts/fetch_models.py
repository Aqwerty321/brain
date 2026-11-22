"""Setup-time only: download candidate MLX models into ~/brain/models/<local-name>.
Local dir names must contain 'embed' / 'rerank' so oMLX routes them correctly."""
import os, sys
from huggingface_hub import snapshot_download
ROOT = os.path.expanduser("~/brain/models")
MODELS = {
  "qwen3-embed-4b-8bit":        "majentik/Qwen3-Embedding-4B-MLX-8bit",
  "qwen3-embed-8b-4bit-dwq":    "mlx-community/Qwen3-Embedding-8B-4bit-DWQ",
  "qwen3-embed-0.6b-8bit":      "mlx-community/Qwen3-Embedding-0.6B-8bit",
  "qwen3-rerank-4b-8bit":       "sgrankin/Qwen3-Reranker-4B-oQ8-fp16",
  "qwen3-rerank-0.6b-4bit":     "mlx-community/Qwen3-Reranker-0.6B-4bit",
  "zerank2-rerank-8bit":        "fcmeyer/zerank-2-reranker-MLX-8bit",
  "gemma4-12b-it-qat-4bit":     "mlx-community/gemma-4-12B-it-qat-4bit",
  "qwen3.5-9b-4bit":            "mlx-community/Qwen3.5-9B-4bit",
  "qwen3-14b-4bit":             "mlx-community/Qwen3-14B-4bit",
}
only = set(sys.argv[1:])
for name, repo in MODELS.items():
    if only and name not in only: continue
    try:
        p = snapshot_download(repo, local_dir=os.path.join(ROOT, name))
        print("OK", name, repo, flush=True)
    except Exception as e:
        print("FAIL", name, repo, type(e).__name__, e, flush=True)
