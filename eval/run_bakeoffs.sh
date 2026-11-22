#!/usr/bin/env bash
# Chained bake-offs (background): code embedders -> memory embedders -> rerankers (+ zerank direct).
set -uo pipefail
cd "$HOME/brain/eval"
PY="$HOME/brain/.venvs/brain/bin/python"
EMB=qwen3-embed-0.6b-8bit,qwen3-embed-4b-8bit,qwen3-embed-8b-4bit-dwq
echo "== code embed $(date)"; $PY -m brain_eval.bakeoff embed --models $EMB --dims 1024,512 2>&1
echo "== memory embed $(date)"; $PY -m brain_eval.bakeoff memory --models $EMB --dims 1024,512 2>&1
echo "== rerank $(date)"; $PY -m brain_eval.bakeoff rerank --embedder qwen3-embed-4b-8bit:1024 \
   --models qwen3-rerank-0.6b-4bit,qwen3-rerank-0.6b-8bit,qwen3-rerank-0.6b-bf16,qwen3-rerank-4b-8bit --top 50 2>&1
echo "== zerank direct $(date)"; "$HOME/brain/.venvs/omlx/bin/python" -m brain_eval.zerank_direct "$HOME/brain/models/zerank2-rerank-8bit" 2>&1
echo "== done $(date)"
