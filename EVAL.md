# EVAL — results tables

Every change to models, patches or fusion weights gets a row. Harness: `eval/brain_eval/` (run with `~/brain/.venvs/brain/bin/python -m brain_eval.<module>`); raw JSON in `eval/results/` (gitignored jsonl, committed json summaries).

## Datasets

| Set | Source | Size | Ground truth | Status |
|---|---|---|---|---|
| `code_stratakinesis` | ~/stratakinesis snapshot (HEAD 95aacd3 + working tree, see `eval/data/raw/stratakinesis/SNAPSHOT.txt`), scip-python 0.6.8 | ~170 queries over 5,256 symbol chunks | SCIP symbol keys | generating; hand-check sample pending with you |
| memory (synthetic multi-session + LongMemEval subset) | — | — | memory ids, current-vs-superseded | not started |
| docs | 3–5 long docs (you to choose) | ~50 | doc-tree node ids | not started |

Query types (code): `locate` (LLM, no identifiers), `handled` (LLM, "where is … handled"), `callers` (template, GT = production callers via SCIP calls), `symbol` (template identifier lookup).

## Optimisations (§4.6)

| Date | Change | Measurement | Result | Kept |
|---|---|---|---|---|
| 2026-11-22 | Embedding client sorts inputs globally by length before batching (oMLX only sorts within a request) | 640 real stratakinesis chunks, Qwen3-Embedding-0.6B-8bit, batch 32 | 33.4 s → 13.3 s (**2.5× faster**); vectors identical (max \|cos−1\| 2.4e-7) | yes (`brain_eval/omlx.py`, and the gateway's embed client) |

## Code layer: `code_context` (real pipeline, `eval-stratakinesis` = frozen snapshot, 153 queries)

| Date | Version | recall@10 | nDCG@10 | MRR | recall@50 | locate r@10 | handled r@10 | callers r@10 | symbol r@10 | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-22 | v0: intent routing + exact symbol path (SCIP) + sparse BM25, RRF; no embeddings, no rerank | 0.843 | 0.725 | 0.691 | 0.961 | 0.885 | 0.568 | 0.971 | 1.000 | 7.3 / 10.6 |
| 2026-11-22 | ablation: bm25s library (Lucene, k1 1.2) instead of own BM25 | 0.850 | 0.727 | 0.691 | — | 0.885 | 0.595 | — | — | 10.7 / 13.9 |
| 2026-11-22 | ablation: v0 + TF-IDF char_wb 3–5-grams arm (w 0.3) | 0.843 | 0.729 | 0.695 | — | 0.853 | 0.622 | — | — | 17.2 / 23.0 |
| 2026-11-22 | ablation: v0 + char-gram (w 0.5) | 0.837 | 0.721 | 0.687 | — | 0.853 | 0.595 | — | — | 19.9 / 23.3 |
| 2026-11-22 | ablation: bm25s + char-gram (w 0.3) | 0.843 | 0.730 | 0.697 | — | 0.853 | 0.622 | — | — | 23.2 / 29.3 |

| 2026-11-22 | ablation: v0 + query alias expansion (cfg↔config, ctx↔context, … 55 pairs) | 0.843 | 0.722 | 0.688 | — | 0.885 | 0.568 | — | — | 7.7 / — |
| 2026-11-22 | ablation: v0 + PPR arm w 0.2 / 0.35 / 0.5 (no rerank) | 0.856 / 0.869 / 0.843 | 0.699 / 0.681 / 0.663 | 0.653 / 0.625 / 0.612 | 0.967 / 0.961 / 0.948 | 0.902 / 0.902 / 0.869 | 0.595 / 0.649 / 0.595 | — | — | 18.6 / 24.9 |

Route accuracy (intent router vs question type): 1.00 (153/153).
Aliases: no effect on the synthetic set (its questions use no abbreviations): off by default; re-test on real usage.
PPR: raises recall@10 (+0.026 at w 0.35, `handled` +0.08) but lowers MRR (graph neighbours outrank the direct hit). Kept off until re-tested *under the reranker*, where only pool recall matters.

Verdict (2026-11-22): bm25s and char-gram TF-IDF (ideas from CRE-Knowledge-Engine) are within noise on this set (±1–2 of 153 queries); char-grams trade +2 `handled` for −2 `locate` at 2.3× latency. Default stays own BM25 + symbol; both arms kept behind `BRAIN_CODE_ARMS` for re-test on real-usage evals.

## Model bake-off: embedders on code (dense-only and dense+BM25 RRF), `code_stratakinesis` 153 q, 5,256 chunks

Footprint = measured `phys_footprint` delta of oMLX when the model is loaded alone. Latency = single-query embed through oMLX (warm).

| Embedder | dims | dense r@10 | dense nDCG@10 | dense MRR | hybrid r@10 | hybrid nDCG@10 | hybrid MRR | query p50/p95 ms | footprint GB |
|---|---|---|---|---|---|---|---|---|---|
| BM25 alone (reference) | — | 0.762 | 0.568 | 0.512 | — | — | — | <1 | — |
| Qwen3-Embedding-0.6B 8bit | 1024 | 0.700 | 0.595 | 0.586 | 0.750 | 0.629 | 0.615 | 19 / 22 | 0.77 |
| Qwen3-Embedding-0.6B 8bit | 512 | 0.699 | 0.590 | 0.579 | 0.759 | 0.627 | 0.605 | 19 / 22 | 0.77 |
| Qwen3-Embedding-4B 8bit (majentik) | 2560 | 0.742 | 0.589 | 0.563 | 0.795 | 0.664 | 0.644 | 87 / 90 | 4.20 |
| Qwen3-Embedding-4B 8bit | 1024 | 0.733 | 0.572 | 0.540 | 0.793 | 0.655 | 0.633 | 87 / 90 | 4.20 |
| Qwen3-Embedding-4B 8bit | 512 | 0.713 | 0.565 | 0.540 | 0.786 | 0.642 | 0.622 | 87 / 90 | 4.20 |
| **Qwen3-Embedding-8B 4bit-DWQ** | 4096 | **0.777** | **0.633** | **0.611** | **0.798** | **0.676** | **0.655** | 138 / 149 | 4.25 |
| Qwen3-Embedding-8B 4bit-DWQ | 1024 | 0.785 | 0.625 | 0.596 | 0.797 | 0.667 | 0.643 | 138 / 149 | 4.25 |
| Qwen3-Embedding-8B 4bit-DWQ | 512 | 0.774 | 0.608 | 0.578 | 0.797 | 0.659 | 0.632 | 138 / 149 | 4.25 |

Reading: 8B-DWQ dominates 4B-8bit at equal RAM (+0.04 dense nDCG); Matryoshka 1024 loses ≤0.01 nDCG vs full dims (4× less storage). 0.6B is 5.5× cheaper in RAM and 7× faster but ~0.04–0.05 nDCG behind in fusion. Decision deferred to memory-set + reranker results and the RAM budget (only one 4-GB-class model fits next to the other components).

## Vector index (§4.5): turbovec vs pgvector halfvec HNSW (2026-11-22)

Real code-chunk vectors (Qwen3-Embedding-8B-DWQ, Matryoshka 1024), 300 held-out document vectors as queries, recall@10 vs exact float32. The 200k corpus is perturbed copies of the real vectors (σ=0.06 near-duplicate clusters), which is deliberately hard for compressed search.

| n | index | recall@10 | p50 / p95 ms | memory | build |
|---|---|---|---|---|---|
| 5,256 | exact float32 (numpy) | 1.000 | 0.04 | 21.5 MB RAM | — |
| 5,256 | turbovec 4-bit | 0.976 | 0.10 / 0.12 | 3.9 MB | 0.05 s |
| 5,256 | turbovec 3-bit | 0.955 | 0.09 / 0.10 | 3.9 MB | 0.04 s |
| 5,256 | turbovec 2-bit | 0.925 | 0.05 / 0.05 | 2.0 MB | 0.02 s |
| 5,256 | pgvector HNSW halfvec ef40 | 0.9997 | 0.76 / 1.27 | 30 MB disk (15 MB index) | 4.9 s |
| 5,256 | pgvector HNSW halfvec ef100 | 1.000 | 2.38 / 3.96 | 30 MB disk | 4.9 s |
| 200,000 | exact float32 (numpy) | 1.000 | 1.77 | 819 MB RAM | — |
| 200,000 | turbovec 4-bit | 0.931 | 0.27 / 0.55 | 106 MB | 0.32 s |
| 200,000 | turbovec 3-bit | 0.878 | 1.03 / 1.64 | 106 MB | 0.49 s |
| 200,000 | turbovec 2-bit | 0.787 | 0.33 / 0.60 | 54 MB | 0.39 s |
| 200,000 | pgvector HNSW halfvec ef40 | 0.995 | 3.66 / 4.73 | 1.1 GB disk (551 MB index) | 210 s |
| 200,000 | pgvector HNSW halfvec ef100 | 0.9997 | 4.11 / 5.18 | 1.1 GB disk | 210 s |

**Decision: keep pgvector halfvec HNSW.** All options cost < 5 ms per query, while query embedding costs 19–138 ms and reranking more, so turbovec's speed is invisible end to end. Its recall loss (−2.4% today, −7% at 200k) is visible. pgvector is near-exact, transactional, and in the backed-up DB.

**Adopt-turbovec trigger** (ROADMAP): when the HNSW index exceeds ~1.5 GB (≈ 500k chunks at 1024d), use turbovec 4-bit as the first stage (top-100), then exact rescoring from Postgres halfvec. That gives ~10× less memory and ~700× faster builds at that scale.

**RoPE:** already inherent to every Qwen3 model in the stack (rotary positional encoding); context extension (YaRN) is irrelevant because inputs are ≤ ~2k tokens against a 32k native window. No action.

**TurboQuant KV cache** (oMLX `turboquant_kv_*` model setting): measured in the extraction-LLM bake-off (peak footprint and extraction output, with vs without).

## Model bake-off: rerankers (pool = top-50 of 4B:1024 dense + BM25 RRF; docs ≤ 2,000 chars; oMLX `/v1/rerank`)

| Reranker | r@10 | nDCG@10 | MRR | rerank p50 / p95 (50 docs) | footprint GB |
|---|---|---|---|---|---|
| none (fused pool order) | 0.793 | 0.655 | 0.632 | — | — |
| Qwen3-Reranker-0.6B 4bit (mlx-community) | 0.832 | 0.727 | 0.708 | 1,647 / 2,988 ms | 0.49 |
| Qwen3-Reranker-0.6B 8bit (own conversion) | 0.840 | 0.741 | 0.729 | 1,674 / 2,237 ms | 0.77 |
| Qwen3-Reranker-0.6B bf16 (own conversion) | 0.846 | 0.739 | 0.723 | **1,194 / 1,610 ms** | 1.23 |
| Qwen3-Reranker-4B 8bit (sgrankin) | 0.845 | **0.751** | **0.737** | 8,111 / 12,943 ms | 4.10 |

Reading: reranking adds +0.08–0.10 nDCG. The 4B adds only +0.01 over the 0.6B, at 7× the latency and 3–5× the RAM. Latency is dominated by tokens scored (50 docs × up to 2,000 chars). The levers are the MDEMG sparse gate (≤ 20 candidates) and shorter rerank text (~800 chars: signature + docstring + head). Final choice is made on the end-to-end pipeline benchmark below.
