# EVAL — results tables

Every change to models, patches or fusion weights gets a row. Harness: `eval/brain_eval/` (run with `~/brain/.venvs/brain/bin/python -m brain_eval.<module>`); raw JSON in `eval/results/` (gitignored jsonl, committed json summaries).

## Datasets

| Set | Source | Size | Ground truth | Status |
|---|---|---|---|---|
| `code_stratakinesis` | ~/stratakinesis snapshot (HEAD 95aacd3 + working tree, see `eval/data/raw/stratakinesis/SNAPSHOT.txt`), scip-python 0.6.8 | ~170 queries over 5,256 symbol chunks | SCIP symbol keys | generating; hand-check sample pending with you |
| memory (synthetic multi-session + LongMemEval subset) | LongMemEval-S (`longmemeval_s_cleaned.json`), knowledge-update | 8 of 78 q (seed 7), ~50 sessions each | gold answer; the local LLM judges each recalled fact | LongMemEval subset done 2026-11-29 ("LongMemEval knowledge-update"); synthetic multi-session not started |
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

**TurboQuant KV cache** (oMLX `turboquant_kv_*` model setting): **not adopted**. See the extraction-LLM bake-off below: the chosen LLM's KV cache is too small for 4-bit KV to matter.

## Model bake-off: rerankers (pool = top-50 of 4B:1024 dense + BM25 RRF; docs ≤ 2,000 chars; oMLX `/v1/rerank`)

| Reranker | r@10 | nDCG@10 | MRR | rerank p50 / p95 (50 docs) | footprint GB |
|---|---|---|---|---|---|
| none (fused pool order) | 0.793 | 0.655 | 0.632 | — | — |
| Qwen3-Reranker-0.6B 4bit (mlx-community) | 0.832 | 0.727 | 0.708 | 1,647 / 2,988 ms | 0.49 |
| Qwen3-Reranker-0.6B 8bit (own conversion) | 0.840 | 0.741 | 0.729 | 1,674 / 2,237 ms | 0.77 |
| Qwen3-Reranker-0.6B bf16 (own conversion) | 0.846 | 0.739 | 0.723 | **1,194 / 1,610 ms** | 1.23 |
| Qwen3-Reranker-4B 8bit (sgrankin) | 0.845 | **0.751** | **0.737** | 8,111 / 12,943 ms | 4.10 |

Reading: reranking adds +0.08–0.10 nDCG. The 4B adds only +0.01 over the 0.6B, at 7× the latency and 3–5× the RAM. Latency is dominated by tokens scored (50 docs × up to 2,000 chars). The levers are the MDEMG sparse gate (≤ 20 candidates) and shorter rerank text (~800 chars: signature + docstring + head). Final choice is made on the end-to-end pipeline benchmark below.

## Fair reranker comparison on identical top-20 pools (2,000-char docs)

| Reranker | r@10 | nDCG@10 | MRR | p50 (20 docs) | footprint |
|---|---|---|---|---|---|
| none | 0.793 | 0.655 | 0.631 | — | — |
| zerank-2 8bit (direct MLX, its own recipe) | 0.825 | 0.726 | 0.709 | (unbatched script) | 4.1 GB |
| Qwen3-Reranker-0.6B bf16 | 0.816 | 0.728 | 0.726 | 484 ms | 1.23 GB |
| Qwen3-Reranker-4B 8bit | 0.829 | 0.745 | 0.736 | 3,315 ms | 4.10 GB |

**zerank-2 rejected:** it ties the 0.6B at 3× the RAM and would need an oMLX serving patch. **4B rejected:** +0.017 nDCG for 7× the latency.

## End-to-end `code_context` (real pipeline, 153 q): model choice + latency levers

Arms: bm25 0.5 + symbol 0.5 + dense 0.5, RRF k 60; rerank blend w 0.7 on min-max-normalised fused scores; MDEMG sparse gate (p95, MIN/MAX). Latency is the whole call: query embedding + SQL/BM25 + pgvector + rerank, warm.

| Config | r@10 | nDCG@10 | MRR | p50 / p95 ms | search-intent p50 / p95 ms |
|---|---|---|---|---|---|
| v0: lexical + symbol only | 0.843 | 0.725 | 0.691 | 7 / 11 | — |
| 0.6B emb + rerank 0.6B (20 × 800 chars) | 0.922 | 0.831 | 0.802 | 354 / 420 | 384 / 427 |
| 4B emb + rerank 0.6B (20 × 800) | 0.935 | 0.852 | 0.824 | 416 / 520 | 446 / 530 |
| 8B-DWQ emb + rerank 0.6B (20 × 800) | 0.928 | 0.842 | 0.814 | 523 / 602 | 555 / 606 |
| 4B emb + rerank 0.6B (12 × 500) | 0.915 | 0.846 | 0.824 | 354 / 411 | 375 / 422 |
| 4B emb, no rerank | 0.915 | 0.826 | 0.798 | 129 / 159 | 151 / 161 |
| **4B emb + rerank 0.6B, ADAPTIVE** (skip when ≥2 independent arms agree on #1) | **0.935** | **0.852** | **0.824** | **147 / 535** | 468 / 544 |

Targets (prompt): p50 ≤ 300 ms, p95 ≤ 800 ms → **met by ADAPTIVE** on the realistic mix (exact lookups dominate real usage per my transcripts). Open-ended search questions that do get reranked have a p50 of ~470 ms, which is acceptable for an agent (a model turn costs seconds).

**Batched-rerank patch (oMLX O1): reverted.** It was 1.1–1.2× faster (compute-bound, not overhead-bound). On the 0.6B bf16 model, scores drifted up to 0.087 vs sequential (bf16 reduction order around near-ties) and the top-10 order changed on 18/40 queries. A small gain with unstable rankings fails the patch rule. The branch `brain/rerank-batch` is kept for the record; the live server never ran it.

## Model decisions (LOCKED 2026-11-22)

| Role | Model | Why |
|---|---|---|
| Embedder | **Qwen3-Embedding-4B 8bit, Matryoshka 1024** | Best in the full pipeline (nDCG 0.852 vs 0.842 8B / 0.831 0.6B); 87 ms query embed; 4.2 GB |
| Reranker | **Qwen3-Reranker-0.6B bf16** (own conversion of the official checkpoint), 800 chars, gate ≤ 20, adaptive | Ties zerank-2, within 0.017 of the 4B at 1/7 the latency; recipe verified vs transformers (EVAL checks) |
| Extraction LLM (LOCKED 2026-11-23) | **Qwen3.5-9B 4bit**, thinking off, schema-enforced JSON, idle-unload 300 s, no TurboQuant KV | Only candidate that fits the RAM budget and completes the real pipeline (bake-off below); faithful facts that keep paths and symbols |

Pinned RAM ≈ 5.4 GB (embedder 4.2 + reranker 1.2).

**RAM budget test (2026-11-23)**, physical footprint in exact bytes (GiB):
- **Steady:** 8.17 GiB with the LLM unloaded (budget 12).
- **LLM resident:** 13.9 GiB.
- **Peak:** a sum of lifetime peaks of 17.14 GiB (budget 18), measured across backfill extraction, consolidation and the recall sweeps. oMLX's own high-water mark was 15.48 GiB, bounded by its guard at 95% of the 16 GiB ceiling.
- macOS memory pressure touched "warn" once, during the peak.
- Earlier 3 s sampling under-read the peak, because `footprint` rounds ≥ 10 GiB to whole GiB and sampling misses spikes. Doctor now reads bytes and `phys_footprint_peak`.

## Extraction-LLM bake-off (Hindsight's real retain pipeline, 2026-11-23)

`eval/brain_eval/llm_bakeoff.py`. 10 documents retained async through Hindsight: 3 stratakinesis ADRs, 3 past-session condensates (after the `NOT_A_PROMPT` fix), and 4 LongMemEval knowledge-update sessions. Then 2 knowledge-update questions: does the *newer* answer reach the top 5? Settings: oMLX ceiling 16 GB, LLM concurrency 2, thinking off, schema enforced. Facts for review: `eval/results/llm_bakeoff_facts_*.jsonl`.

| Model | Weights | Docs extracted | Facts / observations | Wall | oMLX peak | KU | Failure cause |
|---|---|---|---|---|---|---|---|
| Gemma-4-12B QAT 4bit | 10.7 GB | 0/10 | — | — | — | — | Can't load beside the pinned models: projected 16.3 GB > ceiling (14 GB then; still over budget at 16) |
| Qwen3-14B 4bit | 7.8 GB | 7/10 | 48 / 24 | 2,623 s | **18.0 GB** | 2/2 | 3 docs aborted by oMLX's memory guard mid-prefill (16.3–16.6 GB > 15.5 GB hard watermark) |
| **Qwen3.5-9B 4bit** | 5.6 GB | **9/10** | **72 / 65** | 2,762 s | **15.0 GB** | 2/2 | 1 long condensate hit Hindsight's 120 s LLM deadline on every retry (fixed, below) |

**Quality** (manual review of every 9B fact):
- Faithful to the source: no invented facts found.
- Keeps file paths and symbols (`fit_canvas`, `strata/app/_Canvas.py`, `tests/unit/app/test_pixel_ratio.py`).
- Dates are set.
- Weak spot: ADR 0012 yielded a single thin fact.

The 14B's facts were similar in style, with fewer per document.

**The 9B failure was the deadline, not the model.** oMLX logged 36/36 completions as `finish_reason=stop`, so there were no generation loops. Outputs reached 2.5k tokens at 12–21 tok/s, i.e. up to 119 s. Hindsight's default per-call deadline is 120 s, sized for cloud APIs. The fix in `config/hindsight.env`:
- `RETAIN_LLM_TIMEOUT` and `CONSOLIDATION_LLM_TIMEOUT` set to 600 s, about 5× the observed maximum;
- `CONSOLIDATION_MAX_COMPLETION_TOKENS` set to 8192 (it was uncapped, so oMLX used 32,768). This bounds a runaway generation at about 7 minutes.

**TurboQuant KV: not adopted, because there is nothing to save.** Qwen3.5-9B is a hybrid:
- 24 Gated-DeltaNet linear-attention layers, whose state is fixed-size;
- 8 full-attention layers with 4 KV heads × 256.

Its KV cache is therefore 32 KiB per token: about 0.4 GB at the largest observed request (~12k tokens) and 0.1–0.2 GB typically. 4-bit KV would save under 0.3 GB of a 15.0 GB peak, which is weights (10.7 GB) plus MLX transient buffers. In exchange it would add quantisation error to the only 8 exact-attention layers. Revisit if the LLM becomes full-attention in every layer, or if contexts exceed 32k.

**Throughput:** about 4.6 min per document at concurrency 2, consolidation included. Backfills therefore run in the background: stratakinesis's ~27 items take about 2 h.

## `recall` end-to-end latency (gateway, warm, repo `brain`, 12 questions)

Fusion: memory (Hindsight) ‖ code (lexical + symbol; no inner rerank, no dense, because Hindsight embeds on the same GPU) ‖ docs (english FTS), then RRF, MDEMG sparse gate, then one Qwen3-Reranker-0.6B pass.

| Final rerank | p50 | p95 | notes |
|---|---|---|---|
| top 40 × 2,000 chars + code arm's own rerank (v1) | 1,200–1,800 | — | double reranking |
| gate ≤ 20 × 500 chars, single rerank | 397 | 426 | |
| gate ≤ 12 × 500 | 345 | 367 | arms ≈ 110–135 ms, rerank ≈ 220 ms |
| **gate ≤ 8 × 400** | **240** | **267** | rerank median 128 ms. **Meets p50 ≤ 300 / p95 ≤ 800** |

## Recall quality (2026-11-23): the gate is the bottleneck

`eval/brain_eval/recall_bench.py` on `eval/data/recall_stratakinesis.jsonl`: 27 questions answered by stratakinesis's own rules, docs and ADRs, after the full backfill (374 facts).
- **Labels:** any-of answer keyphrases, each verified against the source files. Matching is on whitespace- and markdown-normalised text, so a paraphrased memory fact can still hit.
- **Pipeline:** the real fused one: memory, code and docs arms, then RRF, the gate and one rerank.
- **Ceiling:** the answer is somewhere in the arms' candidates (54 per query) for 26/27 questions (0.963). The miss is a vocabulary gap: "OpenGL" vs the docs' "GL".

| Gate (max) × rerank chars, docs ranking | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| 8 × 400, prefix (before today) | 0.519 | 0.667 | 0.704 | 0.588 |
| 8 × 400 + best passage, ts_rank_cd | 0.667 | 0.741 | 0.741 | 0.698 |
| 8 × 400 + best passage, ts_rank | 0.667 | 0.778 | 0.815 | 0.730 |
| 12 × 400, ts_rank | 0.704 | 0.815 | 0.852 | 0.767 |
| **16 × 300, ts_rank** | **0.852** | 0.889 | 0.889 | **0.876** |
| 24 × 300, ts_rank | 0.852 | 0.889 | 0.889 | 0.876 |
| 30 × 400, ts_rank_cd | 0.815 | 0.852 | 0.889 | 0.846 |
| 30 × 400, ts_rank | 0.815 | 0.889 | 0.926 | 0.861 |
| **40 × 300, ts_rank** | **0.889** | 0.926 | 0.926 | **0.912** |
| 50 × 300, ts_rank (≈ the master prompt's "top 50") | 0.852 | 0.926 | 0.926 | 0.893 |

(The first row comes from the preliminary run, before the backfill finished.)

**Adopted (quality-only, no latency cost):**
- **Best-passage rerank input:** the window sharing the most query terms, not the first N chars.
- **Docs arm `ts_rank`:** beat `ts_rank_cd` at both gates tested.
- **Quarantined memories dropped before the gate.**
- **Display:** docs hits show the matched passage.

**Gate size:** the latency/quality trade-off, the user's call (master prompt §3). With 3 arms, a gate of 8 lets through only about each arm's top 2. Gate 16 is the step change: hit@1 0.67 → 0.85. Latency for each row: see the clean-latency table below (the sweep above ran while Hindsight consolidated on the same GPU, so its timings are not comparable).

**Clean latency, idle GPU, final memory state** (after consolidation; one discarded warm pass; passage windows start at the best sentence on ties). This is the decision table for `config/brain.json` `"recall_default"`:

| Preset | Gate × chars | p50 ms | p95 ms | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| fast | 8 × 400 | 323 | 333 | 0.704 | 0.815 | 0.852 | 0.760 |
| (12 × 300) | 12 × 300 | 342 | 360 | 0.741 | 0.852 | 0.889 | 0.791 |
| **balanced: DEFAULT** (user's choice, 2026-11-23) | 16 × 300 | 409 | 441 | 0.815 | 0.889 | 0.889 | 0.851 |
| (24 × 300) | 24 × 300 | 467 | 483 | 0.815 | 0.889 | 0.889 | 0.850 |
| **deep** | 40 × 300 | 602 | 633 | 0.852 | 0.926 | 0.926 | 0.886 |
| (≈ "top 50") | 50 × 300 | 828 | 855 | 0.815 | 0.926 | 0.926 | 0.867 |

- **Latency split:** the arms take ~190 ms on stratakinesis (7.4k symbols, 27 docs, 374 facts + observations), and each reranked candidate adds ~13 ms.
- **The p50 ≤ 300 ms target with a top-50 rerank can't be met on this Mac** (master prompt §3: the user chooses). Even fast misses p50 by ~20 ms on this repo; it measured 240 ms on brain's smaller index.
- **`recall(depth=…)`** overrides the default per call, e.g. deep before a risky change.

## Docs layer (2026-11-28): 41 questions over 5 long stratakinesis docs

`eval/data/docs_eval-stratakinesis.jsonl`: `gen_docs_queries` (local qwen3.5-9b) wrote up to 10 questions per document
for ADR 0012, ADR 0011, CHANGELOG, OVERHAUL_PLAN and README of the frozen snapshot; ground truth = the section
(`doc:node`). Scored on `docs.search_nodes`, the docs arm of `recall` (`python -m brain_eval.eval_docs --summaries`).

| Section index | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| title (A) + body (B), english stemming, ts_rank | 0.439 | 0.610 | 0.805 | 0.570 |
| + one-line LLM summary per long section at weight A (113 of 375 sections) | **0.610** | **0.780** | **0.854** | **0.717** |

**Kept:** summaries join the index (`docs/summarize.py`; on demand from doc_tree, nightly ≤300 sections). **Caveat:**
the questions and the summaries come from the same model, which flatters the summaries; re-check on independently
written questions (the recall sets below are a partial check: their docs-answered rows went through the same index).

## code_context: PPR as a pool arm under the reranker (2026-11-28)

The 2026-11-22 ablation ran PPR without the reranker (it raised recall@10 but lowered MRR); the open question was
whether, under rerank, it widens the pool the reranker picks from. Same 153 queries, real pipeline (dense + rerank on):

| Arms | recall@10 | nDCG@10 | MRR | recall@50 (pool) | handled r@10 |
|---|---|---|---|---|---|
| bm25 + symbol + dense (default) | **0.935** | **0.852** | **0.825** | 0.974 | **0.784** |
| + ppr 0.35 | 0.928 | 0.840 | 0.810 | 0.974 | 0.757 |
| + ppr 0.2 | 0.928 | 0.844 | 0.815 | 0.974 | 0.757 |

**Verdict:** the pool doesn't grow (recall@50 equal) and graph neighbours displace direct hits: PPR stays off.
(Latency is omitted: other evals were running on the same GPU.)

## Recall sets for brain and graphkv (2026-11-28), and the fixes they found

`eval/data/recall_brain.jsonl`, `recall_graphkv.jsonl` (26 questions each), written by a subagent from each repo's
docs and module docstrings, every expected phrase checked against its source; stratakinesis' 27 for comparison.
Real fused pipeline, balanced preset (gate 16 × 300-char best passage). "Ceiling" = the answer is somewhere in the
arms' candidates.

| Set · stage | hit@1 | hit@3 | hit@5 | MRR | ceiling |
|---|---|---|---|---|---|
| brain · as found | 0.269 | 0.462 | 0.500 | 0.360 | 0.615 |
| brain · + plain-text docstrings, code bodies to the reranker, 12k-char docs window, config/skills docs indexed | 0.385 | 0.577 | 0.692 | 0.501 | 0.808 |
| brain · + module docstrings returned (file-level hits were dropped) | **0.462** | **0.654** | **0.808** | **0.588** | **0.923** |
| graphkv · as found | 0.731 | 0.808 | 0.808 | 0.773 | 0.962 |
| graphkv · final | 0.769 | 0.846 | 0.846 | 0.812 | 1.000 |
| stratakinesis · as found | 0.815 | 0.852 | 0.926 | 0.844 | 0.963 |
| stratakinesis · final | 0.815 | **0.889** | **0.963** | **0.858** | 0.963 |

brain's set was the weak one because brain keeps its reasons in module docstrings and NOTES/README sections longer
than the old 1.5k window, and its global rules/skills weren't indexed. Remaining brain misses are gate/rank misses
(answer in the candidates, ranked below 3); `depth='deep'` is the lever for those. graphkv lost one question's top
spot to a module docstring (MRR −0.02) while every answer is now in the candidates.

## Coverage-based test map (2026-11-28): stratakinesis

`brain coverage-map stratakinesis`: the repo's own `.venv/bin/python -m pytest -q` under pytest-cov test contexts
(`-m "not perf"`), in place, data file in brain/var. 68 s, exit 0; 1,772 tests left coverage (the rest of the 3,063
collected ran no measured line in that run, e.g. skipped); 32,560 executed lines in 275 files mapped to the tests that
ran them. The repo's own `branch = true` setting stores arcs, which the map reads as well as line bits. The working
tree is unchanged by the run (checked with git status before/after).

## Quarantine reaches observations; memory recency on the recall sets (2026-11-28)

**Defect found.** Hindsight returns observations (its consolidation of several facts) without a document id, and the
quarantine filter matched on document ids, so a quarantined retain came back through its observation. It showed up when
a recency trial moved one to the top of the brain-set query "why do heavy jobs only hold off under critical memory
pressure". After the fix (recall asks for `include.source_facts`; an observation takes the worst status of its
sources), that query's 20 observations all trace to their source documents, and the quarantined fact and its
observation are both dropped. Hindsight's reflect read the whole bank, so `reflect` now runs on the same governed recall
plus the local LLM.

**Recency: the newer of two near-equal memories first** (`recall_recency_beta`: a dated memory's score × (1 + beta ×
(date rank − 0.5)), centred so memories gain nothing over code and docs). Recall sets, balanced preset, after the fix:

| Set | beta 0 | beta 0.15 | beta 0.3 |
|---|---|---|---|
| brain 26 q | hit@1 0.46 · hit@3 0.65 · MRR 0.591 | 0.46 · 0.65 · 0.591 | 0.46 · 0.65 · 0.591 |
| graphkv 26 q | 0.77 · 0.85 · 0.811 | 0.77 · 0.85 · 0.811 | 0.77 · 0.85 · 0.811 |
| stratakinesis 27 q | 0.81 · 0.89 · 0.864 | 0.81 · 0.93 · 0.873 | 0.81 · 0.93 · 0.873 |

Before the fix, beta 0.15 cost the brain set one hit@1 (MRR 0.586 → 0.567): the leaked observation was what moved up.
Latencies in these runs (p50 ~770 ms) are not comparable with the self-eval rows: LongMemEval extraction ran alongside
(uncontended numbers: "LongMemEval knowledge-update").

## LongMemEval knowledge-update (2026-11-28/29)

Does recall put a fact's **updated** value first? 8 knowledge-update questions (seed 7) from LongMemEval-S: about 50
sessions each, most of them unrelated. Their user turns go through Hindsight's real retain pipeline (the locked LLM)
into a scratch bank, oldest first and dated; Hindsight's top 16 facts for the question are reranked by brain's
cross-encoder, and the local LLM judges each fact once: does it state the up-to-date answer? `eval/brain_eval/lme_ku.py`;
every candidate and judgment is kept (`eval/results/lme_ku_20261128-230607.json`), so `--rescore` tries other recency
strengths offline.

| Order | hit@1 | hit@3 |
|---|---|---|
| Hindsight's own | 0.25 | 0.50 |
| brain's rerank (recency off) | 0.38 | 0.88 |
| rerank + recency, beta 0.02–0.1 | 0.62 | 0.88 |
| **rerank + recency, beta 0.15–0.5** | **0.75** | 0.88 |

**Why rerank misses.** The cross-encoder scores relevance, not currency, and an old value is as relevant as its
update: "three tops from H&M" 0.9993 vs "already owns five tops" 0.9957; "5-6 hours on the sculpture" 0.9999 vs
"10-12 hours" 0.9996; Dr. Smith "every two weeks" 0.993 vs "every week" 0.928 (flips from beta 0.15). No question that
rerank got right is lost at any beta up to 0.5.

**Left.** "Baseballs added in the first three months" asks about an earlier period: the gold fact (15, July) ranks
second behind "20 in the past few months" (December) with or without recency. "Where am I staying in Hawaii" has no
fact stating it in the top 16 (the only Oahu fact, a hike, scores 0.035): an extraction or retrieval miss, not an
ordering one.

**First run, keyword-scored** (7 q, the first lme-ku self-eval row): recency hit@1 0.71 vs rerank 0.43, but keyword
overlap counted "every two weeks" as "every week" and "5-6 hours" as "10-12 hours"; an 8th question failed on an
assistant-only session (empty content, 422; now skipped). The judged run's own printout used the eval's first recency
formula (uncentred: recency hit@1 0.62); this table and its self-eval row are rescored with recall's rule
(`server.recency_factors`).

**Decision (2026-11-29): `recall_recency_beta` 0.15** in `config/brain.json`, the smallest beta that reaches 0.75.
Recall sets re-run with that config (balanced, recency off → on): brain hit@1 0.46 · hit@3 0.65 · MRR 0.586 both;
graphkv 0.77 · 0.85 · 0.811 both; stratakinesis hit@3 0.89 → 0.93, MRR 0.864 → 0.873. (The brain set's MRR moved
0.591 → 0.586 since 2026-11-28 with recency off too: the repo was reindexed.) Caveat: 8 questions, and the gain is 3
of them; the mechanism (an old value and its update score near-equal) is the reason to take it. 0 turns it off.

**Latency, nothing else running.** Recall-set p50 brain 469 · graphkv 453 · stratakinesis 446 ms (p95 ≤ 488),
against 429 · 414 · 415 on 2026-11-28. Recency costs nothing measurable (same p50 on and off); the observations'
source facts cost about 1 ms per Hindsight call (p50 145.4 → 146.4 ms, 104 calls each). The growth is Hindsight's arm:
per-bank recall 186 ms p50 inside the fused pipeline (145 ms alone), the arms 216 ms in all, against 110–135 ms on
2026-11-23. The rerank (16 × 300 chars) takes 236 ms, the status lookup 12 ms.

Scratch banks: the eval's first cleanup cancelled nothing; the leftovers and the sweep are in NOTES.md.

## Recall latency: one query embedding per recall; doc summaries at weight C (2026-11-29)

**Where the memory arms' time went.** Hindsight's trace (`trace: true`, the brain set's 26 queries, repo bank): 132 ms
of server time, 101–103 ms of it the query embedding; retrieval 13 ms, the entity list 5 ms, source facts 3 ms, date
extraction 0.1 ms. One query embedding takes 55–76 ms on oMLX, which runs concurrent requests one after another (two
at once: 112 ms; one request with both: 66 ms). `recall` searches two banks (repo + global), so it paid for the same
embedding twice, in a queue.

**Fix.** brain embeds the memory query once (instruction `memory_query`, the same text Hindsight's launch script puts
in front of a query, so brain's vector equals Hindsight's bit for bit) and passes it to both banks; Hindsight's HTTP
recall takes `query_embedding` on brain's vendored patch (PATCHES.md H1; its engine already took one for
consolidation). Recall also stops asking for Hindsight's entity list (`include.entities: null`), which brain never
reads. 158 bank recalls (every recall-set query, both banks) return identical result lists with and without the
vector. A test pins brain's instruction, model and dims to Hindsight's launch config; a vector Hindsight refuses is
dropped and the recall retried; `BRAIN_RECALL_SHARED_VECTOR=0` turns it off. Quality is identical on and off:

| Set | p50 off → on | p95 off → on |
|---|---|---|
| brain 26 q | 458–462 → 391–396 ms | 475–481 → 415–424 ms |
| graphkv 26 q | 435 → 368–370 ms | 456–460 → 381–389 ms |
| stratakinesis 27 q | 428–430 → 392–406 ms | 457–464 → 415–432 ms |

Stage split on (brain set): arms 216 → 138 ms (the one embedding 96 ms; each bank's Hindsight recall 186 → 37 ms);
rerank 238 ms, unchanged. Live through the gateway, warm: 438 ms (arms 158, rerank 260). Balanced was chosen at a
p50 of 409 ms (2026-11-23).

**Doc summaries: weight C.** The nightly job of 2026-11-29 summarised doc sections for the first time (300), and the
self-eval after it had graphkv's recall set down (MRR 0.811 → 0.72; 0.671 once its remaining sections were summarised).
Summaries had joined the docs index at the title's weight (A), chosen on the docs eval, whose questions come from the
model that writes the summaries. The same index with the summary at each weight:

| MRR | none | A (was) | B | C | D |
|---|---|---|---|---|---|
| graphkv recall 26 q | 0.811 | 0.671 | 0.773 | 0.811 | 0.811 |
| brain recall 26 q (ceiling) | 0.599 (0.923) | 0.610 (0.962) | 0.599 (0.962) | 0.599 (0.962) | 0.599 (0.923) |
| stratakinesis recall 27 q | 0.873 | 0.860 | 0.873 | 0.873 | 0.873 |
| docs eval-stratakinesis 41 q | 0.570 | 0.702 | 0.631 | 0.633 | 0.592 |

**Decision (2026-11-29): weight C** (migration 0012 rebuilt the 442 summarised sections; `docs/summarize.py` and
`docs/store.py` write C). No recall set loses anything against no summaries, the brain set keeps the ceiling gain
(one more question reachable), and the docs eval keeps about half its gain. Against A the brain set gives back one
hit@1 (0.50 → 0.46, MRR 0.610 → 0.599), and stratakinesis gets back the recency gain A had cancelled (hit@3 0.89 →
0.93). Coverage is still partial (brain 56 of 132 sections, stratakinesis 163 of 384); the weekly self-eval re-checks
once the nightly job has summarised the rest.

## oMLX memory guard (2026-12-14)

Why: on 2026-12-14 (see "System 1 on real data, on demand") oMLX unloaded `qwen3.5-9b-4bit` on its TTL while embedding requests were in flight. The engine pool skipped its settle step and kept about 7.7 GB of GPU memory. The process sat at 12.1 GB with only the 4.4 GB embedder loaded, the Mac swapped, a pytest run hung 16 minutes and code-search transactions stayed open 47 minutes. Only a restart gives that memory back.

The guard (`gateway/brain/omlx_guard.py`, a gateway background task):

- Every 2 minutes it checks whether oMLX is idle: no active, waiting or loading requests in `/api/status`, the request counter unchanged since the last check, and every model's `last_access` older than 5 minutes.
- When idle, it compares the process-tree `phys_footprint` with the sum of the loaded models' `actual_size` (`/v1/models/status`) plus 2.5 GiB of slack.
- An excess on two idle checks in a row restarts oMLX (`launchctl kickstart -k gui/$UID/com.brain.omlx`). It re-checks idleness just before, takes the heavy-job lease (so it never cuts an index or nightly run short; it skips the pressure wait, since the restart relieves pressure), and restarts at most once per 30 minutes.
- The restart is logged, recorded in `brain.jobs` as `omlx-restart`, and shown on the `omlx-guard` row of `brain doctor` with the live footprint against the loaded models.
- Thresholds can be overridden in `config/models.json` under `"omlx_guard"` (`enabled`, `check_s`, `idle_s`, `slack_gb`, `strikes`, `cooldown_s`).

Slack, measured (process tree `phys_footprint` vs loaded `actual_size`, all three models loaded, idle): 12.12 vs 11.16 GiB, and 11.89 vs 11.40 GiB a few minutes later, so a healthy server carries 0.5 to 1 GiB over its weights. 2.5 GiB leaves room for KV caches and MLX's buffer cache; the incident's excess over slack was about 5.4 GiB.

Not done: vendored oMLX is unpatched. A fix to the settle step would need a reproduction of the concurrent unload, and the restart already returns the memory 7 to 9 minutes after oMLX goes idle. Tests: `gateway/tests/test_omlx_guard.py` (decision logic on fake status and footprint values, plus the lease and kickstart path with both faked). No live restart was triggered for this entry.

## Retrieval models on demand (2026-12-05)

The user's choice: the embedder and reranker are no longer pinned. oMLX loads them on the first request and unloads each after 10 idle minutes (`ttl_seconds` 600; `brain lock-models --retrieval-ttl`). The extraction LLM keeps its 5-minute unload.

Measured on the brain repo through the MCP gateway, with an uncached query and oMLX just restarted:

| State | Stack footprint | recall (balanced) | code_context |
|---|---|---|---|
| Models unloaded (idle) | 1.9 GB | 1,931 ms (arms 1,145, rerank 768) | 0.96 s |
| Models loaded | 8.0 GB | 428 ms | 0.56 s |

- The cold cost is the load itself: about 1 s for the 4.2 GB embedder and about 0.5 s for the reranker.
- Every layer still answered on the cold call (memory 60, code 15, docs 12 items), so no request timed out. The model clients allow 60 s.
- Hooks never call the models, so their 3–8 s timeouts are unaffected.
- `brain doctor` now picks the peak budget only when an LLM is loaded; the embedder and reranker count as steady.

## Context economy, and a review of antigravity's System 1 changes (2026-12-13)

**What spent the plan window.** One stratakinesis session (`4029d705`, 96 MB transcript) ran 196 subagents through workflows. Measured from its subagent transcripts:

| | |
|---|---|
| Tool calls | 13,485, of which Bash 10,796 (grep 5,949 · head 5,330 · sed -n 3,192 · cat 1,544) and Read 837 |
| Tool output that entered subagent contexts | 112.9M characters (~28M tokens) |
| Re-reads of a file inside the same agent | 3,341 |
| Files read by many agents | session.py 79 · AGENTS.md 51 · document.py 44 · serve.py 43 · editor.js 36 |
| brain calls | about a dozen (code_context, recall, retain) |

**What changed** (`brain/economy.py`, migration 0014, hooks re-installed):
- `SubagentStart`: every subagent, workflow agents included, starts with an economy brief. It covers brain first, line ranges, no re-reads, no re-opening instruction files, and compact `path:line` reports, plus the repo slug, the test command and the files siblings already read. Verified live: a test subagent's context contained the brief.
- PreToolUse Read/Bash notes:
  - a re-read of an unchanged range in the same context;
  - a whole read of a source file over 400 lines (suggests an outline, then ranges);
  - a file 2+ other agents of the session already read;
  - 6 repo searches with no brain call.

  Each fires once per context and file. They are advisory only, because Claude Code can clear old tool results.
- PreToolUse Agent/Task/Workflow: the orchestrator gets the fan-out rules (once an hour), and the session's totals once it passes 8 subagents or 1.5M characters. Verified live.
- PostToolUse records reads (with mtime) and output volume per context in `brain.read_log` / `brain.agent_volume`.
- The global CLAUDE.md and Codex AGENTS.md gained a "Context economy" section.

**Antigravity's changes, checked** (uncommitted on 2026-12-13: System 1 decision model, `brain_prepare`, GraphKV lifecycle/sync, migration 0013):

| Check | Result |
|---|---|
| Tests | 198 passed (206 with the economy tests and one regression test) |
| `code_context` | **Broken**: `search.py` used `os` without importing it, so every search-intent query raised `NameError` (lint F821). Fixed and pinned by a test. The evals didn't catch it, because they call `rank()`, not `query()`. |
| Code eval (153 q) | nDCG@10 0.852, MRR 0.825: identical to the 2026-12-06 baseline. The indexer rewrite holds. |
| Recall sets | graphkv unchanged. stratakinesis hit@1 0.78 → 0.74, ceiling 0.96 → 1.00. brain hit@3 0.69 → 0.61, MRR 0.60 → 0.58 (its index now includes the uncommitted new modules). |
| System 1 in `code_context` search | +770 ms per query (p50 503 → 1,270 ms) and the intent changed on 0 of 8 queries. **Off by default now** (`BRAIN_SYS1_SEARCH=1` turns it on). |
| System 1 worker auth | Accepted predict/reload/unload without a token: the token file it read doesn't exist. It now reads `BRAIN_TOKEN` from `config/secrets.env` (401 without it; the gateway's calls still work). |
| `brain_prepare` coverage | `sufficient (0.92)` means "fresh spans exist for the named targets", not full coverage. Its directive said "skip redundant reads"; it now says to use those spans and read only the ranges you'll edit. |
| Token-savings benchmark (`workflow_bench_*.json`) | Simulated, not measured: the "vanilla" agent's 123k tokens run in 20 ms. Not evidence of savings. |
| System 1 accuracy | Measured on a synthetic 160-item set built by the same change: intent 0.85, GraphKV op 0.55, requires-memory 0.74. The `NO_MEMORY_REQUIRED` route skips memory entirely, so about 1 in 4 wrong "needs memory" calls can drop context. |
| RAM | System 1 is always resident (2.7 GB). `brain doctor` RAM **FAIL**: 12.01 GB steady vs the 12 GB budget, 18.9 GB sum of peaks vs 18. |
| Disk | 4 decision models downloaded (~15 GB in the HF cache); 1 is configured. |

## System 1 on real data, on demand (2026-12-14)

All of this was measured under the new benchmarking rule:
- coding finished and tests passed first;
- `brain pause`, with `brain quiet-check` reporting 74–75% memory free;
- each measurement run by a cheap (haiku) subagent with a fixed script;
- `brain resume` afterwards.

**On demand.** The worker loads the model on the first request and unloads it after `idle_unload_s` (600, in `config/system1.json`).

| State | Footprint | Latency (one question) |
|---|---|---|
| Idle, nothing loaded | 0.04 GB | — |
| First call (loads the model) | 2.77 GB | 1,377 ms |
| Warm | 2.77 GB | p50 109 ms, max 113 ms |
| After unload | 0.26 GB | — |

The idle unload was also verified on its own timer: with a 40 s TTL, the model left after 120 s and the footprint went from 2.7 GB to 0.3 GB.

**Routing on real queries** (`brain_eval.route_real`): 81 distinct queries agents actually sent to recall, code_context and brain_prepare. Every one wanted retrieval.

| | Value |
|---|---|
| Plans that skip every arm (unguarded) | **26 of 81 (32%)**, confidence 0.33–0.72, 18 of them escalated. One was a bare symbol name, `_after_tool`. |
| Wrong skips with the guard (no pruning below confidence 0.85 or when escalated) | **0** |
| Mean confidence · escalation rate | 0.52 · 47% |
| Latency (4 questions, in-process) | load 1.1 s, p50 762 ms, p95 812 ms |

The guard (`router.guard_plan`) is in `brain_prepare`. System 1's answer stays in the packet as advice.

**Brief scope** (`brain_eval.brief_scope`): can a subagent's brief predict how much it will read? Tested on 247 real subagents (128M characters); "expensive" means the top quartile, ≥ 464k characters.

| Scorer | AUROC (expensive) | Spearman (scope vs chars) | Flagged | Precision of flags (base rate 0.25) | ms/brief |
|---|---|---|---|---|---|
| Heuristic (anchors) | 0.32 | +0.15 | 34% | 0.19 | 0.3 |
| System 1 | 0.35 | +0.09 | 56% | 0.19 | 574 |

Both scorers are below chance. Briefs that name more files and lines lead to *more* reading, because detailed briefs are the big implementation tasks: how much an agent reads follows its task size, not how vague its brief is. The open-ended-brief note is therefore **off by default** (`brief_scope_scorer` in `config/brain.json`); the fan-out rules and session totals stay.

**Not tuned further.** StartLux's head (letter-token readout) has no training code here, and the only labels it was evaluated on are synthetic. On real data the lever was the guard, not more training. A real labelled set would come from `route_real` rows judged against what the agent used next (`brain.evidence_use`).

**Memory pressure found along the way.** oMLX held 12.1 GB with only the 4.4 GB embedder loaded. A 9B unload at 05:54 hit concurrent embedding requests ("settle indeterminate under concurrent activity") and never released about 7.7 GB. The Mac swapped, and oMLX stopped answering: a test run hung 16 minutes on it, and two code-search transactions sat open for 47 minutes. `brain pause`/`resume` cleared it, taking the Mac from 24% to 75% memory free. Not fixed yet: a guard that restarts oMLX when its footprint far exceeds its loaded models while idle.

## Self-eval (automatic: `brain eval all --record`, weekly in the nightly job)

| Date | Suite | Set | Result | p50 / p95 ms |
|---|---|---|---|---|
| 2026-11-28 | code | eval-stratakinesis 153 q | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 · route 1.00 | 123.9 / 532.0 |
| 2026-11-28 | recall | brain 26 q (balanced) | hit@1 0.46 · hit@3 0.65 · MRR 0.59 · ceiling 0.92 | 429 / 455 |
| 2026-11-28 | recall | graphkv 26 q (balanced) | hit@1 0.77 · hit@3 0.85 · MRR 0.81 · ceiling 1.00 | 414 / 431 |
| 2026-11-28 | recall | stratakinesis 27 q (balanced) | hit@1 0.81 · hit@3 0.89 · MRR 0.86 · ceiling 0.96 | 415 / 426 |
| 2026-11-28 | docs | eval-stratakinesis 41 q | hit@1 0.61 · hit@3 0.78 · MRR 0.72 (summaries ablation: MRR 0.71, 113/375 summarised) | 1.9 / - |
| 2026-11-28 | usage | last 7 d, 3 of 3 retrievals judgeable | used@1 0.00 · used@3 0.00 · used@any 0.00 · MRR 0.00, 3 misses | - |
| 2026-11-28 | lme-ku | LongMemEval-S knowledge-update, 7 q (keyword-scored: overcounts, see "LongMemEval knowledge-update") | hindsight hit@1 0.29 hit@3 0.43 · rerank hit@1 0.43 hit@3 0.86 · recency hit@1 0.71 hit@3 0.86 | - |
| 2026-11-29 | lme-ku | LongMemEval-S knowledge-update, 8 q (~50 sessions each, user turns; LLM-judged; recency beta 0.15, rescored with recall's rule) | hindsight hit@1 0.25 hit@3 0.50 · rerank hit@1 0.38 hit@3 0.88 · recency hit@1 0.75 hit@3 0.88 | - |
| 2026-11-29 | code | eval-stratakinesis 153 q | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 · route 1.00 | 174.9 / 742.0 |
| 2026-11-29 | recall | brain 26 q (balanced) | hit@1 0.50 · hit@3 0.73 · MRR 0.61 · ceiling 0.96 | 566 / 589 |
| 2026-11-29 | recall | graphkv 26 q (balanced) | hit@1 0.65 · hit@3 0.81 · MRR 0.72 · ceiling 1.00 | 548 / 565 |
| 2026-11-29 | recall | stratakinesis 27 q (balanced) | hit@1 0.81 · hit@3 0.89 · MRR 0.86 · ceiling 0.96 | 558 / 584 |
| 2026-11-29 | docs | eval-stratakinesis 41 q | hit@1 0.58 · hit@3 0.78 · MRR 0.70 | 2.0 / - |
| 2026-11-29 | usage | last 7 d, 6 of 7 retrievals judgeable | used@1 0.50 · used@3 0.50 · used@any 0.50 · MRR 0.50, 3 misses | - |
| 2026-12-06 | code | eval-stratakinesis 153 q | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 · route 1.00 | 172.7 / 1238.8 |
| 2026-12-06 | recall | brain 26 q (balanced) | hit@1 0.46 · hit@3 0.69 · MRR 0.60 · ceiling 0.92 | 428 / 452 |
| 2026-12-06 | recall | graphkv 26 q (balanced) | hit@1 0.77 · hit@3 0.89 · MRR 0.82 · ceiling 1.00 | 387 / 402 |
| 2026-12-06 | recall | stratakinesis 27 q (balanced) | hit@1 0.78 · hit@3 0.89 · MRR 0.84 · ceiling 0.96 | 420 / 443 |
| 2026-12-06 | docs | eval-stratakinesis 41 q | hit@1 0.54 · hit@3 0.63 · MRR 0.63 | 2.3 / - |
| 2026-12-06 | usage | last 7 d, 34 of 40 retrievals judgeable | used@1 0.32 · used@3 0.47 · used@any 0.59 · MRR 0.41, 14 misses | - |
| 2026-12-15 | code | eval-stratakinesis 153 q | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 · route 1.00 | 141.1 / 528.4 |
| 2026-12-15 | recall | brain 26 q (balanced) | hit@1 0.39 · hit@3 0.58 · MRR 0.52 · ceiling 0.89 | 442 / 469 |
| 2026-12-15 | recall | graphkv 26 q (balanced) | hit@1 0.77 · hit@3 0.89 · MRR 0.82 · ceiling 1.00 | 401 / 419 |
| 2026-12-15 | recall | stratakinesis 27 q (balanced) | hit@1 0.78 · hit@3 0.89 · MRR 0.84 · ceiling 1.00 | 422 / 445 |
| 2026-12-15 | docs | eval-stratakinesis 41 q | hit@1 0.54 · hit@3 0.63 · MRR 0.63 | 2.4 / - |
| 2026-12-15 | usage | last 7 d, 40 of 70 retrievals judgeable | used@1 0.30 · used@3 0.53 · used@any 0.55 · MRR 0.41, 18 misses | - |
| 2026-12-15 | usage | code_context aliases off vs on, 23 real queries | used@1 0.48 vs 0.48 · used@any 0.56 vs 0.56 | - |
| 2026-12-23 | code | eval-stratakinesis 153 q | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 · route 1.00 | 139.9 / 526.8 |
| 2026-12-23 | recall | brain 26 q (balanced) | hit@1 0.39 · hit@3 0.58 · MRR 0.52 · ceiling 0.89 | 446 / 460 |
| 2026-12-23 | recall | graphkv 26 q (balanced) | hit@1 0.77 · hit@3 0.89 · MRR 0.82 · ceiling 1.00 | 399 / 415 |
| 2026-12-23 | recall | stratakinesis 27 q (balanced) | hit@1 0.74 · hit@3 0.89 · MRR 0.82 · ceiling 1.00 | 427 / 446 |
| 2026-12-23 | docs | eval-stratakinesis 41 q | hit@1 0.54 · hit@3 0.63 · MRR 0.63 | 3.0 / - |
| 2026-12-23 | usage | last 7 d, 3 of 5 retrievals judgeable | used@1 0.67 · used@3 0.67 · used@any 0.67 · MRR 0.67, 1 misses | - |
