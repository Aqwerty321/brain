# Brain System 1 Decision Engine

Local single-pass System 1 decision service integrated into Brain to handle high-frequency routing, intent classification, bounded GraphKV selection, supersession triage, and escalation without autoregressive LLM calls.

## 1. Architecture Overview

Brain preserves a thin, fast CLI/gateway venv (`.venvs/brain`) while isolating Apple Silicon MLX inference inside a dedicated persistent local HTTP worker (`.venvs/omlx/bin/python -m brain.system1.worker` on `127.0.0.1:8011`, launchd label `com.brain.system1`):

```
Claude Code / Codex / Antigravity
        │  MCP (brain_prepare, brain_decide, code_context, brain_graph_query)
        ▼
  brain-gateway (:7777, .venvs/brain)
        ├─► System1DecisionEngine (:8011, .venvs/omlx, single Metal thread)
        │     ├─► intent (20 classes) + graphkv_op (10 classes) + decision (6) + requires_memory
        │     ├─► confidence, near-tie margin, none_probability OOD alarm, escalation policy
        │     └─► fail-open deterministic heuristic fallback on worker outage/timeout
        ├─► validate_graphkv_policy (bounded op validator: never allows raw graph dumps)
        └─► GraphKV / Postgres 18 / Hindsight / oMLX (skipped cleanly on NO_MEMORY_REQUIRED)
```

Key properties:
- **Zero cloud/external calls**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, loopback `127.0.0.1:8011` protected by `X-Brain-Token`.
- **Single model residence & warm-up**: loaded once at worker startup, warmed on a synthetic pass, single dedicated Metal thread (`ThreadPoolExecutor(1)`).
- **Text-only strictness**: `StartLuxMLXBackend(..., text_only=True)` loads only `language_model.*` parameters via `mlx_lm.utils.load_model(..., strict=False)` — skipping the 297 `vision_tower.*` BF16 tensors (`0 MB` vision weights resident).
- **Neural Engine / Core ML note**: Both candidates are Qwen3.5 hybrid architectures mixing 24 recurrent Gated DeltaNet (`linear_attention`) layers and 8 full-attention layers. Apple Silicon GPU/Metal via MLX (`mlx 0.32.4`) executes Gated DeltaNet + 4-bit/8-bit affine kernels natively; PyTorch MPS lacks DeltaNet kernels and Core ML conversion of dynamic hybrid recurrent layers adds conversion/maintenance complexity with no local runtime advantage, so MLX is used as the default local backend.

## 2. Candidate Model Comparison

Evaluated on an **Apple M6 (24 GB unified memory, macOS 27.2.1)** in isolated subprocesses over identical Brain-specific held-out benchmarks (`eval/data/system1/eval.jsonl`, `n=160` balanced across 20 intents; `robustness.jsonl`, `n=79`; option-order permutation `n=20`; calibration fit separately on `train_calib.jsonl`, `n=100`).

### Checkpoint Verification & Provenance
- **Kev-4B (`jaredpalmer/kev`)**:
  - Official release: `jaredpalmer/kev-4b` (Apache-2.0; rank-16 LoRA + fp32 `PointerHead` on `Qwen/Qwen3.5-4B-Base`, `T=2.41`). `jaredpalmer/kev`'s native `kev/mlx_model.py` only supports BF16/FP32 on MLX (`~15.9 GB` merge peak, `~8.4 GB` steady — targeting 32 GB+ Macs).
  - Evaluated MLX quantized builds: community/ecosystem conversions **`AbstractFramework/kev-4b-mlx-4bit`** (Apache-2.0, `base_model: jaredpalmer/kev-4b`, `0` vision tensors, mixed 4-bit g32 + 120 linear_attn tensors at 8-bit) and **`AbstractFramework/kev-4b-mlx-8bit`** (Apache-2.0, `249` 8-bit g64 tensors).
- **StartLux-4B Instant (`StartLuxLabs/StartLux-Decision`)**:
  - Official MLX releases: **`startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit`** (Apache-2.0, 4-bit g64 text + bundled vision weights) and **`startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-8bit`** (Apache-2.0, 8-bit g64), using single-pass bidirectional prompt attention on full-attention layers + letter-token logit readout + native `none_probability` (`"None of the above"`).

### Measured Benchmark Results (`eval/results/system1_comparison_all4.json`)

| Metric | StartLux-4B Instant 4-bit (`text_only`) | StartLux-4B Instant 8-bit (`text_only`) | Kev-4B Mixed 4-bit (`AbstractFramework`) | Kev-4B 8-bit (`AbstractFramework`) |
|---|---:|---:|---:|---:|
| **Weighted Score** | 76.67 | **77.21** | 58.76 | 57.66 |
| **Intent Acc (20-way)** | **0.8500** | 0.8250 | 0.7688 | 0.7688 |
| **Intent Macro F1** | **0.8398** | 0.8116 | 0.7555 | 0.7561 |
| **Hard-Boundary Intent Acc** | **0.8182** | **0.8182** | 0.6818 | 0.6818 |
| **GraphKV Op Acc (10-way)** | 0.5500 | **0.5687** | 0.4688 | 0.4625 |
| **Agent Decision Acc (6-way)** | **0.7812** | 0.7438 | 0.3875 | 0.4062 |
| **Requires Memory Acc (binary)** | 0.7438 | **0.7875** | 0.5125 | 0.5563 |
| **Intent ECE (raw)** | 0.0832 | **0.0662** | 0.3244 | 0.3156 |
| **Intent Brier (multiclass)** | 0.2634 | **0.2482** | 0.4547 | 0.4495 |
| **Automation Cov @ >=95% Acc** | 0.5312 | **0.6250** | 0.4500 | 0.4313 |
| **OOD `none_probability` AUROC** | 0.9965 | **0.9984** | 0.9613 | 0.9668 |
| **Clean Eval False-None (>=0.2)** | **0.0000** | **0.0000** | 0.0875 | 0.0688 |
| **Paraphrase Agreement / Acc** | 0.90 / 0.95 | 0.90 / 0.95 | 0.85 / 0.90 | 0.90 / 0.95 |
| **Option-Order Invariance** | **0.85** | **0.85** | 0.75 | 0.75 |
| **Long-Context Intent Acc / p50** | 0.80 / 4,042 ms | 0.80 / 4,135 ms | **1.00 / 1,952 ms** | **1.00 / 2,144 ms** |
| **Load Time** | 2,174 ms | 1,343 ms | **686 ms** | 818 ms |
| **Warm Latency p50 / p95 (4 qs)** | **750.7 / 806.2 ms** | 789.4 / 817.6 ms | 1,199.7 / 1,260.9 ms | 1,212.5 / 1,305.3 ms |
| **Process RSS After Load / Peak** | **902 / 1,357 MB** | 2,170 / 2,840 MB | 3,166 / 3,254 MB | 4,704 / 4,718 MB |
| **MLX Active / Peak Memory** | **2,258 / 3,046 MB** | 4,263 / 5,010 MB | 2,995 / 5,030 MB | 4,267 / 6,303 MB |

*Notes*:
- Warm latencies above measure **all 4 questions per item** (`intent` + `graphkv_op` + `decision` + `requires_memory`), ~188 ms per forward pass on StartLux 4-bit. Because Instant models use bidirectional prompt attention, each question executes its own forward pass, whereas Kev caches a single shared state prefix (making Kev faster only when state length exceeds ~1,500+ tokens).
- `StartLux-4B Instant 4-bit` (`text_only=True`) is selected as the default production model for Brain because it wins Intent & Decision accuracy (`85.0%` / `78.1%`) within **2.26 GB active / 3.05 GB peak** MLX memory — leaving comfortable headroom inside Brain's `BUDGET_STEADY_GB = 12.0` / `BUDGET_PEAK_GB = 18.0` alongside Postgres (1.07 GB), Hindsight (0.30 GB), embedder, and reranker on a 24 GB Mac. `StartLux-4B Instant 8-bit` stays a 1-line swap in `config/system1.json` when higher GraphKV calibration or `qwen3.5-9b-4bit` is unloaded.

### Held-Out Calibration (`eval/data/system1/train_calib.jsonl`, n=100)
- `startlux-4b-instant-4bit-text`: raw acc `0.83`, raw ECE `0.0618` -> fitted `T=1.15`, **calibrated ECE `0.0341`**, `confidence_threshold=0.518` (`cov@90%=0.90`), `best_memory_prob_threshold=0.30` (`rmem_acc=0.80`).
- `startlux-4b-instant-8bit-text`: raw acc `0.87`, raw ECE `0.0653` -> `T=0.85`, `confidence_threshold=0.528`, `best_memory_prob_threshold=0.48` (`rmem_acc=0.85`).
- `kev-4b-mixed-4bit`: raw acc `0.75`, raw ECE `0.1133` -> `T=1.15`, calibrated ECE `0.1004`, `confidence_threshold=0.598`.

## 3. Integration Points in Brain

1. **`System1DecisionEngine` (`gateway/brain/system1/engine.py`)**:
   - Unified `.predict(input_text, available_context, task_type, available_actions)` and async `.apredict(...)`.
   - Returns `{intent, decision, confidence, scores, requires_memory, graphkv_operation, requires_escalation, reason_code, model, latency_ms, details}`.
2. **First-stage pre-routing in `brain_prepare` (`gateway/brain/code/prepare.py`)**:
   - Classifies request + `conversation_context` **before** running GraphKV/Postgres/Hindsight queries.
   - Runs `validate_graphkv_policy(...)` (`gateway/brain/system1/router.py`): enforces explicit file/symbol safety overrides (`explicit_code_target`), non-empty context guard (`empty_conversation_context`), and safe fail-open on uncertainty (`escalated_safe_retrieval`).
   - Generic `NO_MEMORY_REQUIRED` / valid `EXISTING_CONTEXT_SUFFICIENT` requests bypass code, Hindsight, and doc scans completely (`skipped_retrieval=True`, `retrieval_ms=0.0`).
3. **Supersession pre-triage (`gateway/brain/supersede.py`)**:
   - High-confidence rule pairs resolve directly via System 1 `task_type="supersede_check"`, only escalating uncertain pairs to the 9B extraction LLM (`qwen3.5-9b-4bit`).
4. **Code search fallback disambiguation (`gateway/brain/code/search.py`)**:
   - When deterministic structural regexes fall back to `"search"`, `_classify_with_system1` disambiguates `definition` / `callers` / `impact` safely when `BRAIN_SYS1_SEARCH=1`.
5. **MCP & HTTP surface (`gateway/brain/server.py`)**:
   - Added `brain_decide` MCP tool and `/v1/system1/{health,predict}` gateway routes; updated Claude Code (`CLAUDE.global.md`), Codex (`AGENTS.global.md`), and Antigravity (`brain` plugin) instructions.

## 4. Failure & Escalation Behaviour

System 1 never blocks Brain or returns unguarded drops:
- **`OUT_OF_DISTRIBUTION`**: `none_probability >= 0.20` or `decision == "ABSTAIN"` -> escalates cleanly.
- **`LOW_CONFIDENCE` / `NEAR_TIE`**: confidence below calibrated threshold (`0.52`) or top-2 margin `< 0.08` -> escalates & triggers safe retrieval inside `brain_prepare`.
- **`AMBIGUOUS_INTENT` / `COMPLEX_SYNTHESIS`**: `CLARIFICATION_REQUIRED` or `CONTEXT_SUMMARISATION` -> flags `requires_escalation=True`.
- **`HIGH_CONSEQUENCE`**: `MEMORY_DELETE` / `MEMORY_UPDATE` below `0.75` intent confidence -> escalates.
- **`SYSTEM1_UNAVAILABLE`**: worker stopped, disabled, or past `timeout_ms=5000` -> deterministic lexical fallback (`heuristic-fallback`) with `requires_escalation=True` and safe retrieval inside repositories.

## 5. Operations, Configuration & Reproducing Benchmarks

- **Configuration**: `config/system1.json` (versioned schema; swap `model_id` / `family` + run `bin/brain system1-reload`).
- **Service management**: `bin/brain install` installs `launchd/com.brain.system1.plist`, updates Claude Code / Codex / Antigravity hooks & rules; `bin/brain system1-status`, `bin/brain system1-reload`, `bin/brain doctor`.
- **Reproduce dataset, calibration & benchmarks**:
  ```bash
  .venvs/brain/bin/python eval/brain_eval/build_system1_dataset.py
  HF_HUB_OFFLINE=1 .venvs/omlx/bin/python eval/brain_eval/bench_system1.py --compare \
    --models startlux-4b-instant-4bit-text startlux-4b-instant-8bit-text kev-4b-mixed-4bit kev-4b-8bit \
    --label full-startlux4bit
  HF_HUB_OFFLINE=1 .venvs/omlx/bin/python eval/brain_eval/calibrate_system1.py \
    --kind startlux --model-id startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit --label startlux4
  ```

## 6. Known Limitations

- Single-pass `RESEARCH` vs `EXPLANATION` and `GRAPH_TRAVERSAL` vs `GRAPH_QUERY` remain subtle boundaries (~0.22–0.77 F1 on `RESEARCH` because research prompts resemble code explanation prompts); `validate_graphkv_policy` compensates by still retrieving code + docs for `EXPLANATION`.
- 4-bit StartLux-4B Instant processes each of the 4 questions in a multi-question bundle separately (~188 ms/question) because bidirectional prompt attention prevents prefix reuse across questions.
- Long contexts >2k tokens scale linearly (`~4.0s` for 4 bidirectional passes on 4-bit StartLux vs `~2.0s` on Kev-4B); `system1` caps `max_state_tokens=8192` and truncates context inputs cleanly to 6,000 chars (`timeout_ms=5000`).
