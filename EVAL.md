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
