# EVAL — results tables

Every change to models, patches or fusion weights gets a row. Harness: `eval/brain_eval/` (run with `~/brain/.venvs/brain/bin/python -m brain_eval.<module>`); raw JSON in `eval/results/` (gitignored jsonl, committed json summaries).

## Datasets

| Set | Source | Size | Ground truth | Status |
|---|---|---|---|---|
| `code_stratakinesis` | ~/stratakinesis snapshot (HEAD 95aacd3 + working tree, see `eval/data/raw/stratakinesis/SNAPSHOT.txt`), scip-python 0.6.8 | ~170 queries over 5,256 symbol chunks | SCIP symbol keys | generating; hand-check sample pending with you |
| memory (synthetic multi-session + LongMemEval subset) | — | — | memory ids, current-vs-superseded | not started |
| docs | 3–5 long docs (you to choose) | ~50 | doc-tree node ids | not started |

Query types (code): `locate` (LLM, no identifiers), `handled` (LLM, "where is … handled"), `callers` (template, GT = production callers via SCIP calls), `symbol` (template identifier lookup).
