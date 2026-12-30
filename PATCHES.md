# PATCHES — every source change to vendored projects

Format per patch: what, why, eval delta (quality / latency / RAM), how to rebase.
Refactors that are behaviour-neutral by construction say so and show the test that proves it.

## graphkv (Aqwerty321/GraphKV-Engine) — branch `brain/code-layer`, base `master@8bd7b2c`

| # | Commit | What | Why | Eval delta | Rebase notes |
|---|---|---|---|---|---|
| G1 | `0e037c0` | Pin `mcp>=1.10,<2` in `mcp-server/requirements.txt` and `search_requirements.txt` | mcp 2.x renamed `FastMCP` → `MCPServer`; fresh installs of the unpinned dep fail at import. Upstream bug, not brain-specific. | n/a (bug fix: server didn't start) | Trivial; drop if upstream migrates to mcp 2.x API. |
| G2 | `59c8c26` | `tests/python/test_core_characterization.py` + golden | Pins outputs of ~30 pure helpers on a fixture git repo with frozen time, so refactors are provably behaviour-neutral. | n/a (tests only) | Regenerate golden with `GRAPHKV_UPDATE_GOLDEN=1` only when a behaviour change is intended. |
| G3 | `58da03e` | Move 55 pure helpers + 29 constants from `mcp-server/server.py` into `graphkv_core/` (proof, source, symbols, git, traces, failure_memory, association, intent); root `pyproject.toml` | brain-gateway reuses evidence proofs, symbol ranges, trace parsing, failure memory, test association without pulling docker/nats/mcp. | **Behaviour-neutral**: golden test unchanged; planted mutation caught; all 9 MCP tools register. | If upstream edits a moved helper in `server.py`, re-apply the edit to the matching `graphkv_core/*.py` (module map in the commit message). |
| G4 | `639b399` | `graphkv_core/scip_reader.py` + generated `scip_pb2` (scip.proto v0.10.0) + unit tests | Indexer-precise symbols and edges for the Postgres code layer, replacing regex/substring extraction. | stratakinesis: 8.4k symbols / 42k edges in 1.0 s; `Mesh.star` 5 true call sites vs 19 grep matches. Retrieval delta measured in Phase 4. | New files only; no upstream conflict surface. |
| G5 | `6ef5d87` | `scip_reader.py`: a symbol's parent must be wider than it, or as wide and named as its owner; two tests | A C++ file compiled twice with a renamed function gives the same lines two symbols, and each became the other's parent. `qualified_name` then looped and the nightly job grew to 129 GB (2026-12-30). brain's `qualified_name` now also stops on a repeated key. | Same parents on every other index on disk (18 compared); 8 cycles → 0 on the one that had them. | Published 2026-12-30 to GraphKV-Engine `master` as `452593b`. Touches `read_graph`'s parent pass and `_innermost` only. |

**Published 2026-12-25** to GraphKV-Engine `master`: G1 `8b817d8`, G2 `d744d7e`, G3 `bef5ed9`, G4 `26af5d8`. Same code, with explicit imports in `server.py` instead of a star import, and the SCIP license added. brain still runs its own `brain/code-layer` branch, so the hashes in the table are that branch's.

Known upstream issue found (not yet patched): `compiler_diagnostics` does not parse TypeScript `tsc` output (`file:line:col - error TSxxxx`); pinned as-is by G2. Will be fixed as its own patch with a test.

## omlx (jundot/omlx), base `main@8d2c9c62`

| # | Commit | What | Why | Eval delta | Status |
|---|---|---|---|---|---|
| O1 | `261dfb76` (branch `brain/rerank-batch`) | Qwen3-Reranker: score all docs in one right-padded batch (shared-prefix KV tiled) | Reranking dominated `code_context` latency | 1.1–1.2× faster only (compute-bound); 0.6B bf16 scores drift ≤ 0.087, top-10 order changed on 18/40 queries | **Reverted** (patch rule: no meaningful gain + unstable rankings). Checkout is back on `main`; the branch is kept for the record |

## hindsight (vectorize-io/hindsight) — branch `brain/recall-query-embedding`, base `main@62a03bfc9`

| # | Commit | What | Why | Eval delta | Rebase notes |
|---|---|---|---|---|---|
| H1 | `adc28dcdb` | HTTP recall accepts `query_embedding` (the query-side vector of `query`) and passes it to the engine's existing `_query_embedding`; a vector of the wrong dimension is a 400 | brain recalls one query over two banks: Hindsight embedded it once per bank, and oMLX runs concurrent embeddings one after another | recall p50 −22…−71 ms on the three recall sets (arms 216 → 138 ms); result lists identical on 158 bank recalls (EVAL.md 2026-11-29) | One field and one keyword argument in `api/http.py`. If lost, brain's vector is ignored (an unknown field) or refused (brain retries without it): only the speed-up goes. |

Upstream (checked 2026-12-25, `main@fc7ea87f`): the patch still applies cleanly and HTTP recall still has no such field. Hindsight does not accept pull requests from outside its team (its CONTRIBUTING.md), so the route upstream is a feature request: [hindsight#7892](https://github.com/hindsightai/hindsight/issues/7892).
