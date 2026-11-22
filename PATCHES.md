# PATCHES — every source change to vendored projects

Format per patch: what, why, eval delta (quality / latency / RAM), how to rebase.
Refactors that are behaviour-neutral by construction say so and show the test that proves it.

## graphkv (Aqwerty321/GraphKV-Engine) — branch `brain/code-layer`, base `master@8bd7b2c`

| # | Commit | What | Why | Eval delta | Rebase notes |
|---|---|---|---|---|---|
| G1 | `0e037c0` | Pin `mcp>=1.10,<2` in `mcp-server/requirements.txt` and `search_requirements.txt` | mcp 2.x renamed `FastMCP` → `MCPServer`; fresh installs of the unpinned dep fail at import. Upstream bug, not brain-specific. | n/a (bug fix: server didn't start) | Trivial; drop if upstream migrates to mcp 2.x API. |
| G2 | `59c8c26` | `tests/python/test_core_characterization.py` + golden | Pins outputs of ~30 pure helpers on a fixture git repo with frozen time, so refactors are provably behaviour-neutral. | n/a (tests only) | Regenerate golden with `GRAPHKV_UPDATE_GOLDEN=1` only when a behaviour change is intended. |
| G3 | `58da03e` | Move 55 pure helpers + 29 constants from `mcp-server/server.py` into `graphkv_core/` (proof, source, symbols, git, traces, failure_memory, association, intent); root `pyproject.toml` | brain-gateway reuses evidence proofs, symbol ranges, trace parsing, failure memory, test association without pulling docker/nats/mcp. | **Behaviour-neutral**: golden test unchanged; planted mutation caught; all 9 MCP tools register. | If upstream edits a moved helper in `server.py`, re-apply the edit to the matching `graphkv_core/*.py` (module map in the commit message). |

Known upstream issue found (not yet patched): `compiler_diagnostics` does not parse TypeScript `tsc` output (`file:line:col - error TSxxxx`); pinned as-is by G2. Will be fixed as its own patch with a test.
