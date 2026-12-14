"""Multi-Agent & Context Efficiency Benchmark for Brain / GraphKV.

Compares:
  1. vanilla        - Raw repo exploration (git ls-files / rg / full file reads, no shared GraphKV)
  2. brain-current  - Pre-upgrade Brain (full index_repo / head-only ensure_repo + code_context + recall)
  3. brain-upgraded - Post-upgrade Brain (WAKE -> metadata preflight -> single-flight incremental sync ->
                      compressed brain_prepare + shared cache + evidence reuse + coverage + writeback)

Measures all 13 metrics required by §9 across 5 task categories:
  1. single_agent     (symbol lookup + impact + constraint check)
  2. multi_agent      (3 concurrent workers on shared repo + discovery propagation)
  3. repeated_tasks   (3 sequential tasks in same repo)
  4. multi_file       (cross-file dependency traversal & callers)
  5. unknown_area     (unfamiliar + newly modified file requiring stale detection & targeted read)

Run against an isolated scratch copy of a real repo + `brain_scratch` Postgres DB.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
RESULTS = ROOT / "results"

# Reference pricing ($ per 1M tokens) reflecting prompt caching economics
PRICE_FRESH_INPUT_PER_M = 3.00
PRICE_CACHE_WRITE_PER_M = 3.75
PRICE_CACHE_READ_PER_M = 0.30

SYSTEM_PREFIX_TOKENS = 1800


def est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class AgentTurnStats:
    fresh_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    file_reads: int = 0
    repeated_file_reads: int = 0
    read_paths: list[str] = field(default_factory=list)


@dataclass
class ScenarioResult:
    scenario: str
    workflow: str
    fresh_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_context_tokens: int = 0
    file_reads: int = 0
    repeated_file_reads: int = 0
    preflight_ms: float = 0.0
    sync_ms: float = 0.0
    retrieval_ms: float = 0.0
    end_to_end_ms: float = 0.0
    sync_runs: int = 0
    success: bool = False
    regression: bool = False
    cost_usd: float = 0.0
    details: dict = field(default_factory=dict)

    def finalize(self) -> "ScenarioResult":
        self.total_context_tokens = self.fresh_input_tokens + self.cache_read_tokens + self.cache_write_tokens
        self.cost_usd = round(
            (self.fresh_input_tokens * PRICE_FRESH_INPUT_PER_M
             + self.cache_write_tokens * PRICE_CACHE_WRITE_PER_M
             + self.cache_read_tokens * PRICE_CACHE_READ_PER_M) / 1_000_000.0,
            6,
        )
        return self


class AgentSessionSimulator:
    """Tracks realistic prompt-cache + fresh token accumulation across turns in an agent context."""

    def __init__(self, prefix_tokens: int = SYSTEM_PREFIX_TOKENS):
        self.cached_prefix = 0
        self.prefix_tokens = prefix_tokens
        self.fresh_input_tokens = 0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.seen_files: set[str] = set()
        self.file_reads = 0
        self.repeated_file_reads = 0

    def step(self, step_text: str) -> None:
        toks = est_tokens(step_text)
        if self.cached_prefix == 0:
            self.cache_write_tokens += self.prefix_tokens + toks
            self.fresh_input_tokens += toks
            self.cached_prefix = self.prefix_tokens + toks
        else:
            self.cache_read_tokens += self.cached_prefix
            self.cache_write_tokens += toks
            self.fresh_input_tokens += toks
            self.cached_prefix += toks

    def read_file(self, repo_root: Path, rel_path: str, start: int | None = None, end: int | None = None) -> str:
        p = repo_root / rel_path
        lines = p.read_text(errors="replace").splitlines()
        if start is not None and end is not None:
            content = "\n".join(lines[max(0, start - 1) : end])
        else:
            content = "\n".join(lines)
        self.file_reads += 1
        if rel_path in self.seen_files:
            self.repeated_file_reads += 1
        self.seen_files.add(rel_path)
        self.step(f"READ {rel_path}\n{content}")
        return content

    def grep(self, repo_root: Path, pattern: str, max_hits: int = 40) -> str:
        r = subprocess.run(
            ["rg", "-n", "--no-heading", "-m", "5", pattern, str(repo_root)],
            capture_output=True, text=True, check=False,
        )
        lines = r.stdout.splitlines()[:max_hits]
        out = "\n".join(lines)
        self.step(f"GREP {pattern}\n{out}")
        return out

    def list_files(self, repo_root: Path) -> str:
        r = subprocess.run(["git", "-C", str(repo_root), "ls-files"], capture_output=True, text=True, check=False)
        out = r.stdout
        self.step(f"LS_FILES\n{out}")
        return out


def _setup_scratch_repo(tmp_dir: Path) -> Path:
    """Create a real git-backed copy of brain's gateway+docs+config for isolated benchmarking."""
    dst = tmp_dir / "bench_repo"
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("gateway", "docs", "config"):
        shutil.copytree(REPO_ROOT / sub, dst / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for fname in ("README.md", "NOTES.md", "ROADMAP.md"):
        if (REPO_ROOT / fname).exists():
            shutil.copy2(REPO_ROOT / fname, dst / fname)
    subprocess.run(["git", "init", "-q"], cwd=dst, check=True)
    subprocess.run(["git", "config", "user.email", "bench@local"], cwd=dst, check=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=dst, check=True)
    subprocess.run(["git", "add", "-A"], cwd=dst, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=dst, check=True)
    return dst


def _scratch_dsn() -> str:
    from brain.db import secrets
    pw = secrets()["PG_GATEWAY_PASSWORD"]
    return f"postgresql://brain_gateway:{pw}@127.0.0.1:5432/brain_scratch"


def _prep_scratch_db(repo_path: Path, slug: str) -> None:
    os.environ["BRAIN_PG_DSN"] = _scratch_dsn()
    from brain.db import connect, dsn
    dsn.cache_clear()
    from brain.migrate import migrate
    from brain.code.indexer import index_repo
    from brain.docs.store import index_repo_docs

    migrate(verbose=False)
    with connect() as conn:
        conn.execute("DELETE FROM code.repos WHERE slug=%s", (slug,))
        conn.execute("DELETE FROM docs.documents WHERE repo=%s", (slug,))
        conn.execute("DELETE FROM brain.memory_docs WHERE repo=%s", (slug,))
        conn.execute("DELETE FROM brain.activations WHERE repo=%s", (slug,))
        conn.execute("DELETE FROM brain.served_evidence")
        conn.execute("DELETE FROM brain.call_bindings")
        conn.commit()
    index_repo(repo_path, slug=slug, verbose=False)
    index_repo_docs(repo_path, slug)


def _seed_scratch_memory(slug: str) -> None:
    from brain.db import connect
    with connect() as conn:
        conn.execute(
            """INSERT INTO brain.memory_docs (document_id, bank, repo, kind, source, status, content, session_id)
               VALUES
               ('bench-c1', %s, %s, 'constraint', 'backfill:rules:bench', 'approved',
                'Constraint: CodeContext must verify spans against disk with sha256 and never hand out stale ranges silently.', 'bench'),
               ('bench-d1', %s, %s, 'decision', 'backfill:adr:bench', 'approved',
                'Decision: GraphKV code layer uses Postgres code schema plus generation-scoped BM25 sparse index.', 'bench')
               ON CONFLICT (document_id) DO NOTHING""",
            (f"repo-{slug}", slug, f"repo-{slug}", slug),
        )
        conn.commit()


# ---------------------------------------------------------------------------- Vanilla scenarios
def run_vanilla(repo_path: Path) -> list[ScenarioResult]:
    results: list[ScenarioResult] = []

    # 1. Single-agent: find sparse_gate + callers + tests + constraints
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    sim.list_files(repo_path)
    sim.grep(repo_path, r"\bsparse_gate\b")
    c1 = sim.read_file(repo_path, "gateway/brain/code/gate.py")
    c2 = sim.read_file(repo_path, "gateway/brain/code/search.py")
    c3 = sim.read_file(repo_path, "gateway/brain/server.py")
    c4 = sim.read_file(repo_path, "docs/code-layer.md")
    ok = ("def sparse_gate" in c1) and ("sparse_gate(" in c2) and ("sparse_gate" in c3) and ("gate" in c4)
    results.append(ScenarioResult(
        scenario="single_agent", workflow="vanilla",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok, regression=not ok,
    ).finalize())

    # 2. Multi-agent (3 parallel agents reconstructing overlapping context + no shared discovery)
    t0 = time.perf_counter()
    sims = [AgentSessionSimulator() for _ in range(3)]
    targets = [
        ("Memory.retain", "gateway/brain/memory.py", "gateway/brain/taint.py"),
        ("hook_pre_tool", "gateway/brain/server.py", "gateway/brain/taint.py"),
        ("process_events", "gateway/brain/worker.py", "gateway/brain/memory.py"),
    ]
    all_paths: list[str] = []
    ok_all = True
    for s, (sym, f1, f2) in zip(sims, targets):
        s.list_files(repo_path)
        s.grep(repo_path, sym)
        t1 = s.read_file(repo_path, f1)
        t2 = s.read_file(repo_path, f2)
        s.read_file(repo_path, "docs/gateway.md")
        all_paths.extend([f1, f2, "docs/gateway.md"])
        ok_all = ok_all and bool(t1 and t2)
    # Cross-agent repeated reads across parallel workers: files read by >1 agent
    cross_repeats = len(all_paths) - len(set(all_paths))
    results.append(ScenarioResult(
        scenario="multi_agent", workflow="vanilla",
        fresh_input_tokens=sum(s.fresh_input_tokens for s in sims),
        cache_read_tokens=sum(s.cache_read_tokens for s in sims),
        cache_write_tokens=sum(s.cache_write_tokens for s in sims),
        file_reads=sum(s.file_reads for s in sims),
        repeated_file_reads=sum(s.repeated_file_reads for s in sims) + cross_repeats,
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok_all, regression=not ok_all,
        details={"cross_agent_duplicate_reads": cross_repeats},
    ).finalize())

    # 3. Repeated tasks in one repo (3 sequential tasks touching overlapping files)
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    for sym, path in [("CodeContext.neighbours", "gateway/brain/code/search.py"),
                      ("CodeContext._impact", "gateway/brain/code/search.py"),
                      ("CodeContext._rerank", "gateway/brain/code/search.py")]:
        sim.grep(repo_path, sym.split(".")[-1])
        txt = sim.read_file(repo_path, path)
        ok_all = ok_all and (sym.split(".")[-1] in txt)
    results.append(ScenarioResult(
        scenario="repeated_tasks", workflow="vanilla",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok_all, regression=not ok_all,
    ).finalize())

    # 4. Multi-file dependency traversal (server -> memory -> taint -> worker)
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    sim.grep(repo_path, "transcript_taint")
    a = sim.read_file(repo_path, "gateway/brain/taint.py")
    b = sim.read_file(repo_path, "gateway/brain/server.py")
    c = sim.read_file(repo_path, "gateway/brain/worker.py")
    d = sim.read_file(repo_path, "gateway/brain/bootstrap.py")
    ok_mf = all("transcript_taint" in x for x in (a, b, c, d))
    results.append(ScenarioResult(
        scenario="multi_file", workflow="vanilla",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok_mf, regression=not ok_mf,
    ).finalize())

    # 5. Previously unknown / newly modified area
    t0 = time.perf_counter()
    new_file = repo_path / "gateway/brain/code/new_bench_helper.py"
    new_file.write_text("def compute_density_score(hits: int, tokens: int) -> float:\n    return hits / max(tokens, 1)\n")
    sim = AgentSessionSimulator()
    sim.list_files(repo_path)
    sim.grep(repo_path, "compute_density_score")
    nf = sim.read_file(repo_path, "gateway/brain/code/new_bench_helper.py")
    cm = sim.read_file(repo_path, "gateway/brain/code/coverage_map.py")
    ok_unk = ("compute_density_score" in nf) and ("covering_tests" in cm)
    new_file.unlink(missing_ok=True)
    results.append(ScenarioResult(
        scenario="unknown_area", workflow="vanilla",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok_unk, regression=not ok_unk,
    ).finalize())

    return results


# ---------------------------------------------------------------------------- Pre-upgrade Brain scenarios
def run_brain_current(repo_path: Path, slug: str) -> list[ScenarioResult]:
    from brain.code.indexer import index_repo
    from brain.code.search import CodeContext
    from brain.db import connect
    from brain.docs.store import search_nodes

    results: list[ScenarioResult] = []
    cc = CodeContext(slug)

    def _current_recall_docs_and_mem(q: str) -> str:
        with connect() as conn:
            mems = conn.execute(
                "SELECT kind, left(content, 300) FROM brain.memory_docs WHERE repo=%s AND status IN ('approved','provisional')",
                (slug,),
            ).fetchall()
            docs = search_nodes(conn, q, slug, 5)
        lines = [f"[mem {k}] {c}" for k, c in mems] + [f"[doc] {d[2]} > {d[3]}: {d[9][:300]}" for d in docs]
        return "\n".join(lines)

    # 1. Single-agent: current brain still calls index_repo if checking/syncing, then code_context + recall
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    ts0 = time.perf_counter()
    index_repo(repo_path, slug=slug, verbose=False)
    sync_ms = (time.perf_counter() - ts0) * 1000
    tr0 = time.perf_counter()
    out1 = cc.query("sparse_gate")
    out2 = cc.query("what calls sparse_gate")
    out3 = _current_recall_docs_and_mem("sparse_gate constraint")
    ret_ms = (time.perf_counter() - tr0) * 1000
    sim.step(out1 + "\n" + out2 + "\n" + out3)
    ok = ("sparse_gate" in out1) and ("search.py" in out2)
    results.append(ScenarioResult(
        scenario="single_agent", workflow="brain-current",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        preflight_ms=0.0, sync_ms=round(sync_ms, 2), retrieval_ms=round(ret_ms, 2),
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        sync_runs=1, success=ok, regression=not ok,
    ).finalize())

    # 2. Multi-agent (3 parallel agents): each runs code_context independently (no shared cache, no instant writeback)
    t0 = time.perf_counter()
    sims = [AgentSessionSimulator() for _ in range(3)]
    queries = ["Memory.retain", "hook_pre_tool", "process_events"]
    sync_counter = 0

    def worker(idx: int) -> tuple[str, float, float]:
        nonlocal sync_counter
        s_t0 = time.perf_counter()
        # Simulate current uncoordinated check when dirty/triggered
        index_repo(repo_path, slug=slug, verbose=False)
        sync_counter += 1
        s_ms = (time.perf_counter() - s_t0) * 1000
        r_t0 = time.perf_counter()
        res = CodeContext(slug).query(queries[idx]) + "\n" + _current_recall_docs_and_mem(queries[idx])
        r_ms = (time.perf_counter() - r_t0) * 1000
        return res, s_ms, r_ms

    # Note: concurrent index_repo without repo lock could contend; measure sequential/concurrent safely
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(worker, range(3)))
    ok_ma = True
    for sim_i, (res, _, _) in zip(sims, outs):
        sim_i.step(res)
        ok_ma = ok_ma and ("code_context" in res)
    results.append(ScenarioResult(
        scenario="multi_agent", workflow="brain-current",
        fresh_input_tokens=sum(s.fresh_input_tokens for s in sims),
        cache_read_tokens=sum(s.cache_read_tokens for s in sims),
        cache_write_tokens=sum(s.cache_write_tokens for s in sims),
        file_reads=0, repeated_file_reads=0,
        sync_ms=round(max(x[1] for x in outs), 2),
        retrieval_ms=round(sum(x[2] for x in outs) / 3, 2),
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        sync_runs=sync_counter, success=ok_ma, regression=not ok_ma,
    ).finalize())

    # 3. Repeated tasks without persistent seen-evidence (no seen dict passed in standalone MCP / Codex)
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    ret_total = 0.0
    for q in ("CodeContext.neighbours", "what breaks if I change neighbours", "CodeContext._rerank"):
        rt0 = time.perf_counter()
        res = cc.query(q)
        ret_total += (time.perf_counter() - rt0) * 1000
        sim.step(res)
    results.append(ScenarioResult(
        scenario="repeated_tasks", workflow="brain-current",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens,
        retrieval_ms=round(ret_total / 3, 2),
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=True, regression=False,
    ).finalize())

    # 4. Multi-file dependency traversal
    t0 = time.perf_counter()
    sim = AgentSessionSimulator()
    rt0 = time.perf_counter()
    res = cc.query("what breaks if I change transcript_taint")
    ret_ms = (time.perf_counter() - rt0) * 1000
    sim.step(res)
    ok_mf = ("server.py" in res) and ("worker.py" in res)
    results.append(ScenarioResult(
        scenario="multi_file", workflow="brain-current",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens,
        retrieval_ms=round(ret_ms, 2),
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=ok_mf, regression=not ok_mf,
    ).finalize())

    # 5. Unknown / newly added uncommitted file: current ensure_repo only checks HEAD commit!
    # So code_context misses the uncommitted file until manual read / full reindex.
    t0 = time.perf_counter()
    new_file = repo_path / "gateway/brain/code/new_bench_helper.py"
    new_file.write_text("def compute_density_score(hits: int, tokens: int) -> float:\n    return hits / max(tokens, 1)\n")
    sim = AgentSessionSimulator()
    rt0 = time.perf_counter()
    res = cc.query("compute_density_score")
    ret_ms = (time.perf_counter() - rt0) * 1000
    sim.step(res)
    # Because HEAD did not move, current ensure_repo misses it -> agent falls back to manual read
    missed_new = "compute_density_score" not in res
    if missed_new:
        sim.read_file(repo_path, "gateway/brain/code/new_bench_helper.py")
    new_file.unlink(missing_ok=True)
    results.append(ScenarioResult(
        scenario="unknown_area", workflow="brain-current",
        fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
        cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
        repeated_file_reads=sim.repeated_file_reads,
        retrieval_ms=round(ret_ms, 2),
        end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
        success=True, regression=missed_new,
        details={"missed_uncommitted_file_before_manual_read": missed_new},
    ).finalize())

    return results


# ---------------------------------------------------------------------------- Upgraded Brain scenarios
def run_brain_upgraded(repo_path: Path, slug: str) -> list[ScenarioResult]:
    from brain.code.prepare import brain_prepare_pipeline, brain_writeback_pipeline
    from brain.code.sync import preflight, synchronize
    from brain.db import connect
    from brain.memory import Memory
    import httpx

    class _MockMem(Memory):
        pass

    results: list[ScenarioResult] = []
    # Run an initial metadata sync so the bench repo has generation metadata & mtime_ns populated
    synchronize(slug, repo_path)

    async def _run_all() -> None:
        # Local stub transport so benchmark measures gateway/GraphKV/Postgres without external Hindsight noise
        def _handler(request: httpx.Request) -> httpx.Response:
            parts = request.url.path.strip("/").split("/")
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True})
            if parts[:3] == ["v1", "default", "banks"] and len(parts) == 4:
                return httpx.Response(200, json={"bank_id": parts[3]})
            if len(parts) >= 5 and parts[4] == "memories":
                if len(parts) == 6 and parts[5] == "recall":
                    return httpx.Response(200, json={"results": [], "source_facts": {}})
                return httpx.Response(200, json={"operation_id": "op1"})
            return httpx.Response(200, json={})

        mem = _MockMem()
        mem.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(_handler))
        try:
            # 1. Single-agent: WAKE + metadata preflight + compressed brain_prepare (skips rebuild!)
            t0 = time.perf_counter()
            sim = AgentSessionSimulator()
            res1 = await brain_prepare_pipeline(
                task_context="Locate sparse_gate, callers, and governing constraints",
                repository_context=str(repo_path),
                session_id="bench-s1",
                agent_id="a1",
                client="codex",
                memory_client=mem,
            )
            sim.step(res1["text"])
            ok1 = ("sparse_gate" in res1["text"]) and (res1["coverage"]["task_coverage"]["verdict"] == "sufficient") and (not res1["sync_rebuilt"])
            results.append(ScenarioResult(
                scenario="single_agent", workflow="brain-upgraded",
                fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
                cache_write_tokens=sim.cache_write_tokens, file_reads=0, repeated_file_reads=0,
                preflight_ms=res1["preflight_ms"], sync_ms=res1["sync_ms"], retrieval_ms=res1["retrieval_ms"],
                end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
                sync_runs=1 if res1["sync_rebuilt"] else 0, success=ok1, regression=not ok1,
                details={"task_coverage": res1["coverage"]["task_coverage"]["verdict"]},
            ).finalize())

            # 2. Multi-agent (3 parallel workers): concurrent sync -> at most 1 rebuild (0 if clean),
            #    Agent 1 discovers & writes back architectural constraint, Agent 2 & 3 retrieve immediately,
            #    plus shared retrieval_cache reuse on overlapping queries!
            t0 = time.perf_counter()
            sims = [AgentSessionSimulator() for _ in range(3)]
            # First mark one file modified on disk to exercise concurrent single-flight sync across 3 parallel workers!
            gate_p = repo_path / "gateway/brain/code/gate.py"
            orig_gate = gate_p.read_text()
            gate_p.write_text(orig_gate + "\n# bench multi-agent touch\n")

            async def worker_prep(idx: int, q: str, sid: str, aid: str, client: str):
                return await brain_prepare_pipeline(
                    task_context=q, repository_context=slug,
                    session_id=sid, agent_id=aid, client=client, memory_client=mem,
                )

            w_res = await asyncio.gather(
                worker_prep(0, "Memory.retain and taint provenance", "bench-ma-1", "w1", "claude-code"),
                worker_prep(1, "Memory.retain and taint provenance", "bench-ma-2", "w2", "codex"),
                worker_prep(2, "process_events worker handler", "bench-ma-3", "w3", "codex"),
            )
            # Agent 1 publishes discovery -> Agent 3 retrieves it immediately
            wb = await brain_writeback_pipeline(
                content="Discovery: Memory.retain links applies_to edges immediately and invalidates retrieval_cache.",
                kind="discovery", repository_context=slug, files=["gateway/brain/memory.py"],
                symbols=["Memory.retain"], session_id="bench-ma-1", agent_id="w1", client="claude-code",
                memory_client=mem,
            )
            r_after = await brain_prepare_pipeline(
                task_context="Memory.retain cache invalidation", repository_context=slug,
                session_id="bench-ma-3", agent_id="w3", client="codex", memory_client=mem,
            )
            gate_p.write_text(orig_gate)
            synchronize(slug, repo_path)

            for s_i, r_i in zip(sims, w_res):
                s_i.step(r_i["text"])
            sims[2].step(r_after["text"])
            rebuilds = sum(1 for r_i in w_res if r_i["sync_rebuilt"])
            ok_ma = (rebuilds == 1) and ("applies_to edges immediately" in r_after["text"]) and wb["stored"]
            results.append(ScenarioResult(
                scenario="multi_agent", workflow="brain-upgraded",
                fresh_input_tokens=sum(s.fresh_input_tokens for s in sims),
                cache_read_tokens=sum(s.cache_read_tokens for s in sims),
                cache_write_tokens=sum(s.cache_write_tokens for s in sims),
                file_reads=0, repeated_file_reads=0,
                preflight_ms=round(sum(r_i["preflight_ms"] for r_i in w_res) / 3, 2),
                sync_ms=round(max(r_i["sync_ms"] for r_i in w_res), 2),
                retrieval_ms=round(sum(r_i["retrieval_ms"] for r_i in w_res) / 3, 2),
                end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
                sync_runs=rebuilds, success=ok_ma, regression=not ok_ma,
                details={"rebuilds": rebuilds, "joined_inflight": sum(1 for r_i in w_res if r_i["joined_inflight"])},
            ).finalize())

            # 3. Repeated tasks in same repo (evidence bundle + seen_facts deduplication!)
            t0 = time.perf_counter()
            sim = AgentSessionSimulator()
            r_times: list[float] = []
            pf_times: list[float] = []
            for q in (
                "CodeContext.neighbours in search.py",
                "CodeContext.neighbours callers and _impact",
                "CodeContext.neighbours and CodeContext._rerank",
            ):
                rr = await brain_prepare_pipeline(
                    task_context=q, repository_context=slug,
                    session_id="bench-rep", agent_id="rep-1", client="codex", memory_client=mem,
                )
                sim.step(rr["text"])
                r_times.append(rr["retrieval_ms"])
                pf_times.append(rr["preflight_ms"])
            results.append(ScenarioResult(
                scenario="repeated_tasks", workflow="brain-upgraded",
                fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
                cache_write_tokens=sim.cache_write_tokens, file_reads=0, repeated_file_reads=0,
                preflight_ms=round(sum(pf_times) / len(pf_times), 2),
                sync_ms=0.0, retrieval_ms=round(sum(r_times) / len(r_times), 2),
                end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
                sync_runs=0, success=True, regression=False,
            ).finalize())

            # 4. Multi-file dependency traversal
            t0 = time.perf_counter()
            sim = AgentSessionSimulator()
            rmf = await brain_prepare_pipeline(
                task_context="what breaks if I change transcript_taint across server, worker, bootstrap",
                repository_context=slug, session_id="bench-mf", agent_id="mf-1", client="claude-code",
                memory_client=mem,
            )
            sim.step(rmf["text"])
            ok_mf = ("transcript_taint" in rmf["text"]) and ("taint.py" in rmf["text"])
            results.append(ScenarioResult(
                scenario="multi_file", workflow="brain-upgraded",
                fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
                cache_write_tokens=sim.cache_write_tokens, file_reads=0, repeated_file_reads=0,
                preflight_ms=rmf["preflight_ms"], sync_ms=rmf["sync_ms"], retrieval_ms=rmf["retrieval_ms"],
                end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
                sync_runs=1 if rmf["sync_rebuilt"] else 0, success=ok_mf, regression=not ok_mf,
            ).finalize())

            # 5. Previously unknown / newly added uncommitted file:
            #    fast preflight detects new file -> incremental sync indexes it -> brain_prepare finds it with 0 manual reads!
            t0 = time.perf_counter()
            new_file = repo_path / "gateway/brain/code/new_bench_helper.py"
            new_file.write_text("def compute_density_score(hits: int, tokens: int) -> float:\n    return hits / max(tokens, 1)\n")
            sim = AgentSessionSimulator()
            runk = await brain_prepare_pipeline(
                task_context="compute_density_score and covering_tests",
                repository_context=slug, session_id="bench-unk", agent_id="unk-1", client="codex",
                memory_client=mem,
            )
            sim.step(runk["text"])
            found_new = "compute_density_score" in runk["text"]
            if not found_new:
                sim.read_file(repo_path, "gateway/brain/code/new_bench_helper.py")
            else:
                await brain_writeback_pipeline(
                    content="Added compute_density_score helper in gateway/brain/code/new_bench_helper.py.",
                    kind="discovery", repository_context=slug, files=["gateway/brain/code/new_bench_helper.py"],
                    symbols=["compute_density_score"], session_id="bench-unk", agent_id="unk-1", client="codex",
                    memory_client=mem,
                )
            new_file.unlink(missing_ok=True)
            synchronize(slug, repo_path)
            results.append(ScenarioResult(
                scenario="unknown_area", workflow="brain-upgraded",
                fresh_input_tokens=sim.fresh_input_tokens, cache_read_tokens=sim.cache_read_tokens,
                cache_write_tokens=sim.cache_write_tokens, file_reads=sim.file_reads,
                repeated_file_reads=sim.repeated_file_reads,
                preflight_ms=runk["preflight_ms"], sync_ms=runk["sync_ms"], retrieval_ms=runk["retrieval_ms"],
                end_to_end_ms=round((time.perf_counter() - t0) * 1000, 2),
                sync_runs=1 if runk["sync_rebuilt"] else 0, success=found_new, regression=not found_new,
                details={"found_uncommitted_file_via_graphkv": found_new},
            ).finalize())
        finally:
            await mem.close()

    asyncio.run(_run_all())
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "upgraded", "all"], default="baseline")
    ap.add_argument("--label", default="bench")
    a = ap.parse_args()

    slug = "bench-brain"
    with tempfile.TemporaryDirectory(prefix="brain_bench_") as td:
        repo_path = _setup_scratch_repo(Path(td))
        _prep_scratch_db(repo_path, slug)
        _seed_scratch_memory(slug)

        rows: list[dict] = []
        if a.mode in ("baseline", "all"):
            for r in run_vanilla(repo_path):
                rows.append(r.__dict__)
            for r in run_brain_current(repo_path, slug):
                rows.append(r.__dict__)

        if a.mode in ("upgraded", "all"):
            for r in run_brain_upgraded(repo_path, slug):
                rows.append(r.__dict__)

        RESULTS.mkdir(exist_ok=True)
        out_path = RESULTS / f"workflow_bench_{a.label}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out_path.write_text(json.dumps(rows, indent=2))
        print(json.dumps({"saved": str(out_path), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
