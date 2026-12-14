"""Comprehensive tests for the upgraded GraphKV multi-agent lifecycle:
WAKE -> PREFLIGHT -> SYNCHRONIZE (single-flight + atomic generations) -> RETRIEVE -> COVERAGE -> WRITEBACK.
Uses temporary git/plain repos and unique `pytest-gkvl-*` slugs cleaned up after each test.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import httpx
import pytest

from brain import server
from brain.code import indexer, prepare, sync
from brain.db import connect
from brain.memory import Memory


class _StubHindsight:
    def __init__(self):
        self.banks: set[str] = set()
        self.docs: dict[str, dict] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if parts[:3] == ["v1", "default", "banks"] and len(parts) == 4:
            bank = parts[3]
            if request.method == "GET":
                return httpx.Response(200 if bank in self.banks else 404, json={})
            if request.method == "PUT":
                self.banks.add(bank)
                return httpx.Response(200, json={"bank_id": bank})
        if len(parts) >= 5 and parts[4] == "memories" and request.method == "POST":
            if len(parts) == 6 and parts[5] == "recall":
                return httpx.Response(200, json={"results": [], "source_facts": {}})
            body = json.loads(request.content)
            for it in body["items"]:
                self.docs[it["document_id"]] = it
            return httpx.Response(200, json={"operation_id": "op1"})
        if len(parts) == 6 and parts[4] == "documents" and request.method == "DELETE":
            return httpx.Response(200 if self.docs.pop(parts[5], None) else 404, json={})
        return httpx.Response(404, json={})


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        },
    )


@pytest.fixture
def sample_repo(tmp_path: Path):
    root = tmp_path / f"gkvl_repo_{uuid.uuid4().hex[:6]}"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "node_modules/fake").mkdir(parents=True)
    (root / "pkg/__init__.py").write_text("")
    (root / "pkg/core.py").write_text(
        "def compute_score(x: int, y: int) -> int:\n"
        '    """Compute weighted score."""\n'
        "    return x * 2 + y\n\n"
        "def caller_fn(v: int) -> int:\n"
        "    return compute_score(v, 10)\n"
    )
    (root / "tests/test_core.py").write_text(
        "from pkg.core import compute_score\n\n"
        "def test_compute_score():\n"
        "    assert compute_score(3, 4) == 10\n"
    )
    (root / ".env.example").write_text("API_KEY=placeholder\n")
    (root / "pkg/logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    (root / "pkg/gen_pb2.py").write_text("# -*- coding: utf-8 -*-\nGENERATED = 1\n")
    (root / "node_modules/fake/index.js").write_text("module.exports = {};\n")
    (root / "pkg/broken_link.py").symlink_to(root / "pkg/does_not_exist.py")
    (root / "pkg/outside_link.py").symlink_to(Path("/etc/hosts"))

    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")

    slug = f"pytest-gkvl-{uuid.uuid4().hex[:8]}"
    yield root, slug

    with connect() as c:
        c.execute("DELETE FROM brain.retrieval_cache WHERE repo=%s", (slug,))
        c.execute("DELETE FROM brain.agent_sessions WHERE repo=%s", (slug,))
        c.execute("DELETE FROM brain.memory_docs WHERE repo=%s", (slug,))
        c.execute("DELETE FROM brain.events WHERE scope=%s", (f"repo-{slug}",))
        c.execute("DELETE FROM brain.activations WHERE repo=%s", (slug,))
        for t in ("code.manifest_exclusions", "code.generations", "code.edges", "code.chunks", "code.symbols", "code.files", "code.repos"):
            c.execute(f"DELETE FROM {t} WHERE {'slug' if t == 'code.repos' else 'repo'}=%s", (slug,))
    shutil.rmtree(indexer.VAR / "scip" / slug, ignore_errors=True)
    shutil.rmtree(indexer.bm25_path(slug).parent, ignore_errors=True)


def test_wake_preflight_manifest_and_exclusions(sample_repo):
    root, slug = sample_repo
    rep = indexer.index_repo(root, slug=slug, verbose=False)
    assert rep.generation == 1
    assert rep.files_excluded >= 4  # binary, generated, node_modules, symlinks

    # WAKE resolves slug, root, and subdirectory
    id_slug = sync.resolve_repository(slug)
    id_path = sync.resolve_repository(str(root))
    id_sub = sync.resolve_repository(str(root / "pkg"))
    assert id_slug and id_path and id_sub
    assert id_slug.slug == id_path.slug == id_sub.slug == slug
    assert id_slug.active_generation == 1

    # Healthy metadata-only preflight is fast and needs no rebuild
    pf = sync.preflight(slug, root)
    assert pf.healthy and not pf.needs_sync and pf.sync_mode == "none"
    assert pf.coverage.total_inventoried == pf.coverage.represented
    assert pf.coverage.failed == 0

    # Touching mtime without changing content does NOT trigger rebuild
    core_p = root / "pkg/core.py"
    os.utime(core_p, None)
    pf_touch = sync.preflight(slug, root)
    assert pf_touch.healthy and not pf_touch.needs_sync and pf_touch.sync_mode == "none"

    # Hidden config is indexed; exclusions are explicit and auditable in DB
    with connect() as c:
        kinds = dict(c.execute("SELECT path, file_kind FROM code.files WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchall())
        excls = dict(c.execute("SELECT path, reason FROM code.manifest_exclusions WHERE repo=%s", (slug,)).fetchall())
    assert kinds[".env.example"] == "hidden_config"
    assert excls["pkg/logo.png"] == "binary_ext"
    assert excls["pkg/gen_pb2.py"].startswith("generated:")
    assert excls["node_modules/fake/index.js"] == "exclude_dir:node_modules"
    assert excls["pkg/broken_link.py"] == "broken_symlink"
    assert excls["pkg/outside_link.py"] == "symlink_outside"


def test_incremental_rename_new_delete_and_single_flight(sample_repo):
    root, slug = sample_repo
    sync.synchronize(slug, root)

    # Modify one file, rename one, add one
    (root / "pkg/added.py").write_text("def extra_helper(n: int) -> int:\n    return n + 42\n")
    (root / "pkg/core.py").write_text(
        "def compute_score(x: int, y: int) -> int:\n"
        '    """Compute weighted score v2."""\n'
        "    return x * 3 + y\n\n"
        "def caller_fn(v: int) -> int:\n"
        "    return compute_score(v, 10)\n"
    )

    pf = sync.preflight(slug, root)
    assert pf.needs_sync and pf.sync_mode == "incremental"
    assert "pkg/added.py" in pf.new_files
    assert "pkg/core.py" in pf.modified_files

    # 5 concurrent callers trigger ONLY 1 rebuild; all receive generation 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(lambda _: sync.synchronize(slug, root), range(5)))

    rebuilt_count = sum(1 for r in results if r.rebuilt)
    joined_count = sum(1 for r in results if r.joined_inflight)
    assert rebuilt_count == 1
    assert joined_count == 4
    assert {r.generation for r in results} == {2}

    # Subsequent healthy sync skips rebuilding entirely
    r_clean = sync.synchronize(slug, root)
    assert not r_clean.rebuilt and r_clean.sync_mode == "none" and r_clean.generation == 2

    # Rename detection
    shutil.move(str(root / "pkg/added.py"), str(root / "pkg/renamed_helper.py"))
    r_ren = sync.synchronize(slug, root)
    assert r_ren.generation == 3
    with connect() as c:
        row = c.execute(
            "SELECT renamed_from, indexing_status FROM code.files WHERE repo=%s AND path='pkg/renamed_helper.py' AND valid_to IS NULL",
            (slug,),
        ).fetchone()
    assert row == ("pkg/added.py", "represented")


def test_failed_generation_never_exposes_partial_state(sample_repo, monkeypatch):
    root, slug = sample_repo
    res1 = sync.synchronize(slug, root)
    assert res1.generation == 1

    (root / "pkg/added_fail.py").write_text("def boom():\n    return 1\n")

    def _fail_bm25(*_args, **_kwargs):
        raise RuntimeError("simulated BM25 failure mid-sync")

    monkeypatch.setattr(indexer.BM25Index, "build", _fail_bm25)
    with pytest.raises(RuntimeError, match="simulated BM25 failure"):
        sync.synchronize(slug, root, force=True)

    # Published active_generation MUST stay at intact generation 1
    with connect() as c:
        active_gen, sync_st = c.execute("SELECT active_generation, sync_status FROM code.repos WHERE slug=%s", (slug,)).fetchone()
        g2_status = c.execute("SELECT status FROM code.generations WHERE repo=%s AND generation=2", (slug,)).fetchone()
    assert active_gen == 1 and sync_st == "ready"
    assert g2_status == ("failed",)


def test_prepare_coverage_cache_reuse_and_writeback(sample_repo):
    root, slug = sample_repo
    sync.synchronize(slug, root)

    fake = _StubHindsight()
    mem = Memory()
    mem.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(fake.handler))

    async def scenario():
        try:
            # 1. Agent A (Codex) runs brain_prepare on a known symbol -> SUFFICIENT coverage
            p1 = await prepare.brain_prepare_pipeline(
                task_context="Understand compute_score in pkg/core.py",
                repository_context=str(root),
                session_id="codex-s1",
                agent_id="worker-1",
                client="codex",
                memory_client=mem,
            )
            assert p1["repo"] == slug
            assert p1["coverage"]["repository_coverage"]["status"] == "complete"
            assert p1["coverage"]["task_coverage"]["verdict"] == "sufficient"
            assert "compute_score" in p1["text"]
            assert "COVERAGE=SUFFICIENT" in p1["text"]

            # 2. Agent B (Claude Code) asks identical query -> shared retrieval_cache hit!
            p2 = await prepare.brain_prepare_pipeline(
                task_context="Understand compute_score in pkg/core.py",
                repository_context=slug,
                session_id="claude-s1",
                agent_id="worker-2",
                client="claude-code",
                memory_client=mem,
            )
            assert p2["cache_hit"] is True

            # 3. Same agent A repeats query -> evidence bundle reference instead of repeating full body
            p1_repeat = await prepare.brain_prepare_pipeline(
                task_context="Understand compute_score in pkg/core.py",
                repository_context=slug,
                session_id="codex-s1",
                agent_id="worker-1",
                client="codex",
                memory_client=mem,
            )
            assert "unchanged in context" in p1_repeat["text"]

            # 4. Agent A writes back a discovery -> immediately visible to Agent B, deduplicated on repeat
            wb1 = await prepare.brain_writeback_pipeline(
                content="Constraint: compute_score must keep 2*x+y weighting for downstream calibration in pkg/core.py.",
                kind="constraint",
                repository_context=slug,
                files=["pkg/core.py"],
                symbols=["compute_score"],
                session_id="codex-s1",
                agent_id="worker-1",
                client="codex",
                memory_client=mem,
            )
            assert wb1["stored"] and wb1["status"] == "provisional" and not wb1["taint"]

            wb_dup = await prepare.brain_writeback_pipeline(
                content="Constraint: compute_score must keep 2*x+y weighting for downstream calibration in pkg/core.py.",
                kind="constraint",
                repository_context=slug,
                files=["pkg/core.py"],
                symbols=["compute_score"],
                session_id="claude-s1",
                agent_id="worker-2",
                client="claude-code",
                memory_client=mem,
            )
            assert wb_dup["deduplicated"] is True and wb_dup["document_id"] == wb1["document_id"]

            # Agent B sees Agent A's constraint immediately on brain_prepare
            p3 = await prepare.brain_prepare_pipeline(
                task_context="Modify compute_score calibration",
                repository_context=slug,
                session_id="claude-s2",
                agent_id="worker-3",
                client="claude-code",
                memory_client=mem,
            )
            assert "downstream calibration" in p3["text"]

            # 5. Missing target triggers PARTIAL / INSUFFICIENT coverage with exact missing gap
            p_miss = await prepare.brain_prepare_pipeline(
                task_context="Inspect pkg/nonexistent_module.py and missing_symbol_xyz",
                repository_context=slug,
                session_id="codex-s1",
                agent_id="worker-1",
                client="codex",
                memory_client=mem,
            )
            assert p_miss["coverage"]["task_coverage"]["verdict"] in ("partial", "insufficient")
            assert any("nonexistent_module.py" in g for g in p_miss["coverage"]["task_coverage"]["missing_gaps"])
        finally:
            await mem.close()

    asyncio.run(scenario())


def test_mcp_surface_and_wake_nudge(sample_repo):
    root, slug = sample_repo
    sync.synchronize(slug, root)
    tools = {t.name for t in server.mcp._tool_manager.list_tools()}
    assert {"brain_prepare", "brain_writeback", "brain_status", "brain_sync", "brain_graph_query",
            "code_context", "recall", "retain", "reflect", "doc_tree", "doc_read", "forget", "review"} <= tools

    sid = f"pytest-wake-{uuid.uuid4().hex[:8]}"
    try:
        # Read before waking Brain -> once-per-session WAKE nudge
        r1 = asyncio.run(server.hook_pre_tool({
            "session_id": sid, "cwd": str(root), "tool_name": "Read",
            "tool_input": {"file_path": str(root / "pkg/core.py")},
        }))
        ctx1 = json.loads(r1.body)["hookSpecificOutput"]["additionalContext"]
        assert "WAKE protocol" in ctx1

        # Calling brain_prepare marks session woken -> no further wake nudge on Read
        asyncio.run(server.hook_pre_tool({
            "session_id": sid, "cwd": str(root), "tool_name": "mcp__brain__brain_prepare",
            "tool_input": {"task_context": "compute_score", "repository_context": slug},
        }))
        r2 = asyncio.run(server.hook_pre_tool({
            "session_id": sid, "cwd": str(root), "tool_name": "Read",
            "tool_input": {"file_path": str(root / "tests/test_core.py")},
        }))
        assert not r2.body
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.kv WHERE k IN (%s, %s, %s)", (f"woke.{sid}", f"wake_nudge.{sid}", f"brief.{sid}"))
            c.execute("DELETE FROM brain.call_bindings WHERE session_id=%s", (sid,))


def test_lowercase_intent_identifier_fallback():
    from brain.code import search

    assert search.identifiers("how do rigs get placed on the canvas") == []
    assert search.intent_identifiers("what breaks if I change preflight") == ["preflight"]
    assert search.classify("what breaks if I change preflight") == "impact"
    assert search.classify("who calls synchronize") == "callers"
    assert search.classify("definition of preflight") == "definition"


def test_simultaneous_cold_prepare_coalesces(sample_repo, monkeypatch):
    root, slug = sample_repo
    sync.synchronize(slug, root)
    calls = 0
    orig = prepare._extract_code_packet

    def counting_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return orig(*args, **kwargs)

    monkeypatch.setattr(prepare, "_extract_code_packet", counting_extract)
    unique_query = f"Understand compute_score coalescing {uuid.uuid4().hex[:8]}"

    fake = _StubHindsight()
    mem = Memory()
    mem.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(fake.handler))

    async def scenario():
        try:
            r1, r2 = await asyncio.gather(
                prepare.brain_prepare_pipeline(
                    task_context=unique_query, repository_context=slug,
                    session_id=f"s1-{uuid.uuid4().hex[:6]}", agent_id="w1", client="codex", memory_client=mem,
                ),
                prepare.brain_prepare_pipeline(
                    task_context=unique_query, repository_context=slug,
                    session_id=f"s2-{uuid.uuid4().hex[:6]}", agent_id="w2", client="claude-code", memory_client=mem,
                ),
            )
            assert calls == 1
            assert sum(1 for r in (r1, r2) if r["cache_hit"]) == 1
        finally:
            await mem.close()

    asyncio.run(scenario())


def test_agy_prefix_and_pre_invocation_hook(sample_repo):
    from starlette.requests import Request

    root, slug = sample_repo
    sync.synchronize(slug, root)
    tr = server._agy_translate({"conversationId": "c1", "workspacePaths": [str(root)], "toolCall": {"name": "mcp_brain_brain_code_context", "args": {"query": "x"}}})
    assert tr["tool_name"] == "mcp__brain__code_context"
    tr2 = server._agy_translate({"conversationId": "c1", "workspacePaths": [str(root)], "toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "brain_brain", "ToolName": "brain_prepare", "Arguments": {"task_context": "x"}}}})
    assert tr2["tool_name"] == "mcp__brain__brain_prepare"
    tr3 = server._agy_translate({"conversationId": "c1", "workspacePaths": [str(root)], "toolCall": {"name": "read_file", "args": {"Path": str(root / "pkg/core.py")}}})
    assert tr3["tool_name"] == "Read" and tr3["tool_input"]["file_path"].endswith("pkg/core.py")

    def make_req(event: str, body: dict) -> Request:
        raw = json.dumps(body).encode()
        sent = False

        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}

        scope = {"type": "http", "method": "POST", "path": f"/hooks/agy/{event}", "path_params": {"event": event}, "headers": []}
        return Request(scope, receive)

    sid = f"pytest-agy-{uuid.uuid4().hex[:8]}"
    try:
        r_inv0 = asyncio.run(server.agy_hooks(make_req("pre-invocation", {
            "conversationId": sid, "workspacePaths": [str(root)], "invocationNum": 0,
        })))
        body0 = json.loads(r_inv0.body)
        assert "injectSteps" in body0
        assert "brain WAKE protocol" in body0["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Calling mcp_brain_brain_brain_prepare marks session woken (through _agy_translate)
        asyncio.run(server.agy_hooks(make_req("pre-tool", {
            "conversationId": sid, "workspacePaths": [str(root)],
            "toolCall": {"name": "mcp_brain_brain_brain_prepare", "args": {"task_context": "compute_score"}},
        })))
        with connect() as c:
            row = c.execute("SELECT 1 FROM brain.kv WHERE k=%s", (f"woke.{sid}",)).fetchone()
            assert row is not None
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.kv WHERE k IN (%s, %s, %s, %s)", (f"woke.{sid}", f"wake_nudge.{sid}", f"brief.{sid}", f"agy_note.{sid}"))
            c.execute("DELETE FROM brain.call_bindings WHERE session_id=%s", (sid,))

