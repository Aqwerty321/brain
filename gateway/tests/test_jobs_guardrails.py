"""Heavy-job lease + memory-pressure gate + start-up reconciler, and the guardrail anti-nag. Real database."""
import asyncio
import os
import uuid
from pathlib import Path

import pytest

from brain import jobs, server
from brain.db import connect

CWD = str(Path(__file__).resolve().parents[1])   # inside the registered `brain` repo


@pytest.fixture(autouse=True)
def own_lock(monkeypatch):
    """A lock key of the tests' own: a real job (a reindex, the nightly) may hold brain's lease while they run."""
    monkeypatch.setattr(jobs, "LOCK", 0x7079_7465_7374)


@pytest.fixture
def tag():
    t = f"pytest-jobs-{uuid.uuid4().hex[:8]}"
    yield t
    with connect() as c:
        c.execute("DELETE FROM brain.jobs WHERE job LIKE %s", (f"%{t}%",))


def _outcome(tag):
    with connect() as c:
        return c.execute("SELECT job, outcome FROM brain.jobs WHERE job LIKE %s ORDER BY id", (f"%{tag}%",)).fetchall()


def test_one_heavy_job_at_a_time(tag):
    with jobs.lease(f"a:{tag}"):
        with pytest.raises(jobs.Busy, match=f"held by a:{tag}"):
            with jobs.lease(f"b:{tag}"):
                pass
    with jobs.lease(f"c:{tag}"):   # released on exit
        pass
    assert _outcome(tag) == [(f"a:{tag}", "ok"), (f"c:{tag}", "ok")]


def test_a_failing_job_is_recorded_and_releases_the_lease(tag):
    with pytest.raises(ZeroDivisionError):
        with jobs.lease(f"a:{tag}"):
            raise ZeroDivisionError("job body failed")
    [(job, outcome)] = _outcome(tag)
    assert outcome.startswith("failed: ZeroDivisionError")
    with jobs.lease(f"b:{tag}"):
        pass


def test_no_heavy_job_starts_under_critical_memory_pressure(tag, monkeypatch):
    monkeypatch.setattr(jobs, "pressure_level", lambda: 4)
    with pytest.raises(jobs.Busy, match="memory pressure stayed critical"):
        with jobs.lease(f"a:{tag}", pressure_wait_s=0):
            pass
    assert _outcome(tag) == []
    monkeypatch.setattr(jobs, "pressure_level", lambda: 2)   # "warning" is this Mac's steady state: jobs run
    with jobs.lease(f"b:{tag}", pressure_wait_s=0):          # (and the gate released the lease)
        pass
    assert _outcome(tag) == [(f"b:{tag}", "ok")]


def test_reconciler_marks_interrupted_runs_and_refreshes_their_repo(tag, monkeypatch):
    refreshed = []
    monkeypatch.setattr(jobs, "refresh_repo", lambda root, slug, who, wait_s: refreshed.append((slug, who)) or {"repo": slug})
    with connect() as c:   # a run whose process died: its record is open, nobody holds the lock
        jid = c.execute("INSERT INTO brain.jobs (job, who, pid) VALUES ('refresh:brain', 'gateway', 99999999) RETURNING id").fetchone()[0]
        live = c.execute("INSERT INTO brain.jobs (job, who, pid) VALUES ('refresh:live', 'cli', %s) RETURNING id",
                         (os.getpid(),)).fetchone()[0]   # a run whose process is still there
    try:
        out = jobs.reconcile()
        assert "refresh:brain" in out["interrupted"] and ("brain", "reconciler") in refreshed
        with connect() as c:
            assert c.execute("SELECT outcome FROM brain.jobs WHERE id=%s", (jid,)).fetchone() == ("interrupted",)
            assert c.execute("SELECT finished_at FROM brain.jobs WHERE id=%s", (live,)).fetchone() == (None,)   # left alone
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.jobs WHERE id IN (%s, %s)", (jid, live))


# ------------------------------------------------------------------------------------------------ guardrail anti-nag
@pytest.fixture
def guard():
    sid, doc = f"pytest-guard-{uuid.uuid4().hex[:8]}", f"pytest-guard-doc-{uuid.uuid4().hex[:8]}"
    with connect() as c:
        c.execute("INSERT INTO brain.memory_docs (document_id, bank, repo, kind, source, status, content) VALUES "
                  "(%s, 'repo-brain', 'brain', 'constraint', 'pytest', 'approved', %s)",
                  (doc, "Constraint: zq_alpha.py, zq_beta.py, zq_gamma.py and zq_delta.py must keep the frame API stable."))
    yield sid, doc
    with connect() as c:
        for t in ("brain.guardrail_hits", "brain.guardrail_stats", "brain.memory_docs"):
            c.execute(f"DELETE FROM {t} WHERE document_id=%s", (doc,))
        c.execute("DELETE FROM brain.session_state WHERE session_id=%s", (sid,))


def _edit(sid, name):
    r = asyncio.run(server.hook_pre_tool({"session_id": sid, "cwd": CWD, "tool_name": "Edit",
                                          "tool_input": {"file_path": f"{CWD}/brain/{name}"}}))
    return r.body.decode()


def test_a_guardrail_is_shown_once_per_file_and_goes_quiet_after_three(guard):
    sid, doc = guard
    assert "frame API" in _edit(sid, "zq_alpha.py")
    assert "frame API" not in _edit(sid, "zq_alpha.py")            # same file again: already shown
    assert "frame API" in _edit(sid, "zq_beta.py")
    third = _edit(sid, "zq_gamma.py")
    assert "frame API" in third and "quiet from now on" in third
    assert "frame API" not in _edit(sid, "zq_delta.py")            # quiet for the rest of the session
    with connect() as c:
        assert c.execute("SELECT shown, quiet_sessions FROM brain.guardrail_stats WHERE document_id=%s", (doc,)).fetchone() == (3, 1)
    asyncio.run(server.hook_pre_compact({"session_id": sid, "cwd": CWD, "transcript_path": "/nonexistent.jsonl"}))
    assert "frame API" in _edit(sid, "zq_delta.py")                # compaction dropped the earlier notes: shown again


def test_without_a_session_id_the_guardrail_is_always_shown(guard):
    _, doc = guard
    for _ in range(2):
        out = asyncio.run(server.hook_pre_tool({"cwd": CWD, "tool_name": "Edit", "tool_input": {"file_path": f"{CWD}/brain/zq_alpha.py"}}))
        assert "frame API" in out.body.decode()
