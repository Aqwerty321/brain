"""A memory derived from a session is quarantined when the session's transcript shows untrusted reads the live hooks
never recorded: made before brain's hooks existed, by a subagent, or under an earlier session id (the desktop app
restarts a session under a new id with the old conversation copied in). Real database; Hindsight mocked."""
import asyncio
import datetime as dt
import json
import os
import uuid

import httpx
import pytest

from brain import memory as memory_mod
from brain import server, taint
from brain.bootstrap import retaint
from brain.db import connect
from brain.taint import transcript_taint
from brain.worker import retain_session
from tests.test_memory_governance import FakeHindsight

NOW = dt.datetime.now(dt.UTC)
OLD = dt.datetime(2026, 1, 5, 10, 0, tzinfo=dt.UTC)


def iso(t: dt.datetime) -> str:
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def rec(at: dt.datetime = NOW, tool: str | None = None, inp: dict | None = None, kind: str = "assistant", text: str = "") -> dict:
    e = {"type": kind, "uuid": str(uuid.uuid4()), "timestamp": iso(at), "cwd": "/repo"}
    if tool:
        e["message"] = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": tool, "input": inp or {}}]}
    elif text:
        e["message"] = {"role": kind, "content": text if kind == "user" else [{"type": "text", "text": text}]}
    return e


def write(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    return path


def test_a_subagents_reads_count(tmp_path):
    main = write(tmp_path / "p/s1.jsonl", rec(tool="Bash", inp={"command": "ls"}))
    write(tmp_path / "p/s1/subagents/agent-a1.jsonl", rec(tool="WebFetch", inp={"url": "https://x.example/doc"}))
    assert transcript_taint(main) == ["WebFetch"]


def test_reads_after_the_cutoff_do_not_count(tmp_path):
    main = write(tmp_path / "p/s.jsonl", rec(NOW, "Read", {"file_path": "/repo/a.py"}),
                 rec(NOW + dt.timedelta(seconds=10), "WebSearch", {"query": "q"}))
    assert transcript_taint(main, until=NOW + dt.timedelta(seconds=5)) == []
    assert transcript_taint(main) == ["WebSearch"]


def test_a_restarted_session_inherits_the_earlier_sessions_reads_before_the_copy(tmp_path):
    copied = rec(OLD, kind="system")   # the copy keeps record uuids and timestamps
    parent = write(tmp_path / "p/parent-1.jsonl", rec(OLD, kind="user", text="look this up"),
                   rec(OLD, "WebSearch", {"query": "q"}), copied,
                   rec(NOW + dt.timedelta(hours=1), "WebFetch", {"url": "https://later.example"}))  # after the copy
    os.utime(parent, (OLD.timestamp(), OLD.timestamp()))   # on macOS this also moves its birth time back
    child = write(tmp_path / "p/child-2.jsonl", copied, rec(NOW, "Read", {"file_path": "/repo/a.py"}))
    assert transcript_taint(child) == ["WebSearch (earlier session parent-1)"]
    assert transcript_taint(parent) == ["WebFetch", "WebSearch"]   # the earlier session itself: no inheritance


def test_without_the_earlier_transcript_the_summary_tool_list_is_judged_by_name(tmp_path):
    child = write(tmp_path / "p/child.jsonl", rec(OLD, kind="system"),
                  {"type": "tools-used", "tools": ["Bash", "Read", "WebSearch", "mcp__brain__recall"]},
                  rec(NOW, "Read", {"file_path": "/repo/a.py"}))
    assert transcript_taint(child) == ["WebSearch (before a summary)"]


def test_a_fresh_session_is_judged_on_its_own_tool_uses_not_its_summary_list(tmp_path):
    # same-id compaction keeps every earlier tool use in the file, so the list adds nothing
    main = write(tmp_path / "p/s.jsonl", rec(NOW, "Read", {"file_path": "/repo/a.py"}), {"type": "tools-used", "tools": ["WebSearch"]})
    assert transcript_taint(main) == []


class _Mem(memory_mod.Memory):
    fake = FakeHindsight()

    def __init__(self):
        super().__init__()
        self.http = httpx.AsyncClient(base_url="http://hindsight.test", transport=httpx.MockTransport(self.fake.handler))


@pytest.fixture
def sid():
    s = f"pytest-tt-{uuid.uuid4().hex[:8]}"
    yield s
    with connect() as c:
        c.execute("DELETE FROM brain.memory_docs WHERE session_id LIKE %s", (s + "%",))
        c.execute("DELETE FROM brain.events WHERE session_id LIKE %s", (s + "%",))
        c.execute("DELETE FROM brain.session_taint WHERE session_id LIKE %s", (s + "%",))


def test_end_of_session_capture_is_quarantined_from_the_transcript_alone(sid, tmp_path, monkeypatch):
    monkeypatch.setattr(memory_mod, "Memory", _Mem)
    words = "the renderer pins numpy and the gallery reloads on save " * 12
    t = write(tmp_path / f"p/{sid}.jsonl", rec(kind="user", text="Find out why the gallery stalls. " + words),
              rec(tool="WebSearch", inp={"query": "gallery stall"}), rec(text="It was the reload loop. " + words))
    assert retain_session({"transcript_path": str(t)}, None, sid)   # no session_taint rows: the hooks never saw it
    with connect() as c:
        assert c.execute("SELECT status, taint FROM brain.memory_docs WHERE session_id=%s", (sid,)).fetchone() == (
            "quarantined", ["WebSearch"])


def _doc(c, doc_id, sid, source, status, created, taint_=()):
    c.execute("INSERT INTO brain.memory_docs (document_id, bank, kind, source, status, content, session_id, taint, created_at) "
              "VALUES (%s,'global','fact',%s,%s,'pytest',%s,%s,%s)", (doc_id, source, status, sid, list(taint_), created))


def test_recheck_judges_each_memory_by_what_its_session_had_read(sid, tmp_path, monkeypatch):
    monkeypatch.setattr(taint, "CLAUDE_PROJECTS", tmp_path)
    t0 = NOW - dt.timedelta(hours=1)
    files = [write(tmp_path / f"p/{sid}.jsonl", rec(t0, "Read", {"file_path": "/repo/a.py"}),
                   rec(t0 + dt.timedelta(minutes=10), "WebFetch", {"url": "https://x.example"})),
             write(tmp_path / f"p/{sid}-clean.jsonl", rec(t0, "Read", {"file_path": "/repo/a.py"}))]
    for f in files:   # sessions that started an hour ago (birth time follows on macOS)
        os.utime(f, (t0.timestamp() - 60, t0.timestamp() - 60))
    early, late, capture, approved, cleared = (f"{sid}-{n}" for n in ("early", "late", "capture", "approved", "cleared"))
    with connect() as c:
        _doc(c, early, sid, "claude-code", "provisional", t0 + dt.timedelta(minutes=5))      # before the fetch
        _doc(c, late, sid, "claude-code", "provisional", t0 + dt.timedelta(minutes=20))      # after it
        _doc(c, capture, sid, "hook:session-end", "provisional", t0 + dt.timedelta(minutes=5))  # summarises it all
        _doc(c, approved, sid, "claude-code", "approved", t0 + dt.timedelta(minutes=20))     # the user's call stands
        _doc(c, cleared, f"{sid}-clean", "claude-code", "quarantined", t0 + dt.timedelta(minutes=5), ["WebFetch"])
    ids = [early, late, capture, approved, cleared]
    assert {r["document_id"]: r["result"] for r in retaint(dry_run=True, doc_ids=ids)}[late] == "quarantined: WebFetch"
    res = {r["document_id"]: r["result"] for r in retaint(tighten_only=True, doc_ids=ids)}
    assert res == {early: "clean", late: "quarantined: WebFetch", capture: "quarantined: WebFetch",
                   cleared: "clean under current rules: left quarantined (tighten-only)"}
    assert retaint(doc_ids=[cleared])[0]["result"] == "clean under current rules -> provisional"
    with connect() as c:
        st = dict(c.execute("SELECT document_id, status FROM brain.memory_docs WHERE document_id = ANY(%s)", (ids,)).fetchall())
    assert st == {early: "provisional", late: "quarantined", capture: "quarantined", approved: "approved", cleared: "provisional"}


def test_recheck_quarantines_a_retain_no_session_was_tied_to(sid):
    doc = f"{sid}-unbound"
    with connect() as c:
        _doc(c, doc, None, "claude-code", "provisional", NOW)
    try:
        assert retaint(tighten_only=True, doc_ids=[doc])[0]["result"] == f"quarantined: {taint.UNBOUND}"
        with connect() as c:
            assert c.execute("SELECT status FROM brain.memory_docs WHERE document_id=%s", (doc,)).fetchone() == ("quarantined",)
    finally:
        with connect() as c:
            c.execute("DELETE FROM brain.memory_docs WHERE document_id=%s", (doc,))


def test_a_retain_brain_cannot_tie_to_a_session_is_quarantined():
    m = _Mem()
    server.STATE["memory"] = m
    try:
        out = asyncio.run(server.retain(content=f"pytest unbound retain {uuid.uuid4().hex}", kind="fact", scope="global"))
    finally:
        asyncio.run(m.close())
    assert " as quarantined" in out and "provenance is unknown" in out
    doc = out.split()[1]
    with connect() as c:
        assert c.execute("SELECT taint FROM brain.memory_docs WHERE document_id=%s", (doc,)).fetchone() == ([taint.UNBOUND],)
        c.execute("DELETE FROM brain.memory_docs WHERE document_id=%s", (doc,))
        c.execute("DELETE FROM brain.events WHERE payload->>'document_id'=%s", (doc,))
