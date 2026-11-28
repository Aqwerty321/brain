"""Session evidence bundle: a code body code_context already showed in this conversation context (main thread or one
subagent) comes back as a reference on a repeat within minutes; another context, a compaction or an unbound call
gets the full body. Real database and index (repo `brain`)."""
import asyncio
import uuid

import pytest

from brain import server
from brain.db import connect

Q = "brain.db.connect"
BODY = "|"          # body lines render as "  <n>| <source>"
REF = "were shown in this conversation minutes ago"


@pytest.fixture
def sid():
    s = f"pytest-bundle-{uuid.uuid4().hex[:8]}"
    yield s
    with connect() as c:
        c.execute("DELETE FROM brain.served_evidence WHERE session_id=%s", (s,))
        c.execute("DELETE FROM brain.call_bindings WHERE session_id=%s", (s,))
        c.execute("DELETE FROM brain.activations WHERE session_id=%s OR (session_id IS NULL AND query=%s)", (s, Q))
        c.execute("DELETE FROM brain.session_state WHERE session_id=%s", (s,))


def _ask(sid=None, agent=None):
    if sid:
        hook = {"session_id": sid, "cwd": "/", "tool_name": "mcp__brain__code_context", "tool_input": {"query_or_symbol": Q}}
        asyncio.run(server.hook_pre_tool(hook | ({"agent_id": agent} if agent else {})))
    return asyncio.run(server.code_context(Q, repo="brain"))


def _body_shown(out):
    return any(BODY in line and line.strip()[:1].isdigit() for line in out.splitlines())


def test_a_repeat_in_the_same_context_is_a_reference(sid):
    assert _body_shown(_ask(sid))
    again = _ask(sid)
    assert REF in again and not _body_shown(again)
    assert "def connect" in again or "connect" in again.splitlines()[1]   # header and signature still sent


def test_another_context_gets_the_full_body(sid):
    _ask(sid)
    assert _body_shown(_ask(sid, agent="agent-a1"))     # a subagent never saw the main thread's results
    assert REF in _ask(sid, agent="agent-a1")           # ...but its own repeat is a reference


def test_compaction_and_session_start_reset_it(sid):
    _ask(sid)
    asyncio.run(server.hook_pre_compact({"session_id": sid, "cwd": "/", "transcript_path": "/nonexistent.jsonl"}))
    assert _body_shown(_ask(sid))
    asyncio.run(server.hook_session_start({"session_id": sid, "cwd": "/", "source": "clear"}))
    assert _body_shown(_ask(sid))


def test_a_call_no_hook_bound_gets_everything():
    assert _body_shown(_ask()) and _body_shown(_ask())
