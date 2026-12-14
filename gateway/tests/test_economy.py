"""Context economy hooks (economy.py): a context is told when it re-reads an unchanged range, reads a large file whole,
reads what sibling agents already read, or searches repeatedly without brain; the orchestrator gets fan-out rules and
the session's totals; every subagent starts with the brief. Real database, repo `brain`."""
import asyncio
import json
import uuid
from pathlib import Path

import pytest

from brain import economy, server
from brain.db import connect

ROOT = str(Path(__file__).resolve().parents[2])
BIG = f"{ROOT}/gateway/brain/server.py"            # > 400 lines
SMALL = f"{ROOT}/gateway/brain/config.py"


@pytest.fixture
def sid():
    s = f"pytest-econ-{uuid.uuid4().hex[:8]}"
    yield s
    with connect() as c:
        c.execute("DELETE FROM brain.read_log WHERE session_id=%s", (s,))
        c.execute("DELETE FROM brain.agent_volume WHERE session_id=%s", (s,))
        c.execute("DELETE FROM brain.kv WHERE k LIKE %s OR k LIKE %s OR k LIKE %s", (f"econ.%{s}%", f"%.{s}", f"%.{s}.%"))
        c.execute("DELETE FROM brain.evidence_use WHERE session_id=%s", (s,))
        c.execute("DELETE FROM brain.session_state WHERE session_id=%s", (s,))


def _pre(sid, tool, inp, agent=""):
    r = asyncio.run(server.hook_pre_tool({"session_id": sid, "cwd": ROOT, "tool_name": tool, "tool_input": inp,
                                          **({"agent_id": agent} if agent else {})}))
    return (json.loads(r.body).get("hookSpecificOutput") or {}).get("additionalContext", "") if r.body else ""


def _post(sid, tool, inp, agent="", out="x" * 1000):
    asyncio.run(server.hook_post_tool({"session_id": sid, "cwd": ROOT, "tool_name": tool, "tool_input": inp,
                                       "tool_response": {"stdout": out}, **({"agent_id": agent} if agent else {})}))


def test_targets_and_ranges():
    assert economy.read_targets("Read", {"file_path": SMALL}, ROOT) == [(SMALL, None, None, True)]
    assert economy.read_targets("Read", {"file_path": SMALL, "offset": 10, "limit": 5}, ROOT) == [(SMALL, 10, 14, False)]
    assert economy.read_targets("Bash", {"command": "sed -n '3,9p' gateway/brain/config.py"}, ROOT) == [(SMALL, 3, 9, False)]
    assert economy.read_targets("Bash", {"command": "head -40 gateway/brain/config.py"}, ROOT) == [(SMALL, -1, -1, False)]
    # piped into a filter: only the filter's output was seen
    assert economy.read_targets("Bash", {"command": "sed -n '1,90p' gateway/brain/config.py | grep -n x"}, ROOT) == [(SMALL, -1, -1, False)]
    assert economy.read_targets("Bash", {"command": "cat gateway/brain/config.py || true"}, ROOT) == [(SMALL, None, None, True)]
    assert economy.covers((None, None), (10, 20)) and economy.covers((1, 50), (10, 20))
    assert not economy.covers((10, 20), (5, 30)) and not economy.covers((None, None), (-1, -1))


def test_a_reread_of_an_unchanged_range_is_noted_once_per_context(sid):
    inp = {"file_path": SMALL, "offset": 1, "limit": 20}
    assert "already read" not in _pre(sid, "Read", inp)
    _post(sid, "Read", inp)
    assert "already read" in _pre(sid, "Read", inp)
    assert "already read" not in _pre(sid, "Read", inp)                         # anti-nag: once per 15 min
    assert "already read" not in _pre(sid, "Read", inp, agent="agent-b")        # another context never saw it
    assert "already read" not in _pre(sid, "Read", {"file_path": SMALL, "offset": 30, "limit": 5}, agent="agent-c")


def test_compaction_makes_a_reread_fair(sid):
    inp = {"file_path": SMALL, "offset": 1, "limit": 20}
    _post(sid, "Read", inp, agent="agent-d")
    asyncio.run(server.hook_pre_compact({"session_id": sid, "agent_id": "agent-d", "cwd": ROOT,
                                         "transcript_path": "/nonexistent.jsonl"}))
    assert "already read" not in _pre(sid, "Read", inp, agent="agent-d")


def test_a_whole_large_file_gets_the_outline_suggestion(sid):
    note = _pre(sid, "Read", {"file_path": BIG})
    assert "outline of gateway/brain/server.py" in note
    assert "outline of" not in _pre(sid, "Read", {"file_path": BIG, "offset": 100, "limit": 50})


def test_files_siblings_already_read(sid):
    for a in ("agent-1", "agent-2"):
        _post(sid, "Read", {"file_path": SMALL}, agent=a)
    assert "2 other agents of this session already read gateway/brain/config.py" in _pre(sid, "Read", {"file_path": SMALL}, agent="agent-3")
    brief = asyncio.run(server.hook_subagent_start({"session_id": sid, "agent_id": "agent-4", "agent_type": "Explore", "cwd": ROOT}))
    text = json.loads(brief.body)["hookSpecificOutput"]["additionalContext"]
    assert "code_context" in text and "Repo: `brain`" in text and "gateway/brain/config.py (2)" in text


def test_searches_without_brain_get_one_nudge(sid):
    notes = [_pre(sid, "Bash", {"command": f"grep -rn thing{i} gateway/brain"}, agent="agent-s") for i in range(8)]
    assert sum("text searches in this context" in n for n in notes) == 1
    assert "text searches" not in _pre(sid, "Bash", {"command": "grep -rn x ."}, agent="agent-t")   # 1 search only
    _pre(sid, "mcp__brain__code_context", {"query_or_symbol": "x"}, agent="agent-u")
    for i in range(7):
        assert "text searches" not in _pre(sid, "Bash", {"command": f"rg y{i}"}, agent="agent-u")   # it uses brain


def test_the_orchestrator_gets_rules_then_totals(sid, monkeypatch):
    monkeypatch.setattr(economy, "_brief_scorer", lambda: "heuristic")   # off by default (EVAL.md)
    first = _pre(sid, "Agent", {"prompt": "investigate how restore works"})
    assert "before spawning agents" in first and "names no files" in first   # rules, and the open-ended brief
    scoped = "Fix gateway/brain/economy.py:120-140 (`read_notes`): covers() is called with the wrong tuple order."
    assert _pre(sid, "Agent", {"prompt": scoped}) == ""                      # rules once an hour, scoped, no totals yet
    for i in range(9):
        _post(sid, "Read", {"file_path": SMALL}, agent=f"w{i}")
    totals = _pre(sid, "Workflow", {"script": "..."})
    assert "9 subagents" in totals and "gateway/brain/config.py (9 agents)" in totals
