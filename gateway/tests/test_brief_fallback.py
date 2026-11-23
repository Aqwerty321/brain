"""The start brief reaches a session once even when SessionStart never ran (desktop restart under a new id), and
deploy-safety context isn't repeated on every risky command. Real hook handlers + database (like test_taint_e2e)."""
import asyncio
import json
import uuid
from pathlib import Path

import pytest

from brain import server
from brain.brief import brief_seen
from brain.db import connect

BRAIN = str(Path.home() / "brain")
SESSION_START = {"type": "attachment", "attachment": {"type": "hook_additional_context", "hookEvent": "SessionStart",
                 "content": ["brain: repo `brain` (pass repo='brain' to brain tools) indexed 2026-11-23 03:31"]}}


@pytest.fixture
def sid():
    s = f"pytest-brief-{uuid.uuid4().hex[:8]}"
    yield s
    with connect() as c:
        c.execute("DELETE FROM brain.kv WHERE k IN (%s, %s)", (f"brief.{s}", f"dsafety.{s}"))


def _transcript(tmp_path: Path, *records: dict) -> Path:
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    return p


def _pre(sid: str, transcript: Path, cmd: str = "ls") -> str:
    resp = asyncio.run(server.hook_pre_tool({"session_id": sid, "cwd": BRAIN, "tool_name": "Bash",
                                             "tool_input": {"command": cmd}, "transcript_path": str(transcript)}))
    return json.loads(resp.body)["hookSpecificOutput"]["additionalContext"] if resp.body else ""


def test_brief_seen_needs_a_session_start_record(tmp_path):
    assert brief_seen(str(_transcript(tmp_path, SESSION_START)), "brain")
    mention = {"type": "assistant", "message": {"content": "the brief says brain: repo `brain` ..."}}
    assert not brief_seen(str(_transcript(tmp_path, mention)), "brain")
    assert not brief_seen(str(tmp_path / "missing.jsonl"), "brain")
    assert not brief_seen(None, "brain")


def test_missed_brief_is_delivered_once_on_the_first_tool_call(sid, tmp_path):
    t = _transcript(tmp_path, {"type": "user", "message": {"content": "Commit, then parallel"}})
    first = _pre(sid, t)
    assert first.startswith("brain: this session started without") and "brain: repo `brain`" in first
    assert _pre(sid, t) == ""


def test_brief_already_in_the_transcript_is_not_repeated(sid, tmp_path):
    assert _pre(sid, _transcript(tmp_path, SESSION_START)) == ""


def test_session_start_stamps_delivery(sid, tmp_path, monkeypatch):
    async def known_repo(cwd):
        return "brain", None
    monkeypatch.setattr(server, "ensure_repo", known_repo)
    resp = asyncio.run(server.hook_session_start({"session_id": sid, "cwd": BRAIN, "source": "startup"}))
    assert "brain: repo `brain`" in json.loads(resp.body)["hookSpecificOutput"]["additionalContext"]
    assert _pre(sid, tmp_path / "missing.jsonl") == ""


def test_deploy_safety_context_once_an_hour_per_session(sid, tmp_path):
    t = _transcript(tmp_path, SESSION_START)
    first = _pre(sid, t, "git reset --hard HEAD~1")
    again = _pre(sid, t, "git reset --hard HEAD~1")
    assert first.startswith("brain deploy-safety") and again.startswith("brain deploy-safety")
    assert len(again.splitlines()) == 1  # the one-line warning every time, the memory block once an hour
    assert "Session summary" not in first and "[fact]" not in first and "[observation]" not in first
    assert _pre(sid, t, "grep -n deploy-safety server.py") == ""


def test_safety_note_shows_a_rule_section_as_one_line():
    from brain.server import _safety_note
    rules = ("Repo rules from AGENTS.md › Commits and branches:\n- Use Conventional Commits.\n"
             "- Work on feature branches and merge into `dev`; never commit to `main`.")
    assert _safety_note("constraint", "backfill:rules:AGENTS.md", rules) == (
        "  [rule] Commits and branches: Use Conventional Commits. · Work on feature branches and merge into `dev`; "
        "never commit to `main`.")
