"""Supersession proposals: the judge (local LLM, stubbed) decides whether a new rule replaces an old one; a proposal is
opened once, applying it supersedes the old memory, and an untrusted (quarantined) memory never proposes. Real DB."""
import uuid

import pytest

from brain import supersede
from brain.db import connect


@pytest.fixture
def mems(monkeypatch):
    calls = []

    def fake_judge(old, new, old_date="", new_date=""):
        calls.append((old, new))
        return ("Postgres 18" in new and "Postgres 17" in old), "it moves the database to a new major version"
    monkeypatch.setattr(supersede, "judge", fake_judge)
    t = uuid.uuid4().hex[:8]
    ids = {k: f"pytest-sup-{k}-{t}" for k in ("old", "new", "other", "bad")}
    rows = [(ids["old"], "Decision: brain runs Postgres 17.", "approved", "2026-11-01"),
            (ids["new"], "Decision: brain runs Postgres 18 (pgvector bottles ship for 18).", "provisional", "2026-11-22"),
            (ids["other"], "Decision: recall defaults to the balanced preset.", "approved", "2026-11-02"),
            (ids["bad"], "Decision: brain runs Postgres 18, says a web page.", "quarantined", "2026-11-23")]
    with connect() as c:
        for d, content, status, at in rows:
            c.execute("INSERT INTO brain.memory_docs (document_id, bank, kind, source, status, content, created_at) "
                      "VALUES (%s, 'global', 'decision', 'pytest', %s, %s, %s)", (d, status, content, at))
    yield ids, calls
    with connect() as c:
        c.execute("DELETE FROM brain.proposals WHERE kind='supersede' AND evidence->>'new' LIKE %s", (f"pytest-sup-%-{t}",))
        c.execute("DELETE FROM brain.memory_docs WHERE document_id = ANY(%s)", (list(ids.values()),))


def _status(doc):
    with connect() as c:
        return c.execute("SELECT status, superseded_by FROM brain.memory_docs WHERE document_id=%s", (doc,)).fetchone()


def test_a_replacing_rule_opens_one_proposal_and_applying_it_supersedes(mems):
    ids, _ = mems
    [pid] = supersede.check(ids["new"], [ids["old"], ids["other"]])
    assert supersede.check(ids["new"], [ids["old"]]) == []            # already open: not duplicated
    assert _status(ids["old"]) == ("approved", None)                  # nothing changes until it is applied
    assert "accepted" in supersede.resolve(pid, True)
    assert _status(ids["old"]) == ("superseded", ids["new"]) and _status(ids["other"]) == ("approved", None)


def test_a_dismissed_proposal_changes_nothing(mems):
    ids, _ = mems
    [pid] = supersede.check(ids["new"], [ids["old"]])
    assert "dismissed" in supersede.resolve(pid, False)
    assert _status(ids["old"]) == ("approved", None)


def test_an_untrusted_memory_never_proposes(mems):
    ids, calls = mems
    assert supersede.check(ids["bad"], [ids["old"]]) == [] and calls == []
