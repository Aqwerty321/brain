"""ADRs written or edited after a repo's bootstrap (e.g. by han's architectural-decision-record skill) reach memory
through the nightly sync; the trigger is the file's hash, so re-running changes nothing. Real database + docs
layer; Hindsight mocked."""
import uuid

import pytest

from brain import memory as memory_mod
from brain.bootstrap import adr_decisions, sync_adr_decisions
from brain.db import connect
from brain.docs.store import index_repo_docs
from brain.worker import retain_backfill
from tests.test_transcript_taint import _Mem

HAN_ADR = """# Use SQLite for the replay cache

- **Status:** {status}
- **Date Created:** 2026-11-24 10:30

## Context

Replays are re-read on every gallery load.

## Decision Drivers

- Cold start under 50 ms.

## Considered Options

- SQLite (chosen)
- A pickle per replay: rejected, no partial reads.

## Decision

Store replays in one SQLite file under `cache/`.

## Consequences

One more file to back up.
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_mod, "Memory", _Mem)
    slug = f"pytest-adr-{uuid.uuid4().hex[:8]}"
    (tmp_path / "docs/adr").mkdir(parents=True)
    yield slug, tmp_path
    with connect() as c:
        c.execute("DELETE FROM docs.documents WHERE repo=%s", (slug,))
        c.execute("DELETE FROM brain.memory_docs WHERE repo=%s", (slug,))
        c.execute("DELETE FROM brain.events WHERE scope=%s OR payload->>'repo'=%s", (slug, slug))
        c.execute("DELETE FROM brain.kv WHERE k=%s", (f"adr.{slug}",))


def _write_and_index(root, slug, status):
    (root / "docs/adr/replay-cache-use-sqlite.md").write_text(HAN_ADR.format(status=status))
    index_repo_docs(root, slug)


def _drain(slug):
    """What the worker does with the queued backfill events."""
    with connect() as c:
        rows = c.execute("SELECT id, payload FROM brain.events WHERE kind='backfill.retain' AND scope=%s AND status='pending'",
                         (slug,)).fetchall()
        for eid, payload in rows:
            retain_backfill(payload, slug)
            c.execute("UPDATE brain.events SET status='done' WHERE id=%s", (eid,))
    return len(rows)


def test_han_adr_keeps_the_ruled_out_options_and_drops_the_drivers(repo):
    slug, root = repo
    _write_and_index(root, slug, "accepted")
    [item] = adr_decisions(slug, root)
    assert "pickle per replay: rejected" in item["content"] and "one SQLite file" in item["content"]
    assert "Cold start under 50 ms" not in item["content"]
    assert item["timestamp"] == "2026-11-24T12:00:00Z" and not item["superseded"]


def test_new_then_edited_adr_reaches_memory_once_each(repo):
    slug, root = repo
    _write_and_index(root, slug, "accepted")
    assert sync_adr_decisions(slug, root) == {"new": ["docs/adr/replay-cache-use-sqlite.md"], "changed": []}
    assert _drain(slug) == 1
    assert sync_adr_decisions(slug, root) == {"new": [], "changed": []}       # same file: nothing to do

    _write_and_index(root, slug, "superseded by the archive format ADR")
    assert sync_adr_decisions(slug, root)["changed"] == ["docs/adr/replay-cache-use-sqlite.md"]
    assert _drain(slug) == 1
    with connect() as c:
        rows = c.execute("SELECT status, superseded_by IS NOT NULL FROM brain.memory_docs WHERE repo=%s ORDER BY created_at",
                         (slug,)).fetchall()
    assert rows == [("superseded", True), ("superseded", False)]   # old copy replaced; the new one says superseded


def test_a_rejected_adr_memory_is_not_brought_back(repo):
    slug, root = repo
    _write_and_index(root, slug, "accepted")
    sync_adr_decisions(slug, root)
    _drain(slug)
    with connect() as c:
        c.execute("UPDATE brain.memory_docs SET status='rejected' WHERE repo=%s", (slug,))
    _write_and_index(root, slug, "proposed")
    assert sync_adr_decisions(slug, root) == {"new": [], "changed": []}
