"""Section summaries: doc_tree queues them on demand, the summariser fills long sections only, and a re-indexed doc
keeps the summaries of sections whose text didn't change. The local LLM call is stubbed; real database."""
import uuid

import pytest

from brain.db import connect
from brain.docs import store, summarize

LONG = "The renderer batches sprites by texture and flushes once per frame. " * 8   # > MIN_CHARS


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.setattr(summarize, "_summarise", lambda doc, title, text: f"summary of {title}")
    repo = f"pytest-docs-{uuid.uuid4().hex[:8]}"
    path = tmp_path / "design.md"
    path.write_text(f"# Design\n\n## Rendering\n\n{LONG}\n\n## Physics\n\n{LONG}\n\n## Notes\n\nshort.\n")
    doc_id, _ = store.index_file(path, repo, "design.md")
    yield repo, path, doc_id
    with connect() as c:
        ids = [r[0] for r in c.execute("SELECT id FROM docs.documents WHERE repo=%s", (repo,))]
        c.execute("DELETE FROM brain.events WHERE kind='docs.summarize' AND (payload->>'doc_id')::int = ANY(%s)", (ids,))
        c.execute("DELETE FROM docs.nodes WHERE doc_id = ANY(%s)", (ids,))
        c.execute("DELETE FROM docs.documents WHERE id = ANY(%s)", (ids,))


def _summaries(doc_id):
    with connect() as c:
        return dict(c.execute("SELECT title, summary FROM docs.nodes WHERE doc_id=%s", (doc_id,)).fetchall())


def test_doc_tree_queues_summaries_once_and_the_long_sections_get_them(doc):
    repo, _, doc_id = doc
    first = store.render_tree(str(doc_id), repo)
    assert "being written in the background" in first
    assert "being written in the background" not in store.render_tree(str(doc_id), repo)   # already queued
    assert summarize.summarise_doc(doc_id) == 2
    s = _summaries(doc_id)
    assert s["Rendering"] == "summary of Rendering" and s["Notes"] is None   # short sections keep their lead
    assert "summary of Physics" in store.render_tree(str(doc_id), repo)


def test_a_reindexed_doc_keeps_summaries_of_unchanged_sections(doc):
    repo, path, doc_id = doc
    summarize.summarise_doc(doc_id)
    path.write_text(path.read_text().replace("## Physics\n\n" + LONG, "## Physics\n\n" + LONG.replace("frame", "tick")))
    new_id, changed = store.index_file(path, repo, "design.md")
    assert changed and new_id != doc_id
    s = _summaries(new_id)
    assert s["Rendering"] == "summary of Rendering" and s["Physics"] is None   # its text changed: summarised again later
