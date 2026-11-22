"""best_passage: the reranker sees the window of a long section that actually answers the query."""
from brain.server import best_passage

SECTION = ("AGENTS.md — Strata › Commits and branches\n"
           "- Use Conventional Commits (`fix(physics): …`, `test: …`, `docs: …`).\n"
           "- Each commit is one logical change and leaves the suite green.\n"
           "- Work on feature branches and merge into `mdemg-dev01`; never commit to `main`.\n"
           "- When a change intentionally alters simulation output, regenerate the\n"
           "  determinism goldens in the same commit.")


def test_answer_beyond_the_prefix_is_selected():
    out = best_passage(SECTION, "what must I do when a change alters simulation output", 200)
    assert out.startswith("AGENTS.md — Strata › Commits and branches\n")
    assert "regenerate the determinism goldens in the same commit." in out   # wrapped line re-joined
    assert len(out) <= 200


def test_other_query_other_window():
    out = best_passage(SECTION, "which branch do I merge into", 200)
    assert "mdemg-dev01" in out


def test_short_text_unchanged():
    assert best_passage("short fact", "anything", 400) == "short fact"


def test_no_overlap_falls_back_to_the_start():
    out = best_passage(SECTION, "zzz qqq", 120)
    assert out.startswith("AGENTS.md — Strata › Commits and branches\n- Use Conventional Commits")


def test_recall_depth_gates(monkeypatch):
    from brain.server import recall_cfg
    monkeypatch.setenv("BRAIN_RECALL_GATE", "0.95,16,24")
    assert recall_cfg()["gate"] == (0.95, 16, 24)          # auto = configured default
    assert recall_cfg("fast")["gate"] == (0.95, 6, 8)
    assert recall_cfg("deep")["gate"] == (0.95, 40, 50)
    assert recall_cfg("bogus")["gate"] == (0.95, 16, 24)
