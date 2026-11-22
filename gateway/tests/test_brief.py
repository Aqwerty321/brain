"""Session-start brief renders an index of every rule section and ADR within budget."""
from brain.brief import BUDGET_ADRS, adr_entry, render, rules_line

INV = ("Repo rules from AGENTS.md › Invariants (enforced in review):\n"
       "- Fixed timestep. Physics advances only in `FIXED_DT` steps through the accumulator.\n"
       "- Determinism. The same inputs give bit-identical state.\n"
       "- World units. Everything is in world units; only the camera knows about pixels.")
CHECKS = ("Repo rules from CONTRIBUTING.md › Checks (all must pass before a commit):\n"
          "```bash\npytest                # full suite\nruff check .\n```\n- Benchmarks are informational.")


def test_rules_line_lists_every_rule_lead():
    title, line = rules_line(INV)
    assert title == "Invariants (enforced in review)"
    assert line == "Invariants (enforced in review): Fixed timestep. · Determinism. · World units."


def test_rules_line_code_block_becomes_commands():
    _, line = rules_line(CHECKS)
    assert line.startswith("Checks (all must pass before a commit): `pytest` · `ruff check .` · Benchmarks")


def test_adr_entry_and_order_by_number():
    a = "ADR 0013 — Rig visuals and placement (docs/adr/0013-x.md) [STATUS: Accepted 2026-11-20]\nbody"
    b = "ADR 0002 — Phase 2 \"Foundations\" (docs/adr/0002-x.md) [STATUS: Accepted]\nbody"
    assert adr_entry(a)[1] == "0013 Rig visuals and placement (2026-11-20)"
    out = render([("decision", "backfill:adr:docs/adr/0002-x.md", b), ("decision", "backfill:adr:docs/adr/0013-x.md", a)])
    assert out.index("0013") < out.index("0002")


def test_render_budget_and_overflow_note():
    rows = [("decision", f"backfill:adr:docs/adr/{i:04d}.md", f"ADR {i:04d} — Title number {i} with words (p) [STATUS: Accepted]\nx")
            for i in range(1, 80)]
    out = render(rows)
    line = out.splitlines()[0]
    assert len(line) <= BUDGET_ADRS + 60 and "older)" in line


def test_render_groups_and_other():
    out = render([("constraint", "backfill:rules:AGENTS.md#Invariants", INV),
                  ("decision", "claude-code", "Use pgvector, not turbovec, until the index exceeds 1.5 GB. Because …")])
    assert "Repo rules" in out and "Fixed timestep. · Determinism." in out
    assert "Retained decisions/constraints:\n  - [decision] Use pgvector" in out


def test_markdown_links_stripped():
    _, line = rules_line("Repo rules from C.md › Commit conventions:\n- [Conventional Commits](https://x.org/): `feat:`.")
    assert "https://" not in line and "Conventional Commits: `feat:`." in line
