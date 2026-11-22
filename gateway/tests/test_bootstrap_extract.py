"""Backfill extractors: rules must come out whole (multi-line bullets, sentences, code blocks), descriptive
sections must contribute only their normative parts, and rule-titled sections keep everything."""
from pathlib import Path

from brain.bootstrap import _cap, _row_rules, md_items, rule_sections

AGENTS = """# AGENTS.md — Demo

Intro paragraph describing the project. It has no rules at all.

## Invariants (enforced in review)

- **Fixed timestep.** Physics advances only in `FIXED_DT` steps through the
  accumulator, and simulation state must not depend on frame pacing. This is
  tested in `tests/determinism`.
- **World units.** Everything is in world units.

## Layout

| Path | Role |
|---|---|
| `pkg/sim.py` | `Simulation`: holds the scene. `tick(frame)` is the only way to advance. Saves are compact. |
| `pkg/view.py` | Draws things nicely. |

### Drawing headless

Some context here. Keep it that way: the tests must read the same pixels everywhere and never take a GPU
unasked. Another descriptive sentence. Don't edit `vendor/lib/`: commit in the fork.

## Checks (all must pass before a commit)

```bash
pytest
ruff check .
```
"""


def _write(tmp_path: Path, text: str) -> Path:
    (tmp_path / "AGENTS.md").write_text(text)
    return tmp_path


def test_md_items_keeps_multiline_bullets_whole():
    items = md_items("- **A.** first line\n  continues here.\n- **B.** second\n")
    assert items == [("bullet", "- **A.** first line continues here."), ("bullet", "- **B.** second")]


def test_md_items_code_block_is_one_item_and_table_separator_dropped():
    items = md_items("```sh\npytest\nruff check .\n```\n\n| a | b |\n|---|---|\n| x | y |\n")
    assert items[0] == ("code", "```sh\npytest\nruff check .\n```")
    assert [k for k, _ in items[1:]] == ["row", "row"]


def test_paragraph_split_into_sentences():
    items = md_items("Some context. Keep it that way: the tests must pass. More text.")
    assert [t for _, t in items] == ["Some context.", "Keep it that way: the tests must pass.", "More text."]


def test_rule_titled_section_keeps_every_item_whole(tmp_path):
    rs = {r["source"].split("#", 1)[1]: r["content"] for r in rule_sections(_write(tmp_path, AGENTS))}
    inv = rs["Invariants (enforced in review)"]
    # whole bullet, continuation lines joined, bold markers removed cleanly (old parser produced "Fixed timestep.**")
    assert "- Fixed timestep. Physics advances only in `FIXED_DT` steps through the accumulator, and simulation " \
           "state must not depend on frame pacing. This is tested in `tests/determinism`." in inv
    assert "- World units. Everything is in world units." in inv      # no modal, kept: the TITLE is normative
    checks = rs["Checks (all must pass before a commit)"]
    assert "```bash\npytest\nruff check .\n```" in checks             # the command list survives verbatim


def test_descriptive_section_contributes_only_normative_sentences(tmp_path):
    rs = {r["source"].split("#", 1)[1]: r["content"] for r in rule_sections(_write(tmp_path, AGENTS))}
    layout = rs.get("Layout", "")
    # only one normative row -> fewer than 2 items -> the Layout section is skipped entirely
    assert layout == ""
    head = rs["Drawing headless"]
    assert "- Keep it that way: the tests must read the same pixels everywhere and never take a GPU unasked." in head
    assert "- Don't edit `vendor/lib/`: commit in the fork." in head
    assert "Some context here" not in head and "Another descriptive sentence" not in head
    assert not any(k.startswith("AGENTS.md") or k == "AGENTS.md — Demo" for k in rs)   # the intro has no rules


def test_row_rules_keeps_only_the_invariant_sentence():
    row = "| `pkg/sim.py` | `Simulation`: holds the scene. `tick(frame)` is the only way to advance. Saves are compact. |"
    assert _row_rules(row) == "`pkg/sim.py`: `tick(frame)` is the only way to advance."
    assert _row_rules("| `pkg/view.py` | Draws things nicely. |") is None


def test_cap_cuts_on_a_line_boundary():
    text = "\n".join(f"line {i} " + "x" * 40 for i in range(50))
    out = _cap(text, 500)
    assert len(out) <= 505 and out.endswith("\n[…]")
    assert out.splitlines()[-2].startswith("line ")                  # last kept line is complete
