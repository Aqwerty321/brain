from brain.docs.mdtree import parse

MD = """Intro paragraph before any heading. It explains things.

# Title
Some text.

## Decision
We chose Postgres. Because RAM.

```python
# not a heading
```

### Detail
More.

## Consequences
Fine.
"""


def test_tree_structure():
    nodes = parse(MD, "doc")
    titles = [(n.node_id, n.level, n.title, n.parent) for n in nodes]
    assert titles[0][2] == "doc" and titles[0][1] == 0          # preamble
    assert ("0002", 1, "Title", "0001") == titles[1][:4] or titles[1][2] == "Title"
    dec = next(n for n in nodes if n.title == "Decision")
    det = next(n for n in nodes if n.title == "Detail")
    con = next(n for n in nodes if n.title == "Consequences")
    assert det.parent == dec.node_id and con.parent == next(n for n in nodes if n.title == "Title").node_id
    assert "# not a heading" in dec.text and dec.subtree_end >= det.end_line
    assert dec.lead.startswith("We chose Postgres")
