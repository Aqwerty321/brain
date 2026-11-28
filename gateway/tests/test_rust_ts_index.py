"""Rust via rust-analyzer (one SCIP run per crate, offline, paths made repo-relative) and the tree-sitter fallback for
code no SCIP indexer covers (here JavaScript, and a .rs file outside any crate). Real database; slug removed after."""
import shutil
import uuid

import pytest

from brain.code import treesitter
from brain.db import connect

MISSING = shutil.which("rust-analyzer") is None or not {"rust", "javascript"} <= treesitter.available()
pytestmark = pytest.mark.skipif(MISSING, reason="rust-analyzer or the cached tree-sitter grammars are missing")


@pytest.fixture
def poly(tmp_path):
    root = tmp_path / "poly"
    (root / "geom/src").mkdir(parents=True)
    (root / "web").mkdir()
    (root / "tools").mkdir()
    (root / "geom/Cargo.toml").write_text('[package]\nname = "geom"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n')
    (root / "geom/src/lib.rs").write_text(
        "/// Area of a rectangle.\npub fn area(w: f64, h: f64) -> f64 {\n    w * h\n}\n\n"
        "pub fn double_area(w: f64, h: f64) -> f64 {\n    let a = area(w, h);\n    2.0 * a\n}\n")
    (root / "web/app.js").write_text("class Gallery {\n  render() {\n    return 1;\n  }\n}\n\n"
                                     "function boot() {\n  new Gallery().render();\n}\n")
    (root / "tools/stray.rs").write_text("fn helper() -> u8 {\n    7\n}\n")
    slug = f"pytest-poly-{uuid.uuid4().hex[:8]}"
    yield root, slug
    with connect() as c:
        for t in ("code.edges", "code.chunks", "code.symbols", "code.files", "code.repos"):
            c.execute(f"DELETE FROM {t} WHERE {'slug' if t == 'code.repos' else 'repo'}=%s", (slug,))
    from brain.code.indexer import VAR
    shutil.rmtree(VAR / "scip" / slug, ignore_errors=True)
    for p in (VAR / "bm25").glob(f"{slug}*"):
        p.unlink()


def test_rust_crates_and_the_tree_sitter_fallback_index(poly):
    from brain.code.indexer import index_repo
    root, slug = poly
    index_repo(root, slug=slug, verbose=False)
    with connect() as c:
        syms = {(r[0], r[2]): r for r in c.execute(
            "SELECT name, kind, path, start_line, end_line FROM code.symbols WHERE repo=%s AND valid_to IS NULL", (slug,))}
        calls = set(c.execute("SELECT s1.name, s2.name FROM code.edges e JOIN code.symbols s1 ON s1.repo=e.repo AND s1.key=e.src "
                              "JOIN code.symbols s2 ON s2.repo=e.repo AND s2.key=e.dst WHERE e.repo=%s AND e.kind='calls'",
                              (slug,)).fetchall())
        indexers = c.execute("SELECT indexers FROM code.repos WHERE slug=%s", (slug,)).fetchone()[0]
    assert syms[("area", "geom/src/lib.rs")][1:] == ("function", "geom/src/lib.rs", 1, 4)   # repo-relative; doc comment + body
    assert ("double_area", "area") in calls                                               # rust-analyzer resolves calls
    assert syms[("Gallery", "web/app.js")][1] == "class" and syms[("render", "web/app.js")][1] == "method"
    assert syms[("boot", "web/app.js")][3:] == (7, 9)
    assert syms[("helper", "tools/stray.rs")][1] == "function"                            # outside the crate: tree-sitter
    assert "geom" in indexers["rust"] and "javascript" in indexers["tree-sitter"]


def test_a_type_and_its_impl_are_one_symbol(tmp_path):
    from brain.code.treesitter import graph
    (tmp_path / "j.rs").write_text("struct J {\n    x: u8,\n}\n\nimpl J {\n    fn get(&self) -> u8 {\n        self.x\n    }\n}\n")
    g = graph(tmp_path, ["j.rs"], "p")
    names = sorted((s.name, s.kind, s.start_line) for s in g.symbols.values())
    assert names == [("J", "class", 1), ("get", "method", 6)]
    assert len(g.edges) == len({(e.src, e.dst, e.kind) for e in g.edges})
