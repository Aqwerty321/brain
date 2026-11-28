"""C/C++ indexing: brace-matched body ranges (scip-clang emits none), forked vendor directories, and a real scip-clang
run over a small C repo merged into code.symbols / code.edges. Real database; the slug is removed afterwards."""
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from brain.code.clang import brace_end, forked_dirs
from brain.db import connect

SRC = [
    "int add(int a, int b)",           # 1
    "{",                               # 2
    "    /* a } in a comment */",      # 3
    '    const char *s = "}{";',       # 4
    "    return a + b;",               # 5
    "}",                               # 6
    "int proto(int x);",               # 7
    "typedef struct Vec {",            # 8
    "    float x, y;",                 # 9
    "} Vec;",                          # 10
    "static int kr(int n) { if (n) { return 1; } return 0; }",   # 11
]


def test_brace_end_spans_bodies_and_skips_comments_strings_and_prototypes():
    assert brace_end(SRC, 1) == 6
    assert brace_end(SRC, 7) is None          # a declaration
    assert brace_end(SRC, 8) == 10
    assert brace_end(SRC, 11) == 11            # one-line body: no range needed (start == end)


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"})


@pytest.fixture
def crepo(tmp_path):
    root = tmp_path / "geo"
    (root / "include/geo").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "vendor/fork").mkdir(parents=True)
    (root / "vendor/untouched").mkdir(parents=True)
    (root / "include/geo/geo.h").write_text("#pragma once\ntypedef struct Vec { float x, y; } Vec;\nfloat vec_len(Vec v);\n"
                                            "float vec_dot(Vec a, Vec b);\n")
    (root / "src/geo.c").write_text('#include "geo/geo.h"\n\nfloat vec_dot(Vec a, Vec b)\n{\n    return a.x * b.x + a.y * b.y;\n}\n\n'
                                    "float vec_len(Vec v)\n{\n    float d = vec_dot(v, v);\n    return d;\n}\n")
    (root / "vendor/untouched/lib.c").write_text("int untouched(void) { return 0; }\n")
    _git(root, "init", "-q")
    for i in range(3):   # the fork keeps changing in this repo's own history
        (root / "vendor/fork/fork.c").write_text(f"int forked(void)\n{{\n    return {i};\n}}\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", f"fork change {i}")
    slug = f"pytest-clang-{uuid.uuid4().hex[:8]}"
    yield root, slug
    with connect() as c:
        for t in ("code.edges", "code.chunks", "code.symbols", "code.files", "code.repos"):
            c.execute(f"DELETE FROM {t} WHERE {'slug' if t == 'code.repos' else 'repo'}=%s", (slug,))
    from brain.code.indexer import VAR
    shutil.rmtree(VAR / "scip" / slug, ignore_errors=True)
    for p in (VAR / "bm25").glob(f"{slug}*"):
        p.unlink()


def test_forked_vendor_dirs_are_the_ones_the_repo_keeps_changing(crepo):
    root, _ = crepo
    assert forked_dirs(root) == {"vendor/fork": 3}


def test_a_c_repo_indexes_functions_with_bodies_and_function_level_calls(crepo):
    from brain.code.indexer import index_repo
    root, slug = crepo
    rep = index_repo(root, slug=slug, verbose=False)
    with connect() as c:
        syms = {r[0]: r[1:] for r in c.execute(
            "SELECT name, kind, path, start_line, end_line FROM code.symbols WHERE repo=%s AND valid_to IS NULL", (slug,))}
        calls = c.execute("SELECT s1.name, s2.name FROM code.edges e JOIN code.symbols s1 ON s1.repo=e.repo AND s1.key=e.src "
                          "JOIN code.symbols s2 ON s2.repo=e.repo AND s2.key=e.dst WHERE e.repo=%s AND e.kind='calls'", (slug,)).fetchall()
        indexers = c.execute("SELECT indexers FROM code.repos WHERE slug=%s", (slug,)).fetchone()[0]
    assert syms["vec_len"] == ("function", "src/geo.c", 8, 12)          # the body, not just the name line
    assert syms["vec_dot"][2:] == (3, 6)
    assert syms["Vec"][0] == "class"
    assert ("vec_len", "vec_dot") in calls                               # attributed to the calling function
    assert "forked" in syms and "untouched" not in syms                  # the fork is first-party; the other vendor dir isn't
    assert "scip-clang" in indexers["c/c++"] and "vendor/fork" in indexers["c/c++"]
    assert rep.symbols >= 4
