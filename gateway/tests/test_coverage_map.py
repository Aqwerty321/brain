"""Coverage-based test mapping: the coverage.py data file (pytest-cov contexts) becomes line -> tests, and impact answers
use it. The data file is built by hand in coverage.py's SQLite layout; real database."""
import sqlite3
import uuid

import pytest

from brain.code.coverage_map import numbits_to_lines, store, parse_test_command, covering_tests
from brain.db import connect


def test_numbits_and_test_command_parsing():
    assert numbits_to_lines(bytes([0b00000110, 0, 0b1])) == [1, 2, 16]
    assert parse_test_command("cd gateway && ../.venvs/brain/bin/python -m pytest -q") == ("gateway", ["../.venvs/brain/bin/python", "-m", "pytest", "-q"])
    assert parse_test_command(".venv/bin/python -m pytest -q") == (".", [".venv/bin/python", "-m", "pytest", "-q"])
    with pytest.raises(ValueError):
        parse_test_command("npm test")


def _nums_to_numbits(lines):
    out = bytearray(max(lines) // 8 + 1)
    for n in lines:
        out[n // 8] |= 1 << (n % 8)
    return bytes(out)


@pytest.fixture
def covered(tmp_path):
    slug = f"pytest-cov-{uuid.uuid4().hex[:8]}"
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/geo.py").write_text("def area(w, h):\n    if w < 0:\n        raise ValueError\n    return w * h\n\n\ndef unused():\n    return 1\n")
    data = tmp_path / ".coverage"
    db = sqlite3.connect(data)
    db.executescript("CREATE TABLE file (id INTEGER PRIMARY KEY, path TEXT); CREATE TABLE context (id INTEGER PRIMARY KEY, context TEXT);"
                     "CREATE TABLE line_bits (file_id INTEGER, context_id INTEGER, numbits BLOB);")
    db.execute("INSERT INTO file VALUES (1, ?)", (str(root / "pkg/geo.py"),))
    db.executemany("INSERT INTO context VALUES (?, ?)", [(1, ""), (2, "tests/test_geo.py::test_area|run"),
                                                         (3, "tests/test_geo.py::test_negative|run")])
    db.executemany("INSERT INTO line_bits VALUES (1, ?, ?)", [(1, _nums_to_numbits([1, 7])),          # import time
                                                             (2, _nums_to_numbits([2, 4])),          # happy path
                                                             (3, _nums_to_numbits([2, 3]))])         # the raise
    db.commit()
    db.close()
    yield slug, root, data
    with connect() as c:
        for t in ("code.cov_lines", "code.cov_tests", "code.cov_runs"):
            c.execute(f"DELETE FROM {t} WHERE repo=%s", (slug,))


def test_line_to_tests_and_staleness(covered):
    slug, root, data = covered
    assert store(slug, root, data, seconds=1)["tests"] == 2
    with connect() as c:
        assert covering_tests(c, slug, "pkg/geo.py", 3, 3, root)[0] == ["tests/test_geo.py::test_negative"]
        assert covering_tests(c, slug, "pkg/geo.py", 1, 4, root)[0] == ["tests/test_geo.py::test_area", "tests/test_geo.py::test_negative"]
        assert covering_tests(c, slug, "pkg/geo.py", 7, 8, root)[0] == []     # only ran at import: no test executes it
        assert covering_tests(c, slug, "pkg/other.py", 1, 9, root) is None     # no map for that file
        (root / "pkg/geo.py").write_text("# edited\n" + (root / "pkg/geo.py").read_text())
        assert "changed since" in covering_tests(c, slug, "pkg/geo.py", 1, 4, root)[1]
