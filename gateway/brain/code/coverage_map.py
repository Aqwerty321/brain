"""Coverage-based test mapping: which tests actually execute a given line (pytest-cov dynamic contexts).

The call graph guesses "tests for X" from references; coverage knows. `build(slug)` runs the repo's own test command
under coverage with one context per test (`--cov-context=test`), in place, with the data file and pytest's cache kept
out of the repo (COVERAGE_FILE in brain/var, `-p no:cacheprovider`), and stores an inverted index:
code.cov_lines (repo, path, line) -> test indexes, code.cov_tests (repo, idx) -> pytest node id, and code.cov_runs
(the run, with each measured file's sha256 so a file edited since reports its map as stale, not wrong).
Opt-in per repo (settings.coverage_map); the nightly job refreshes opted-in repos weekly under the heavy-job lease.
Needs pytest-cov in the repo's own environment. Timing-sensitive tests (`-m "not perf"`) are skipped under coverage."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import time
from pathlib import Path

from ..db import connect

VAR = Path.home() / "brain/var/cov"


def numbits_to_lines(blob: bytes) -> list[int]:
    """coverage.py's numbits encoding: bit i of byte b set = line b*8+i was executed."""
    return [b * 8 + i for b, byte in enumerate(blob) for i in range(8) if byte >> i & 1]


def parse_test_command(test_cmd: str) -> tuple[str, list[str]]:
    """(cwd prefix, argv) for the repo's test command `[cd DIR && ]PYTHON -m pytest ARGS`; raises if it isn't one."""
    m = re.fullmatch(r"\s*(?:cd\s+(\S+)\s*&&\s*)?(\S*python[\d.]*)\s+-m\s+pytest\b(.*)", test_cmd or "")
    if not m:
        raise ValueError(f"not a `python -m pytest` command: {test_cmd!r}")
    return m.group(1) or ".", [m.group(2), "-m", "pytest", *shlex.split(m.group(3))]


def build(slug: str, timeout_s: int = 3600) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT root, settings->'profile'->'commands'->>'test' FROM code.repos WHERE slug=%s", (slug,)).fetchone()
    if not row:
        raise ValueError(f"unknown repo {slug!r}")
    root, test_cmd = Path(row[0]), row[1]
    sub, argv = parse_test_command(test_cmd)
    cwd = (root / sub).resolve()
    # a venv's python is a symlink: resolving it would leave the venv (and its pytest-cov) behind
    py = argv[0] if Path(argv[0]).is_absolute() else os.path.normpath(cwd / argv[0]) if "/" in argv[0] else argv[0]
    check = subprocess.run([py, "-c", "import pytest_cov"], cwd=cwd, capture_output=True, text=True)
    if check.returncode != 0:
        raise RuntimeError(f"pytest-cov is not installed in {py}")
    VAR.mkdir(parents=True, exist_ok=True)
    data = VAR / f"{slug}.coverage"
    data.unlink(missing_ok=True)
    cmd = [py, *argv[1:], f"--cov={root}", "--cov-context=test", "--cov-report=", "-p", "no:cacheprovider", "-m", "not perf"]
    # (no extra -q: the repo's command usually has one, and -qq drops the "N passed" line the summary is read from)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s,
                          env={**os.environ, "COVERAGE_FILE": str(data)})
    seconds = round(time.time() - t0)
    if not data.exists():
        raise RuntimeError(f"no coverage data (exit {proc.returncode}): {proc.stdout[-300:]} {proc.stderr[-300:]}")
    out_lines = (proc.stdout + "\n" + proc.stderr).splitlines()
    summary = next((line for line in reversed(out_lines) if re.search(r"\d+ (passed|failed|error)", line)), "")
    res = store(slug, root, data, seconds, summary or f"exit {proc.returncode}: {' | '.join(out_lines[-3:])[:180]}")
    return res | {"exit": proc.returncode}


def store(slug: str, root: Path, data: Path, seconds: int, summary: str = "") -> dict:
    db = sqlite3.connect(f"file:{data}?mode=ro", uri=True)
    try:
        files = dict(db.execute("SELECT id, path FROM file"))
        contexts = {}
        for cid, ctx in db.execute("SELECT id, context FROM context"):
            node = ctx.rsplit("|", 1)[0] if "|" in ctx else ctx
            if node:   # "" = executed outside any test (imports, collection)
                contexts[cid] = node
        line_bits = db.execute("SELECT file_id, context_id, numbits FROM line_bits").fetchall()
        # branch coverage (`branch = true`, stratakinesis) stores arcs (from, to) instead; negative = entry/exit
        arcs = db.execute("SELECT file_id, context_id, fromno, tono FROM arc").fetchall() if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='arc'").fetchone() else []
    finally:
        db.close()
    executed = [(f, c, numbits_to_lines(bits)) for f, c, bits in line_bits]
    by_fc: dict[tuple[int, int], set[int]] = {}
    for f, c, a, b in arcs:
        by_fc.setdefault((f, c), set()).update(n for n in (a, b) if n > 0)
    executed += [(f, c, sorted(ns)) for (f, c), ns in by_fc.items()]
    nodes = sorted(set(contexts.values()))
    idx = {n: i for i, n in enumerate(nodes)}
    lines: dict[tuple[str, int], set[int]] = {}
    shas: dict[str, str] = {}
    root_s = str(root.resolve()) + "/"
    for fid, cid, executed_lines in executed:
        if cid not in contexts:
            continue
        path = files.get(fid, "")
        if not path.startswith(root_s):
            continue
        rel = path[len(root_s):]
        if rel not in shas:
            try:
                shas[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
            except OSError:
                continue
        t = idx[contexts[cid]]
        for ln in executed_lines:
            lines.setdefault((rel, ln), set()).add(t)
    with connect() as conn, conn.transaction():
        conn.execute("DELETE FROM code.cov_lines WHERE repo=%s", (slug,))
        conn.execute("DELETE FROM code.cov_tests WHERE repo=%s", (slug,))
        with conn.cursor() as cur:
            with cur.copy("COPY code.cov_tests (repo, idx, node_id) FROM STDIN") as cp:
                for n, i in idx.items():
                    cp.write_row((slug, i, n))
            with cur.copy("COPY code.cov_lines (repo, path, line, tests) FROM STDIN") as cp:
                for (rel, ln), ts in lines.items():
                    cp.write_row((slug, rel, ln, sorted(ts)))
        conn.execute("INSERT INTO code.cov_runs (repo, ran_at, tests, seconds, summary, files) VALUES (%s, now(), %s, %s, %s, %s::jsonb) "
                     "ON CONFLICT (repo) DO UPDATE SET ran_at=now(), tests=EXCLUDED.tests, seconds=EXCLUDED.seconds, "
                     "summary=EXCLUDED.summary, files=EXCLUDED.files", (slug, len(nodes), seconds, summary[:200], json.dumps(shas)))
    return {"repo": slug, "tests": len(nodes), "files": len(shas), "lines": len(lines), "seconds": seconds, "summary": summary}


def covering_tests(conn, slug: str, path: str, start: int, end: int, root: Path | None = None) -> tuple[list[str], str] | None:
    """(pytest node ids that executed any line of path:start-end, freshness note), or None when there is no map for the
    file. The note says when the file changed since the coverage run (the lines may have moved)."""
    run = conn.execute("SELECT ran_at, files->>%s FROM code.cov_runs WHERE repo=%s", (path, slug)).fetchone()
    if not run or run[1] is None:
        return None
    rows = conn.execute("SELECT DISTINCT unnest(tests) FROM code.cov_lines WHERE repo=%s AND path=%s AND line BETWEEN %s AND %s",
                        (slug, path, start, end)).fetchall()
    ids = [r[0] for r in rows]
    nodes = [r[0] for r in conn.execute("SELECT node_id FROM code.cov_tests WHERE repo=%s AND idx = ANY(%s) ORDER BY node_id",
                                         (slug, ids))] if ids else []
    note = f"coverage {run[0]:%Y-%m-%d}"
    if root is not None:
        try:
            if hashlib.sha256((root / path).read_bytes()).hexdigest() != run[1]:
                note += f"; {path} changed since, so lines may have shifted"
        except OSError:
            pass
    return nodes, note
