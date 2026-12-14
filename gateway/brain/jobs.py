"""One heavy job at a time, and never under critical memory pressure (RAM budget: peak <= 18 GB, steady <= 12 GB).

Heavy = indexing a repo (SCIP, chunks, BM25, docs), embedding it, and the nightly job. Each takes the lease: a
Postgres advisory lock held on its own connection, so a holder that crashes releases it with its connection.
brain.jobs records every run for `brain doctor` and for `reconcile()`, which the gateway runs at start-up to mark
runs a restart cut short and to finish the repo refreshes they were doing (plus chunks still missing vectors).
LLM extraction (backfill and session-end events) runs inside Hindsight; the worker starts it only when `pressure_ok`.

Why "not critical" rather than "normal": this Mac sits at "warning" in its steady state (2026-11-28: level 2 in every
sample, swap 3.2 of 4 GB used, while brain's whole stack used 6.7 GB of its 12 GB budget; the rest was other apps).
Waiting for "normal" would stall the nightly job indefinitely, and a heavy job adds 1-2 GB at most."""
from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import time
from pathlib import Path

from .db import connect

log = logging.getLogger("brain.jobs")
LOCK = 0x62726169_6E00   # the heavy-job advisory lock key ("brain\0")
NORMAL, CRITICAL = 1, 4  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
LEVELS = {1: "normal", 2: "warning", 4: "critical"}


class Busy(RuntimeError):
    """The lease is held by another job, or memory pressure stayed above normal."""


def pressure_level() -> int:
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return int(out)
    except Exception:
        return NORMAL   # unknown (not macOS, sysctl missing): never block on it


def pressure_ok() -> bool:
    return pressure_level() < CRITICAL


def wait_for_normal(max_wait_s: float, poll_s: float = 15.0) -> bool:
    deadline = time.monotonic() + max_wait_s
    while not pressure_ok():
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())) or 0.01)
    return True


def holder(conn) -> tuple[str, str, int] | None:
    """(job, who, pid) of the run holding the lease, from its record."""
    return conn.execute("SELECT job, who, pid FROM brain.jobs WHERE finished_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()


@contextlib.contextmanager
def lease(job: str, wait_s: float = 0.0, pressure_wait_s: float = 600.0, who: str = "gateway", pressure: bool = True):
    """Hold the heavy-job lease for the body. Waits up to wait_s for another job to finish, then up to pressure_wait_s
    for memory pressure below critical; raises Busy otherwise. Yields the brain.jobs id. pressure=False skips the
    pressure wait, for a job that relieves pressure (the oMLX restart in omlx_guard)."""
    conn = connect(autocommit=True)
    try:
        deadline = time.monotonic() + wait_s
        while not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK,)).fetchone()[0]:
            if time.monotonic() >= deadline:
                h = holder(conn)
                raise Busy(f"{job}: the lease is held by {h[0]} ({h[1]}, pid {h[2]})" if h else f"{job}: the lease is held")
            time.sleep(min(5.0, max(0.05, deadline - time.monotonic())))
        jid = None
        try:
            if pressure and not wait_for_normal(pressure_wait_s):
                raise Busy(f"{job}: memory pressure stayed {LEVELS.get(pressure_level(), '?')} for {pressure_wait_s:.0f} s")
            jid = conn.execute("INSERT INTO brain.jobs (job, who, pid) VALUES (%s,%s,%s) RETURNING id",
                               (job, who, os.getpid())).fetchone()[0]
            yield jid
            conn.execute("UPDATE brain.jobs SET finished_at=now(), outcome='ok' WHERE id=%s", (jid,))
        except BaseException as e:
            if jid is not None:
                conn.execute("UPDATE brain.jobs SET finished_at=now(), outcome=%s WHERE id=%s", (f"failed: {e!r}"[:300], jid))
            raise
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK,))
    finally:
        conn.close()


def refresh_repo(root: Path, slug: str, who: str = "gateway", wait_s: float = 0.0) -> dict | None:
    """Incremental reindex, docs and missing vectors for one repo, under the lease. None when the lease stayed busy
    (the nightly job refreshes every repo anyway)."""
    from .code.indexer import index_repo
    from .docs.store import index_repo_docs
    from .models import cfg
    try:
        with lease(f"refresh:{slug}", wait_s=wait_s, who=who):
            rep = index_repo(root, slug=slug, verbose=False)
            index_repo_docs(root, slug)
            if cfg().get("locked"):
                from .code.embed import embed_repo
                embed_repo(slug, verbose=False)
            return {"repo": slug, "files_changed": rep.files_changed}
    except Busy as e:
        log.info("refresh skipped: %s", e)
        return None


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def reconcile() -> dict:
    """Gateway start-up: runs that never finished and whose process is gone are marked interrupted, and the repos they
    were indexing, or whose chunks still lack vectors, are refreshed."""
    out: dict = {"interrupted": [], "refreshed": []}
    with connect(autocommit=True) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK,)).fetchone()[0]:
            return out   # a job is running right now (the nightly CLI, say): nothing was interrupted
        try:
            dead = [i for i, pid in conn.execute("SELECT id, pid FROM brain.jobs WHERE finished_at IS NULL") if not _alive(pid)]
            out["interrupted"] = [r[0] for r in conn.execute(
                "UPDATE brain.jobs SET finished_at=now(), outcome='interrupted' WHERE id = ANY(%s) RETURNING job", (dead,))]
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK,))
        slugs = {j.split(":", 1)[1] for j in out["interrupted"] if ":" in j}
        from .models import cfg
        if cfg().get("locked"):
            slugs |= {r[0] for r in conn.execute(
                "SELECT DISTINCT repo FROM code.chunks WHERE valid_to IS NULL AND emb IS NULL AND repo NOT LIKE 'eval-%%'")}
        roots = conn.execute("SELECT slug, root FROM code.repos WHERE slug = ANY(%s) ORDER BY slug", (sorted(slugs),)).fetchall()
    for slug, root in roots:
        if Path(root).is_dir() and refresh_repo(Path(root), slug, who="reconciler", wait_s=120):
            out["refreshed"].append(slug)
    return out
