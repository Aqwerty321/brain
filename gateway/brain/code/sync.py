"""WAKE, fast metadata-only PREFLIGHT, and repository-scoped single-flight SYNCHRONIZE.

Lifecycle guarantees:
  - WAKE: resolves canonical repository root, identity, active generation, and shared Brain namespace.
  - PREFLIGHT: metadata-only check (schema, generation, BM25 artifact, lstat mtime_ns/size_bytes,
    new/deleted/missing/failed files, manifest coverage). Healthy path reads 0 file bodies.
  - SYNCHRONIZE: repository-scoped single-flight (in-process event + cross-process Postgres
    advisory lock keyed by `slug`). Concurrent agents never trigger redundant rebuilds; waiters
    receive the published generation once complete. Healthy repos skip rebuilding entirely.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..db import connect
from .indexer import (
    DEFAULT_EXCLUDE,
    SCHEMA_VERSION,
    IndexReport,
    _compute_repo_identity,
    _is_binary_bytes,
    _is_generated_text,
    bm25_path,
    discover_manifest,
    fast_git_head,
    index_repo,
    repo_slug,
    sha256_text,
)


@dataclass
class RepoIdentity:
    slug: str
    root: Path
    repo_identity: str
    registered: bool
    active_generation: int
    schema_version: int
    sync_status: str
    bank: str
    head_commit: str | None = None


@dataclass
class ManifestCoverage:
    total_inventoried: int = 0
    parsed: int = 0
    represented: int = 0
    partial: int = 0
    failed: int = 0
    excluded: int = 0
    coverage_ratio: float = 1.0


@dataclass
class PreflightReport:
    repo: str
    root: str
    repo_identity: str = ""
    brain_available: bool = True
    registered: bool = False
    healthy: bool = False
    needs_sync: bool = True
    sync_mode: str = "full"  # none | metadata | incremental | full
    active_generation: int = 0
    schema_version: int = 0
    schema_compatible: bool = False
    sync_status: str = "unindexed"
    head_commit: str | None = None
    indexed_head: str | None = None
    new_files: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    failed_files: list[str] = field(default_factory=list)
    partial_files: list[str] = field(default_factory=list)
    metadata_only_files: list[str] = field(default_factory=list)
    renamed_candidates: dict[str, str] = field(default_factory=dict)
    coverage: ManifestCoverage = field(default_factory=ManifestCoverage)
    reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class SyncResult:
    repo: str
    generation: int
    sync_mode: str
    rebuilt: bool
    joined_inflight: bool
    preflight: PreflightReport
    report: IndexReport | None = None
    latency_ms: float = 0.0
    error: str | None = None


def _advisory_key(slug: str) -> int:
    """Deterministic signed 64-bit key for repository-scoped Postgres advisory locks."""
    h = hashlib.sha256(f"brain.sync:{slug}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big", signed=False)
    return val - (1 << 64) if val >= (1 << 63) else val


def resolve_repository(repository_context: str | None = None, header_repo: str | None = None) -> RepoIdentity | None:
    """WAKE: Resolve slug, canonical root, identity, active generation, and shared bank."""
    from ..bootstrap import git_root

    candidate = (repository_context or "").strip() or (header_repo or "").strip()
    if not candidate:
        return None

    with connect() as conn:
        # 1. Try exact slug match first
        row = conn.execute(
            "SELECT slug, root, active_generation, schema_version, sync_status, head_commit, repo_identity "
            "FROM code.repos WHERE slug=%s",
            (candidate,),
        ).fetchone()
        if row:
            root = Path(row[1]).resolve()
            return RepoIdentity(
                slug=row[0], root=root, repo_identity=row[6] or _compute_repo_identity(root, row[0]),
                registered=True, active_generation=int(row[2] or 0), schema_version=int(row[3] or 0),
                sync_status=row[4] or "ready", bank=f"repo-{row[0]}", head_commit=row[5],
            )

        # 2. Treat candidate as a filesystem path
        p = Path(candidate).expanduser()
        if not p.exists():
            return None
        resolved = p.resolve()
        groot = git_root(resolved)
        lookup_root = groot.resolve() if groot is not None else resolved

        row = conn.execute(
            "SELECT slug, root, active_generation, schema_version, sync_status, head_commit, repo_identity "
            "FROM code.repos WHERE root=%s",
            (str(lookup_root),),
        ).fetchone()
        if not row and groot is None:
            row = conn.execute(
                "SELECT slug, root, active_generation, schema_version, sync_status, head_commit, repo_identity "
                "FROM code.repos WHERE %s = root OR %s LIKE root || '/%%' ORDER BY length(root) DESC LIMIT 1",
                (str(resolved), str(resolved)),
            ).fetchone()
        if row:
            root = Path(row[1]).resolve()
            return RepoIdentity(
                slug=row[0], root=root, repo_identity=row[6] or _compute_repo_identity(root, row[0]),
                registered=True, active_generation=int(row[2] or 0), schema_version=int(row[3] or 0),
                sync_status=row[4] or "ready", bank=f"repo-{row[0]}", head_commit=row[5],
            )

        # Unregistered directory / git repo
        slug = repo_slug(lookup_root)
        return RepoIdentity(
            slug=slug, root=lookup_root, repo_identity=_compute_repo_identity(lookup_root, slug),
            registered=False, active_generation=0, schema_version=0,
            sync_status="unindexed", bank=f"repo-{slug}", head_commit=fast_git_head(lookup_root),
        )


_FORK_CACHE: dict[tuple[str, str], dict[str, int]] = {}


def _cached_forks(slug: str, repo_root: Path, settings: dict, head_commit: str | None) -> dict[str, int]:
    forks = settings.get("index_include_dirs")
    if forks is not None:
        return {d: 0 for d in forks}
    if not ((repo_root / "vendor").is_dir() or (repo_root / "third_party").is_dir()):
        return {}
    ck = (slug, head_commit or "")
    if ck not in _FORK_CACHE:
        from .clang import forked_dirs
        _FORK_CACHE[ck] = forked_dirs(repo_root)
    return _FORK_CACHE[ck]


def preflight(slug: str, root: Path | None = None) -> PreflightReport:
    """Extremely fast metadata-only preflight check. Avoids reading/hashing files when mtime_ns+size match."""
    t0 = time.perf_counter()
    with connect() as conn:
        row = conn.execute(
            "SELECT root, head_commit, active_generation, schema_version, sync_status, settings, repo_identity "
            "FROM code.repos WHERE slug=%s",
            (slug,),
        ).fetchone()
        if not row:
            r_path = str(root.resolve()) if root else ""
            return PreflightReport(
                repo=slug, root=r_path, registered=False, healthy=False, needs_sync=bool(root and root.is_dir()),
                sync_mode="full", reasons=["repo_not_registered"],
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        repo_root = (root or Path(row[0])).resolve()
        indexed_head, active_gen, schema_ver, sync_status, settings, repo_id = (
            row[1], int(row[2] or 0), int(row[3] or 0), row[4] or "ready", row[5] or {}, row[6] or ""
        )
        manifest_rows = conn.execute(
            "SELECT path, content_sha256, mtime_ns, size_bytes, file_identity, indexing_status, extraction_status "
            "FROM code.files WHERE repo=%s AND valid_to IS NULL",
            (slug,),
        ).fetchall()
        excl_count = conn.execute("SELECT count(*) FROM code.manifest_exclusions WHERE repo=%s", (slug,)).fetchone()[0]
        chunks_count = conn.execute("SELECT count(*) FROM code.chunks WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchone()[0]

    rep = PreflightReport(
        repo=slug,
        root=str(repo_root),
        repo_identity=repo_id or _compute_repo_identity(repo_root, slug),
        brain_available=True,
        registered=True,
        active_generation=active_gen,
        schema_version=schema_ver,
        schema_compatible=(schema_ver == SCHEMA_VERSION),
        sync_status=sync_status,
        indexed_head=indexed_head,
        head_commit=fast_git_head(repo_root) if repo_root.is_dir() else None,
    )

    if not repo_root.is_dir():
        rep.reasons.append("root_missing")
        rep.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return rep

    if not rep.schema_compatible:
        rep.reasons.append(f"schema_mismatch:{schema_ver}!={SCHEMA_VERSION}")
    if active_gen <= 0:
        rep.reasons.append("no_published_generation")
    if sync_status != "ready":
        rep.reasons.append(f"sync_status:{sync_status}")

    bm25_file = bm25_path(slug, active_gen if active_gen > 0 else None).with_suffix(".npz")
    if chunks_count > 0 and not bm25_file.exists():
        # Fall back to unversioned bm25.npz if legacy migration only
        if not bm25_path(slug).with_suffix(".npz").exists():
            rep.reasons.append("bm25_missing")

    forks = _cached_forks(slug, repo_root, settings, indexed_head)
    disc = discover_manifest(repo_root, DEFAULT_EXCLUDE, tuple(forks))
    rep.missing_files = disc.missing

    db_map = {
        r[0]: {"sha": r[1], "mtime_ns": r[2], "size_bytes": r[3], "file_identity": r[4], "status": r[5], "ext": r[6]}
        for r in manifest_rows
    }
    disk_map = {e.path: e for e in disc.indexable}

    # Check failed/partial files
    for p, info in db_map.items():
        if info["status"] == "failed":
            rep.failed_files.append(p)
        elif info["status"] == "partial":
            rep.partial_files.append(p)

    # Check deleted files (in manifest, absent from disk)
    rep.deleted_files = [p for p in db_map if p not in disk_map]

    # Fast lstat comparison; hash ONLY files whose mtime_ns/size_bytes differ (or are None)
    touch_updates: list[tuple[int, int, str, str]] = []
    for p, fe in disk_map.items():
        cur = db_map.get(p)
        if cur is None:
            # Verify not binary/generated content before flagging as new
            try:
                raw = (repo_root / p).read_bytes()
                if _is_binary_bytes(raw) or _is_generated_text(raw.decode("utf-8", errors="replace")):
                    continue
            except OSError:
                pass
            rep.new_files.append(p)
            continue
        if cur["mtime_ns"] == fe.mtime_ns and cur["size_bytes"] == fe.size_bytes:
            continue
        # Metadata changed or missing -> hash ONLY this candidate file
        try:
            raw = (repo_root / p).read_bytes()
            if _is_binary_bytes(raw) or _is_generated_text(raw.decode("utf-8", errors="replace")):
                rep.modified_files.append(p)
                continue
            sha = sha256_text(raw.decode("utf-8", errors="replace"))
        except OSError:
            rep.modified_files.append(p)
            continue
        if sha == cur["sha"]:
            if cur["mtime_ns"] is None:
                rep.metadata_only_files.append(p)
            else:
                touch_updates.append((fe.mtime_ns, fe.size_bytes, fe.file_identity, p))
        else:
            rep.modified_files.append(p)

    # Persist harmless touch-only mtime updates so the next preflight doesn't re-hash them
    if touch_updates:
        with connect() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE code.files SET mtime_ns=%s, size_bytes=%s, file_identity=%s "
                    "WHERE repo=%s AND path=%s AND valid_to IS NULL",
                    [(m, sz, fid, slug, p) for m, sz, fid, p in touch_updates],
                )

    # Rename detection preview
    if rep.deleted_files and rep.new_files:
        del_by_sha = {db_map[p]["sha"]: p for p in rep.deleted_files if db_map[p].get("sha")}
        for np_path in rep.new_files:
            try:
                n_sha = sha256_text((repo_root / np_path).read_text(errors="replace"))
                if n_sha in del_by_sha:
                    rep.renamed_candidates[np_path] = del_by_sha[n_sha]
            except OSError:
                pass

    total_inv = len(disk_map)
    represented = sum(1 for info in db_map.values() if info["status"] == "represented")
    parsed = sum(1 for info in db_map.values() if info["status"] in ("represented", "partial"))
    failed = len(rep.failed_files)
    partial = len(rep.partial_files)
    excluded = max(excl_count, len(disc.excluded))
    dirty_count = len(rep.new_files) + len(rep.modified_files) + len(rep.deleted_files)
    effective_rep = max(0, represented - len(rep.modified_files) - len(rep.deleted_files))
    rep.coverage = ManifestCoverage(
        total_inventoried=total_inv,
        parsed=parsed,
        represented=effective_rep,
        partial=partial,
        failed=failed,
        excluded=excluded,
        coverage_ratio=round(effective_rep / total_inv, 4) if total_inv else 1.0,
    )

    if rep.new_files:
        rep.reasons.append(f"new:{len(rep.new_files)}")
    if rep.modified_files:
        rep.reasons.append(f"modified:{len(rep.modified_files)}")
    if rep.deleted_files:
        rep.reasons.append(f"deleted:{len(rep.deleted_files)}")
    if rep.failed_files:
        rep.reasons.append(f"failed:{len(rep.failed_files)}")
    if rep.metadata_only_files:
        rep.reasons.append(f"metadata:{len(rep.metadata_only_files)}")
    if rep.head_commit and indexed_head and rep.head_commit != indexed_head and dirty_count == 0 and not rep.reasons:
        # HEAD moved (e.g. empty commit or commit touching excluded docs only); update head_commit cheaply
        with connect() as conn, conn.transaction():
            conn.execute("UPDATE code.repos SET head_commit=%s, last_preflight_at=now() WHERE slug=%s", (rep.head_commit, slug))
        rep.indexed_head = rep.head_commit

    if not rep.schema_compatible or active_gen <= 0 or sync_status != "ready" or "bm25_missing" in rep.reasons:
        rep.sync_mode = "full"
        rep.needs_sync = True
    elif rep.new_files or rep.modified_files or rep.deleted_files or rep.failed_files:
        rep.sync_mode = "incremental"
        rep.needs_sync = True
    elif rep.metadata_only_files:
        rep.sync_mode = "metadata"
        rep.needs_sync = True
    else:
        rep.sync_mode = "none"
        rep.needs_sync = False
        rep.healthy = True
        with connect() as conn, conn.transaction():
            conn.execute("UPDATE code.repos SET last_preflight_at=now() WHERE slug=%s", (slug,))

    rep.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return rep


# ---------------------------------------------------------------------------- Single-flight synchronization
class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: SyncResult | None = None
        self.error: BaseException | None = None


_FLIGHTS_LOCK = threading.Lock()
_FLIGHTS: dict[str, _Flight] = {}


def synchronize(slug: str, root: Path | None = None, force: bool = False,
                include_embeddings: bool = False, wait_timeout_s: float = 120.0) -> SyncResult:
    """Repository-scoped single-flight synchronization.

    Concurrent callers for the same `slug` share one active rebuild: the leader acquires the
    repo-scoped Postgres advisory lock, re-checks preflight, runs incremental/full sync if needed,
    validates & atomically publishes the new generation, and wakes all waiters.
    """
    t0 = time.perf_counter()
    # Fast path before taking single-flight if healthy and not forced
    if not force:
        pf = preflight(slug, root)
        if pf.healthy and not pf.needs_sync:
            return SyncResult(
                repo=slug, generation=pf.active_generation, sync_mode="none",
                rebuilt=False, joined_inflight=False, preflight=pf,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

    with _FLIGHTS_LOCK:
        flight = _FLIGHTS.get(slug)
        is_leader = flight is None
        if is_leader:
            flight = _Flight()
            _FLIGHTS[slug] = flight

    if not is_leader:
        assert flight is not None
        if not flight.event.wait(timeout=wait_timeout_s):
            raise TimeoutError(f"Timed out waiting for in-flight GraphKV sync of {slug!r}")
        if flight.error is not None:
            raise flight.error
        assert flight.result is not None
        return SyncResult(
            repo=flight.result.repo,
            generation=flight.result.generation,
            sync_mode=flight.result.sync_mode,
            rebuilt=False,
            joined_inflight=True,
            preflight=flight.result.preflight,
            report=flight.result.report,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            error=flight.result.error,
        )

    assert flight is not None
    try:
        lock_key = _advisory_key(slug)
        lock_conn = connect(autocommit=True)
        try:
            lock_conn.execute("SELECT pg_advisory_lock(%s)", (lock_key,))
            try:
                pf = preflight(slug, root)
                if not force and pf.healthy and not pf.needs_sync:
                    res = SyncResult(
                        repo=slug, generation=pf.active_generation, sync_mode="none",
                        rebuilt=False, joined_inflight=False, preflight=pf,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
                else:
                    target_root = root or (Path(pf.root) if pf.root else None)
                    if not target_root or not target_root.is_dir():
                        raise ValueError(f"Cannot synchronize {slug!r}: repository root not found")
                    rep = index_repo(target_root, slug=slug, verbose=False, force=force)
                    if include_embeddings:
                        from ..models import cfg as mcfg
                        try:
                            if mcfg().get("locked"):
                                from .embed import embed_repo
                                embed_repo(slug, verbose=False)
                        except Exception:
                            pass
                    pf_after = preflight(slug, target_root)
                    res = SyncResult(
                        repo=slug, generation=rep.generation, sync_mode=rep.sync_mode,
                        rebuilt=(rep.sync_mode != "none"), joined_inflight=False,
                        preflight=pf_after, report=rep,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
            finally:
                lock_conn.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))
        finally:
            lock_conn.close()
        flight.result = res
        return res
    except BaseException as exc:
        flight.error = exc
        raise
    finally:
        with _FLIGHTS_LOCK:
            _FLIGHTS.pop(slug, None)
        flight.event.set()


async def asynchronize(slug: str, root: Path | None = None, force: bool = False,
                       include_embeddings: bool = False, wait_timeout_s: float = 120.0) -> SyncResult:
    """Async wrapper for repository-scoped single-flight synchronization."""
    return await asyncio.to_thread(synchronize, slug, root, force, include_embeddings, wait_timeout_s)
