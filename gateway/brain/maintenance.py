"""Nightly maintenance, backup and the Markdown mirror (source of truth for rebuilds).

Mirror (~/brain/mirror, its own git repo) holds only what cannot be recomputed from source repos:
  memories/<bank>/<document_id>.md   retained content + governance frontmatter
  code/<repo>/repo.json              registry entry (root, settings, indexers)
  code/<repo>/learned_edges.tsv      Hebbian co-activation + memory->code links (weights, evidence)
  docs/<repo|global>/<doc>.summaries.md   LLM node summaries (expensive to regenerate)
Everything else (SCIP graph, chunks, BM25, vectors, doc trees) is rebuilt from the repos.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path

from .db import connect

ROOT = Path.home() / "brain"
MIRROR = ROOT / "mirror"
BACKUPS = ROOT / "backups"
PG_BIN = Path("/opt/homebrew/opt/postgresql@18/bin")
KEEP_DAILIES = 14


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


def export_mirror() -> dict:
    counts = {"memories": 0, "repos": 0, "edges": 0, "doc_summaries": 0}
    with connect() as conn:
        for doc_id, bank, repo, kind, source, status, content, red, sess, created, decided_at, decided_by in conn.execute(
                "SELECT document_id, bank, repo, kind, source, status, content, redactions, session_id, created_at, decided_at, decided_by "
                "FROM brain.memory_docs WHERE status <> 'rejected' ORDER BY created_at"):
            d = MIRROR / "memories" / _safe(bank)
            d.mkdir(parents=True, exist_ok=True)
            fm = {"document_id": doc_id, "bank": bank, "repo": repo, "kind": kind, "source": source, "status": status,
                  "redactions": list(red or []), "session_id": sess, "created_at": str(created),
                  "decided_at": str(decided_at) if decided_at else None, "decided_by": decided_by}
            (d / f"{doc_id}.md").write_text("---\n" + json.dumps(fm, indent=1) + "\n---\n" + content.rstrip() + "\n")
            counts["memories"] += 1
        # rejected memories must disappear from the mirror too (a reject is a delete)
        live = {r[0] for r in conn.execute("SELECT document_id FROM brain.memory_docs WHERE status <> 'rejected'")}
        for f in (MIRROR / "memories").rglob("*.md") if (MIRROR / "memories").exists() else []:
            if f.stem not in live:
                f.unlink()
        for slug, root, settings, indexers in conn.execute("SELECT slug, root, settings, indexers FROM code.repos ORDER BY slug"):
            d = MIRROR / "code" / _safe(slug)
            d.mkdir(parents=True, exist_ok=True)
            (d / "repo.json").write_text(json.dumps({"slug": slug, "root": root, "settings": settings, "indexers": indexers}, indent=1) + "\n")
            rows = conn.execute(
                "SELECT src, dst, kind, weight, count, evidence, last_activated FROM code.edges "
                "WHERE repo=%s AND kind IN ('coactivated','applies_to','semantic') ORDER BY kind, src, dst", (slug,)).fetchall()
            with open(d / "learned_edges.tsv", "w") as f:
                f.write("src\tdst\tkind\tweight\tcount\tevidence\tlast_activated\n")
                for r in rows:
                    f.write("\t".join("" if v is None else str(v) for v in r) + "\n")
            counts["repos"] += 1
            counts["edges"] += len(rows)
        for doc_id, path, repo, rel, title in conn.execute(
                "SELECT d.id, d.path, d.repo, d.rel_path, d.title FROM docs.documents d WHERE d.valid_to IS NULL "
                "AND EXISTS (SELECT 1 FROM docs.nodes n WHERE n.doc_id=d.id AND n.summary IS NOT NULL)"):
            nodes = conn.execute("SELECT node_id, title, summary FROM docs.nodes WHERE doc_id=%s AND summary IS NOT NULL ORDER BY start_line",
                                 (doc_id,)).fetchall()
            d = MIRROR / "docs" / _safe(repo or "global")
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{_safe(rel or Path(path).name)}.summaries.md").write_text(
                f"# {title}\nsource: {path}\n\n" + "\n".join(f"- {nid} {t}: {s}" for nid, t, s in nodes) + "\n")
            counts["doc_summaries"] += 1
    git = lambda *a: subprocess.run(["git", "-C", str(MIRROR), *a], capture_output=True, text=True)  # noqa: E731
    git("add", "-A")
    if git("status", "--porcelain").stdout.strip():
        git("commit", "-q", "-m", f"mirror {dt.datetime.now():%Y-%m-%d %H:%M}")
        counts["committed"] = True
    return counts


def pg_backup() -> dict:
    BACKUPS.mkdir(parents=True, exist_ok=True)
    dest = BACKUPS / f"brain-{dt.date.today():%Y%m%d}.dump"
    proc = subprocess.run([str(PG_BIN / "pg_dump"), "-Fc", "-d", "brain", "-f", str(dest)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pg_dump failed: {proc.stderr[-500:]}")
    dumps = sorted(BACKUPS.glob("brain-*.dump"))
    for old in dumps[:-KEEP_DAILIES]:  # retention: keep the newest 14 dailies (rotation of our own backups)
        old.unlink()
    return {"backup": str(dest), "bytes": dest.stat().st_size, "kept": min(len(dumps), KEEP_DAILIES)}


RESTORE_DB = "brain_restore_check"   # scratch database owned by the restore test; nothing else uses this name
RESTORE_TABLES = ("brain.memory_docs", "brain.events", "code.repos", "code.symbols", "code.chunks", "docs.documents")


def restore_test() -> dict:
    """Restore the newest pg_dump into a scratch database and compare row counts with the live database: proof that
    the backups restore, not only that they exist. The scratch database is dropped afterwards; the result is kept in
    brain.kv (`restore_test`) for `brain doctor`."""
    import time
    dumps = sorted(BACKUPS.glob("brain-*.dump"))
    if not dumps:
        raise RuntimeError("no pg_dump to restore (brain backup)")
    dump, t0 = dumps[-1], time.time()

    def pg(tool: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(PG_BIN / tool), *args], capture_output=True, text=True)

    def counts(db: str) -> dict[str, int]:
        sql = " UNION ALL ".join(f"SELECT '{t}', count(*) FROM {t}" for t in RESTORE_TABLES)
        out = pg("psql", "-d", db, "-At", "-F", "\t", "-c", sql)
        if out.returncode != 0:
            raise RuntimeError(f"psql {db}: {out.stderr.strip()[-300:]}")
        return {t: int(n) for t, n in (line.split("\t") for line in out.stdout.splitlines())}

    res: dict = {"dump": dump.name, "ok": False}
    pg("dropdb", "--if-exists", RESTORE_DB)
    made = pg("createdb", RESTORE_DB)
    if made.returncode != 0:
        raise RuntimeError(f"createdb: {made.stderr.strip()[-300:]}")
    try:
        r = pg("pg_restore", "--no-owner", "--no-privileges", "-d", RESTORE_DB, str(dump))
        errors = [line for line in r.stderr.splitlines() if "error" in line.lower()]
        restored, live = counts(RESTORE_DB), counts("brain")
        # the dump is up to a day older than the live database: every table must come back, at a plausible size
        short = {t: (restored.get(t, 0), live[t]) for t in RESTORE_TABLES
                 if live[t] and not 0.5 * live[t] <= restored.get(t, 0) <= 1.5 * live[t]}
        res.update(restored=restored, live=live, ok=not errors and not short)
        if errors or short:
            res["error"] = "; ".join(errors[:3]) or f"row counts off: {short}"
    except Exception as e:
        res["error"] = str(e)[:300]
    finally:
        pg("dropdb", "--if-exists", RESTORE_DB)
        res["seconds"] = round(time.time() - t0)
        with connect() as conn:
            conn.execute("INSERT INTO brain.kv (k, v) VALUES ('restore_test', %s::jsonb) ON CONFLICT (k) DO UPDATE "
                         "SET v=EXCLUDED.v, updated_at=now()", (json.dumps(res),))
    return res


def nightly() -> dict:
    """Reindex registered repos (incremental), prune decayed Hebbian edges, auto-promote old provisional
    memories (config: config/brain.json auto_promote_days, default 7; null disables), mirror, backup."""
    from .code.indexer import index_repo
    from .docs.store import index_repo_docs
    from .learning import prune
    cfg_path = ROOT / "config/brain.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    out: dict = {"reindexed": [], "pruned": 0}
    with connect() as conn:
        repos = conn.execute("SELECT slug, root FROM code.repos WHERE NOT slug LIKE 'eval-%%'").fetchall()
    from .jobs import Busy, lease
    try:   # one heavy job at a time, under normal memory pressure (waits for a running bootstrap or refresh)
        with lease("nightly", wait_s=1800, pressure_wait_s=1800, who="nightly"):
            for slug, root in repos:
                if not Path(root).is_dir():
                    continue
                try:
                    rep = index_repo(Path(root), slug=slug, verbose=False)
                    index_repo_docs(Path(root), slug)
                    from .bootstrap import sync_adr_decisions
                    adr = sync_adr_decisions(slug, Path(root))   # ADRs written or edited since the last run -> decision memories
                    if adr["new"] or adr["changed"]:
                        out.setdefault("adr_synced", {})[slug] = adr
                    from .models import cfg as mcfg
                    if mcfg().get("locked"):   # incremental: only chunks still missing a vector
                        from .code.embed import embed_repo
                        embed_repo(slug, verbose=False)
                    out["reindexed"].append({slug: rep.files_changed})
                except Exception as e:
                    out.setdefault("errors", []).append(f"{slug}: {e}")
    except Busy as e:
        out.setdefault("errors", []).append(f"reindex skipped: {e}")
    # re-check session-derived memories against their transcripts before any of them can auto-promote: a read
    # the live hooks missed must quarantine the memory, not let it become approved unseen
    recheck_ok = True
    try:
        from .bootstrap import retaint
        out["requarantined"] = [r["document_id"] for r in retaint(tighten_only=True) if r["result"].startswith("quarantined")]
    except Exception as e:
        recheck_ok = False
        out.setdefault("errors", []).append(f"taint re-check failed ({e}): auto-promotion skipped")
    with connect() as conn:
        for (slug,) in conn.execute("SELECT slug FROM code.repos").fetchall():
            out["pruned"] += prune(conn, slug)
        days = cfg.get("auto_promote_days", 7)
        if days is not None and recheck_ok:
            out["auto_promoted"] = conn.execute(
                "UPDATE brain.memory_docs SET status='approved', decided_at=now(), decided_by='auto-promote' "
                "WHERE status='provisional' AND created_at < now() - make_interval(days => %s)", (int(days),)).rowcount
        # per-session kv (browser-pane origin state, brief delivery, deploy-safety stamps) only matters while a
        # session is live
        out["session_kv_pruned"] = conn.execute(
            "DELETE FROM brain.kv WHERE (k LIKE 'browser.%%' OR k LIKE 'brief.%%' OR k LIKE 'dsafety.%%') "
            "AND updated_at < now() - interval '7 days'").rowcount
        # per-context bookkeeping of the evidence bundle and the guardrail anti-nag
        out["session_rows_pruned"] = sum(conn.execute(f"DELETE FROM {t} WHERE ts < now() - interval '{age}'").rowcount for t, age in (
            ("brain.call_bindings", "1 day"), ("brain.served_evidence", "1 day"), ("brain.guardrail_hits", "7 days")))
    out["mirror"] = export_mirror()
    out["backup"] = pg_backup()
    try:   # one-line summaries for long doc sections (search + doc_tree), longest docs first, capped per night
        from .docs.summarize import summarise_pending
        with lease("docs-summarize", wait_s=600, pressure_wait_s=1800, who="nightly"):
            out["docs_summarised"] = summarise_pending()
    except Exception as e:
        out.setdefault("errors", []).append(f"docs summaries: {e}")
    with connect() as conn:   # opted-in repos: refresh the coverage map weekly
        due = [r[0] for r in conn.execute(
            "SELECT r.slug FROM code.repos r LEFT JOIN code.cov_runs c ON c.repo = r.slug WHERE (r.settings->>'coverage_map')::boolean "
            "AND (c.ran_at IS NULL OR c.ran_at < now() - interval '7 days') ORDER BY r.slug")]
    for slug in due:
        try:
            from .code.coverage_map import build
            with lease(f"coverage:{slug}", wait_s=600, pressure_wait_s=1800, who="nightly"):
                out.setdefault("coverage_map", {})[slug] = {k: v for k, v in build(slug).items() if k != "repo"}
        except Exception as e:
            out.setdefault("errors", []).append(f"coverage map {slug}: {e}")
    with connect() as conn:   # weekly self-eval: one EVAL.md row per suite and set
        last_eval = conn.execute("SELECT updated_at > now() - interval '7 days' FROM brain.kv WHERE k='selfeval'").fetchone()
    if not (last_eval and last_eval[0]):
        try:
            from .evals import SUITES, run as run_evals
            with lease("eval", wait_s=600, pressure_wait_s=1800, who="nightly"):
                rows = run_evals(list(SUITES), "weekly", do_record=True)
            out["selfeval"] = [f"{r['suite']} {r['set']}: {r['result']}" for r in rows]
            with connect() as conn:
                conn.execute("INSERT INTO brain.kv (k, v) VALUES ('selfeval', %s::jsonb) ON CONFLICT (k) DO UPDATE SET v=EXCLUDED.v, "
                             "updated_at=now()", (json.dumps(out["selfeval"]),))
        except Exception as e:
            out.setdefault("errors", []).append(f"self-eval: {e}")
    with connect() as conn:   # weekly: prove the newest dump restores
        last = conn.execute("SELECT updated_at > now() - interval '7 days' FROM brain.kv WHERE k='restore_test'").fetchone()
    if not (last and last[0]):
        try:
            with lease("restore-test", wait_s=600, pressure_wait_s=1800, who="nightly"):
                r = restore_test()
            out["restore_test"] = {k: r[k] for k in ("dump", "ok", "seconds")} | ({"error": r["error"]} if "error" in r else {})
        except Exception as e:
            out.setdefault("errors", []).append(f"restore test: {e}")
    return out


def rebuild(verbose: bool = True) -> dict:
    """Recreate every index from the Markdown mirror + source repos into the database selected by
    BRAIN_PG_DSN (use a scratch DB to test). Code graph, chunks, BM25, docs trees are re-derived from
    the repos; learned edges are restored from mirror/code/<repo>/learned_edges.tsv; vectors are
    re-embedded if models are locked. Memories (mirror/memories) are re-retained by `rebuild_memories`."""
    from .code.indexer import index_repo
    from .docs.store import index_repo_docs
    from .migrate import migrate
    out: dict = {"migrations": migrate(verbose=False), "repos": {}}
    for repo_json in sorted((MIRROR / "code").glob("*/repo.json")):
        meta = json.loads(repo_json.read_text())
        slug, root = meta["slug"], Path(meta["root"])
        if not root.is_dir():
            out["repos"][slug] = "source missing"
            continue
        rep = index_repo(root, slug=slug, verbose=False)
        docs = index_repo_docs(root, slug)
        restored = 0
        tsv = repo_json.parent / "learned_edges.tsv"
        if tsv.exists():
            rows = []
            for line in tsv.read_text().splitlines()[1:]:
                src, dst, kind, w, cnt, ev, last = (line.split("\t") + [""] * 7)[:7]
                rows.append((slug, src, dst, kind, float(w or 0), int(cnt or 1), int(ev or 0), last or None))
            with connect() as conn, conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO code.edges (repo, src, dst, kind, weight, count, evidence, last_activated)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (repo, src, dst, kind) DO UPDATE SET
                       weight=EXCLUDED.weight, count=EXCLUDED.count, evidence=EXCLUDED.evidence, last_activated=EXCLUDED.last_activated""",
                    rows)
            restored = len(rows)
        from .models import cfg as mcfg
        if mcfg().get("locked"):
            from .code.embed import embed_repo
            embed_repo(slug, verbose=False)
        out["repos"][slug] = {"symbols": rep.symbols, "chunks": rep.chunks_written, "edges": rep.edges,
                              "docs": docs["docs"], "learned_edges_restored": restored}
    if verbose:
        print(json.dumps(out, indent=1))
    return out
