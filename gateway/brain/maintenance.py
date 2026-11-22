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
    for slug, root in repos:
        if not Path(root).is_dir():
            continue
        try:
            rep = index_repo(Path(root), slug=slug, verbose=False)
            index_repo_docs(Path(root), slug)
            if rep.files_changed:
                from .models import cfg as mcfg
                if mcfg().get("locked"):
                    from .code.embed import embed_repo
                    embed_repo(slug, verbose=False)
            out["reindexed"].append({slug: rep.files_changed})
        except Exception as e:
            out.setdefault("errors", []).append(f"{slug}: {e}")
    with connect() as conn:
        for (slug,) in conn.execute("SELECT slug FROM code.repos").fetchall():
            out["pruned"] += prune(conn, slug)
        days = cfg.get("auto_promote_days", 7)
        if days is not None:
            out["auto_promoted"] = conn.execute(
                "UPDATE brain.memory_docs SET status='approved', decided_at=now(), decided_by='auto-promote' "
                "WHERE status='provisional' AND created_at < now() - make_interval(days => %s)", (int(days),)).rowcount
    out["mirror"] = export_mirror()
    out["backup"] = pg_backup()
    return out
