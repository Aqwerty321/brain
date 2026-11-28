"""Repo bootstrap + backfill pipelines: bring a repository into brain on first contact.

`brain bootstrap [path]` (and, automatically, the SessionStart hook for an unknown git repo):
  1. index code (SCIP) + docs trees (+ vectors when models are locked)
  2. repo profile (deterministic): languages, build/test/lint/run/release commands, CI steps, toolchain
     -> code.repos.settings['profile'] (injected at SessionStart) + a `fact` memory
  3. backfills, queued as `backfill.retain` events (the worker retains them once Hindsight is up):
       ADR decisions  -> `decision` memories, timestamped with the ADR's own date (supersession order)
       rule sections of CLAUDE.md / AGENTS.md / CONTRIBUTING.md -> `constraint` memories
       past Claude Code sessions in this repo (conversation condensates) -> `observation` memories
     every backfilled memory is provisional, redacted, and tagged with its source.
Idempotent: a per-repo marker of backfilled sources prevents duplicates on re-runs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import tomllib
from collections import Counter
from pathlib import Path

from .db import connect
from .taint import CLAUDE_PROJECTS, UNBOUND, transcript_for, transcript_taint
# CLAUDE.md is deliberately excluded: Claude Code already loads it into every session (duplicating it as
# memory adds tokens, not knowledge, and project CLAUDE.md files often hold generic agent prompts rather
# than repo invariants). These files are NOT auto-loaded by Claude Code, so their rules are worth surfacing.
RULE_FILES = ("AGENTS.md", "CONTRIBUTING.md", ".github/copilot-instructions.md", ".cursorrules", "docs/CONVENTIONS.md")
RULE_LINE = re.compile(r"\b(must|never|always|do not|don't|avoid|required|forbidden|prefer|only)\b", re.I)
# a section whose TITLE says it is normative keeps all its items (e.g. "Checks" is a bare command list)
RULE_TITLE = re.compile(r"(?i)\b(invariants?|rules?|conventions?|checks?|guidelines?|constraints?|requirements?|"
                        r"polic(y|ies)|commits?|branch(es|ing)?|code style|style guide|security|releas(e|ing)|"
                        r"do(n't| not)|must|never|always)\b")
# an item that opens with an imperative verb is a rule even without a modal ("Use Conventional Commits")
IMPERATIVE = re.compile(r"(?i)^(use|keep|record|run|work|add|write|put|make|prefer|avoid|ensure|follow|name|mark|"
                        r"document|leave|remove|call|check|place|pass|raise|store|stage|merge|rebase|squash|set|"
                        r"treat|wrap|limit|validate|verify|guard|pin|bump|regenerate|update|commit|test|import|"
                        r"read|start|stop|don't|do not|never|always|only)\b")
SECTION_CHARS = 6000   # per rule section (2 Hindsight chunks)
ADR_CHARS = 9000       # per ADR: decision subtree + rejected alternatives + consequences (3 chunks)
# what was chosen, what was ruled out, what follows. Covers MADR and han's ADR template ("Considered Options";
# its "Decision Drivers" is context, left out to keep the cap for the decision itself)
ADR_SECTIONS = re.compile(r"(?i)^(decisions?(?! drivers)|the decision|outcome|not chosen|alternatives?( considered)?|"
                          r"rejected( alternatives| options)?|options( considered)?|considered options|pros and cons|consequences)\b")
DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


def git_root(path: Path) -> Path | None:
    """The git toplevel containing `path`, unless `path` is a directory that the enclosing repo ignores
    (e.g. a data snapshot under ~/brain/eval/data/raw): then it is its own root (returns None)."""
    path = path.resolve()
    out = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    top = Path(out)
    if top != path:
        ignored = subprocess.run(["git", "-C", str(top), "check-ignore", "-q", str(path)], capture_output=True).returncode == 0
        if ignored:
            return None
    return top


# --------------------------------------------------------------------------- profile
def _read(p: Path, limit: int = 200_000) -> str:
    try:
        return p.read_text(errors="replace")[:limit]
    except OSError:
        return ""


SUBPROJECT_SKIP = {"vendor", "third_party", "external", "node_modules", "build", "dist", "examples", "docs"}


def _python_profile(root: Path, d: Path, prof: dict, suffix: str = "") -> None:
    """Commands/tooling from one pyproject.toml at `d` (the repo root or a sub-project)."""
    cmds = prof["commands"]
    try:
        data = tomllib.loads(_read(d / "pyproject.toml"))
    except tomllib.TOMLDecodeError:
        data = {}
    proj = data.get("project", {})
    if proj.get("requires-python"):
        prof["tooling"].append(f"python {proj['requires-python']}{suffix}")
    bs = data.get("build-system", {}).get("build-backend")
    if bs:
        prof["tooling"].append(f"build backend {bs}{suffix}")
    tool = data.get("tool", {})
    venvs = [d / ".venv", root / ".venv", root / ".venvs" / d.name, root / ".venvs" / root.name]
    venv = next((v for v in venvs if (v / "bin/python").exists()), None)
    py = os.path.relpath(venv / "bin/python", d) if venv else "python"
    cd = "" if d == root else f"cd {d.relative_to(root)} && "
    if "pytest" in tool or (d / "tests").is_dir() or (d / "pytest.ini").exists():
        cmds.setdefault("test" + suffix, f"{cd}{py} -m pytest -q")
    if "ruff" in tool:
        cmds.setdefault("lint" + suffix, f"{cd}{py} -m ruff check . && {py} -m ruff format --check .")
    if "mypy" in tool:
        cmds.setdefault("typecheck" + suffix, f"{cd}{py} -m mypy .")
    for name in (proj.get("scripts") or {}):
        prof["notes"].append(f"console script `{name}`")


def repo_profile(root: Path, files: list[str] | None = None) -> dict:
    """Deterministic facts about how to work in this repo, from its own files."""
    from .code.indexer import CODE_EXT, discover_files, DEFAULT_EXCLUDE
    files = files if files is not None else discover_files(root, DEFAULT_EXCLUDE)
    langs = Counter(CODE_EXT.get(Path(f).suffix.lower()) for f in files if CODE_EXT.get(Path(f).suffix.lower()))
    prof: dict = {"languages": dict(langs.most_common(6)), "commands": {}, "tooling": [], "ci": [], "notes": []}
    cmds = prof["commands"]
    # Python: the root project, else up to 3 sub-projects one level down (e.g. brain's gateway/), each with
    # its commands run from the repo root (`cd sub && …`) and its own venv when one can be found
    py_dirs = [root] if (root / "pyproject.toml").exists() else [
        p.parent for p in sorted(root.glob("*/pyproject.toml")) if p.parent.name not in SUBPROJECT_SKIP][:3]
    for i, d in enumerate(py_dirs):
        _python_profile(root, d, prof, suffix="" if i == 0 else f" ({d.name})")
    pkg = root / "package.json"
    if pkg.exists():
        try:
            scripts = json.loads(_read(pkg)).get("scripts", {})
        except json.JSONDecodeError:
            scripts = {}
        mgr = "pnpm" if (root / "pnpm-lock.yaml").exists() else "yarn" if (root / "yarn.lock").exists() else "npm"
        for k in ("test", "lint", "build", "dev", "typecheck", "start"):
            if k in scripts:
                cmds.setdefault(k, f"{mgr} run {k}")
    mk = root / "Makefile"
    if mk.exists():
        targets = re.findall(r"^([A-Za-z0-9_.-]+):(?!=)", _read(mk), re.M)
        for k in ("test", "lint", "build", "check", "release", "deploy", "install"):
            if k in targets:
                cmds.setdefault(k, f"make {k}")
    if (root / "Cargo.toml").exists():
        cmds.setdefault("test", "cargo test"); cmds.setdefault("build", "cargo build")
    if (root / "go.mod").exists():
        cmds.setdefault("test", "go test ./..."); cmds.setdefault("build", "go build ./...")
    if (root / "CMakeLists.txt").exists():
        prof["tooling"].append("CMake")
    for s in sorted((root / "scripts").glob("*.sh"))[:12] if (root / "scripts").is_dir() else []:
        prof["notes"].append(f"script scripts/{s.name}")
    for wf in sorted((root / ".github/workflows").glob("*.y*ml"))[:6] if (root / ".github/workflows").is_dir() else []:
        runs = [r.strip() for r in re.findall(r"^\s*run:\s*(.+)$", _read(wf), re.M)][:6]
        prof["ci"].append({"workflow": wf.name, "runs": runs})
    if (root / ".pre-commit-config.yaml").exists():
        prof["tooling"].append("pre-commit hooks")
    return prof


def render_profile(slug: str, prof: dict) -> str:
    lines = [f"Repo profile for `{slug}` (derived from its own files):"]
    if prof["languages"]:
        lines.append("languages: " + ", ".join(f"{k} ({v} files)" for k, v in prof["languages"].items()))
    for k, v in prof["commands"].items():
        lines.append(f"{k}: `{v}`")
    if prof["tooling"]:
        lines.append("tooling: " + "; ".join(prof["tooling"]))
    for ci in prof["ci"]:
        lines.append(f"CI {ci['workflow']}: " + " | ".join(ci["runs"]))
    if prof["notes"]:
        lines.append("notes: " + "; ".join(prof["notes"][:12]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- backfill sources
def adr_decisions(slug: str, root: Path | None = None) -> list[dict]:
    """ADR-like docs already in the docs layer -> one `decision` memory each, dated from the ADR.

    Body = the Decision section WITH its subtree (ADRs often put the substance in `### D1…Dn` children,
    which the docs layer stores as separate nodes), then rejected alternatives and consequences, so a
    future session knows both what was chosen and what was ruled out. Falls back to the ADR head."""
    out = []
    with connect() as conn:
        docs = conn.execute(
            "SELECT id, rel_path, title, sha256 FROM docs.documents WHERE repo=%s AND valid_to IS NULL AND "
            "(rel_path ~* '(^|/)(adr|adrs|decisions?)/' OR title ~* '^ADR[ -]?[0-9]')", (slug,)).fetchall()
        for doc_id, rel, title, sha in docs:
            nodes = conn.execute("SELECT level, title, text, start_line, COALESCE(subtree_end, end_line) "
                                 "FROM docs.nodes WHERE doc_id=%s ORDER BY start_line", (doc_id,)).fetchall()
            head = nodes[0][2] if nodes else ""
            status = re.search(r"\*\*Status:?\*\*:?\s*(.+)", head) or re.search(r"(?im)^status:?\s*(.+)$", head)
            # the status line's date, else any date in the head (`**Date:** …`), else the file's first commit
            date = (status and DATE.search(status.group(1))) or DATE.search(head) or (root and _first_commit_date(root, rel))
            taken: set[int] = set()
            parts: list[str] = []
            for lvl, nt, _text, start, sub_end in nodes:
                if lvl > 1 and ADR_SECTIONS.match(nt or "") and start not in taken:
                    for _l2, _t2, x2, s2, _e2 in nodes:
                        if start <= s2 <= sub_end and s2 not in taken:
                            taken.add(s2)
                            parts.append(x2.strip())
            body = _cap("\n\n".join(p for p in parts if p) or head, ADR_CHARS)
            superseded = bool(status and re.search(r"(?i)supersed|deprecat|rejected", status.group(1)))
            out.append({"source": f"backfill:adr:{rel}", "kind": "decision",
                        "content": f"{title} ({rel}){' [STATUS: ' + status.group(1).strip()[:120] + ']' if status else ''}\n{body}",
                        "timestamp": date.group(1) + "T12:00:00Z" if date else None, "superseded": superseded, "sha": sha})
    return out


def sync_adr_decisions(slug: str, root: Path | None = None, dry_run: bool = False) -> dict:
    """Queue ADRs written or edited since brain last saw them (the nightly job runs this after reindexing docs):
    a new ADR, say from han's architectural-decision-record skill, becomes a decision memory without a
    re-bootstrap; an ADR whose FILE changed is re-retained and the worker supersedes its old copy. The trigger is
    the file's hash (kv `adr.<slug>`), not the extracted text, so a change in extraction rules or a docs rebuild
    causes no churn. ADRs whose memory the user rejected are left alone."""
    items = adr_decisions(slug, root)
    out = {"new": [], "changed": []}
    with connect() as conn:
        row = conn.execute("SELECT v FROM brain.kv WHERE k=%s", (f"adr.{slug}",)).fetchone()
        seen: dict = dict(row[0]) if row else {}
        stored: dict[str, set] = {}
        for src, st in conn.execute("SELECT source, status FROM brain.memory_docs WHERE repo=%s AND source LIKE 'backfill:adr:%%'",
                                    (slug,)).fetchall():
            stored.setdefault(src, set()).add(st)
        pending = {r[0] for r in conn.execute("SELECT payload->>'source' FROM brain.events WHERE kind='backfill.retain' "
                                              "AND status='pending' AND scope=%s", (slug,)).fetchall()}
        for it in items:
            src, sha = it["source"], it.get("sha")
            have = stored.get(src[:120], set())
            if src in pending or "rejected" in have or (have and src not in seen):
                seen[src] = sha     # queued already / the user's call / retained before hashes were kept: baseline
                continue
            if have and seen[src] == sha:
                continue
            out["changed" if have else "new"].append(it["source"].split(":", 2)[2])
            seen[src] = sha
            if not dry_run:
                conn.execute("INSERT INTO brain.events (kind, scope, payload) VALUES ('backfill.retain', %s, %s::jsonb)",
                             (slug, json.dumps(it)))
        if not dry_run:
            conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, %s::jsonb) ON CONFLICT (k) DO UPDATE SET v=EXCLUDED.v, "
                         "updated_at=now()", (f"adr.{slug}", json.dumps(seen)))
            if out["new"] or out["changed"]:
                conn.execute("NOTIFY brain_events")
    return out


def _first_commit_date(root: Path, rel: str):
    """Date the file was added to git (an ADR's acceptance proxy when the ADR states none) as a DATE match."""
    try:
        out = subprocess.run(["git", "-C", str(root), "log", "--diff-filter=A", "--follow", "--format=%aI", "--", rel],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    return DATE.search(out[-1]) if out else None


def _cap(text: str, limit: int) -> str:
    """Cut at the last paragraph/line boundary before `limit` (never mid-sentence when avoidable)."""
    if len(text) <= limit:
        return text
    cut = max(text.rfind("\n\n", 0, limit), text.rfind("\n", 0, limit))
    return text[: cut if cut > limit // 2 else limit].rstrip() + "\n[…]"


_BULLET = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*(\[\"'])")


def _plain(item: str) -> str:
    item = _BULLET.sub("", item.strip())
    return re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), item)


def md_items(body: str) -> list[tuple[str, str]]:
    """Logical items of a markdown section body, as (kind, text): whole bullets with their continuation
    lines ("bullet"), table rows ("row"), fenced code blocks ("code"), and paragraph sentences ("sentence").
    Line-based extraction cut multi-line rules mid-sentence; this keeps each rule whole."""
    items: list[tuple[str, str]] = []
    buf: list[str] = []
    kind: str | None = None
    in_code = False

    def flush() -> None:
        nonlocal buf, kind
        if buf:
            if kind == "code":
                items.append(("code", "\n".join(buf)))
            elif kind == "para":
                text = " ".join(ln.strip() for ln in buf)
                items.extend(("sentence", x) for x in _SENTENCE.split(text) if x.strip())
            else:
                items.append((kind or "para", " ".join(ln.strip() for ln in buf)))
        buf, kind = [], None

    for line in body.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            if in_code:
                buf.append(line)
                in_code = False
                flush()
            else:
                flush()
                in_code, kind, buf = True, "code", [line]
            continue
        if in_code:
            buf.append(line)
        elif not line.strip():
            flush()
        elif _BULLET.match(line):
            flush()
            kind, buf = "bullet", [line]
        elif line.lstrip().startswith("|"):
            flush()
            if not re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", line):   # drop |---|---| separators
                items.append(("row", line.strip()))
        else:
            if kind is None:
                kind = "para"
            buf.append(line)      # paragraph line, or a (lazy) continuation of the current bullet
    flush()
    return items


def _normative(kind: str, text: str) -> bool:
    return bool(RULE_LINE.search(text) or (kind in ("bullet", "sentence") and IMPERATIVE.match(_plain(text))))


def _row_rules(row: str) -> str | None:
    """A descriptive table row (e.g. a Layout table) -> "<first cell>: <its normative sentences>", or None.
    Keeps the invariant hidden in a long description ("`tick(frame)` is the only way to advance") without
    importing the whole description as a rule."""
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    if len(cells) < 2:
        return row if RULE_LINE.search(row) else None
    rest = " ".join(c for c in cells[1:] if c)
    kept = [x for x in _SENTENCE.split(rest) if RULE_LINE.search(x)]
    return f"{cells[0]}: {' '.join(kept)}" if kept else None


def rule_sections(root: Path) -> list[dict]:
    """Normative sections of AGENTS.md / CONTRIBUTING.md / … -> one `constraint` memory per section.

    A section titled like a rule list (Invariants, Conventions, Checks, Commits and branches, …) keeps all
    its items; any other section keeps only its normative items (modal/imperative), and only when it has
    at least two, so descriptive sections (a layout table, an intro) contribute just the rules hidden in them."""
    out = []
    for name in RULE_FILES:
        f = root / name
        if not f.exists():
            continue
        text = _read(f, 60_000)
        for sec in re.split(r"(?m)^(?=#{1,3}\s)", text):
            if not sec.strip():
                continue
            first, _, body = sec.partition("\n")
            title = first.lstrip("# ").strip() if first.startswith("#") else name
            if not first.startswith("#"):
                body = sec
            items = md_items(body)
            if RULE_TITLE.search(title):
                keep = [(k, t) for k, t in items if k != "row" or RULE_LINE.search(t)]
            else:
                keep = []
                for k, t in items:
                    if k == "row":
                        r = _row_rules(t)
                        if r:
                            keep.append(("row", r))
                    elif _normative(k, t):
                        keep.append((k, t))
                if len(keep) < 2:
                    continue
            if not keep:
                continue
            lines = [t if k == "code" else f"- {_plain(t)}" for k, t in keep]
            out.append({"source": f"backfill:rules:{name}#{title[:60]}", "kind": "constraint",
                        "content": _cap(f"Repo rules from {name} › {title}:\n" + "\n".join(lines), SECTION_CHARS)})
    return out


def transcript_dir(root: Path) -> Path:
    return CLAUDE_PROJECTS / re.sub(r"[^A-Za-z0-9]", "-", str(root))


ACTIVE_SECONDS = 15 * 60


def past_sessions(root: Path, max_sessions: int = 20) -> list[dict]:
    """Condensates of this repo's past Claude Code sessions that brain has NOT already captured: sessions
    with a SessionEnd event (or a memory bound to their id) are condensed by the worker, and a transcript
    written to in the last 15 min is a live session whose SessionEnd will capture it whole."""
    from .redact import redact
    from .transcript import condense
    d = transcript_dir(root)
    with connect() as conn:
        captured = {r[0] for r in conn.execute(
            "SELECT session_id FROM brain.events WHERE kind='session.ended' AND session_id IS NOT NULL "
            "UNION SELECT session_id FROM brain.memory_docs WHERE session_id IS NOT NULL").fetchall()}
    now = time.time()
    files = [f for f in (d.glob("*.jsonl") if d.is_dir() else [])
             if f.stem not in captured and now - f.stat().st_mtime > ACTIVE_SECONDS]
    out = []
    for f in sorted(files, key=lambda p: p.stat().st_mtime)[-max_sessions:]:
        text, _ = redact(condense(str(f), 6000))
        if len(text) >= 400:
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(f.stat().st_mtime))
            out.append({"source": f"backfill:session:{f.stem[:12]}", "kind": "observation",
                        "content": "Past Claude Code session summary (conversation only):\n" + text, "timestamp": ts,
                        "taint": transcript_taint(f)})
    return out


def retaint(dry_run: bool = False, tighten_only: bool = False, doc_ids: list[str] | None = None) -> list[dict]:
    """Re-check session-derived memories (retains bound to a session, end-of-session captures, backfilled past
    sessions) against the CURRENT taint rules, their transcripts and the live taint rows. Run it after a rule fix;
    the nightly job runs it tighten-only before auto-promotion.
      provisional, untrusted reads found  -> quarantined (taint recorded)
      quarantined, still tainted          -> the taint list is refreshed
      quarantined, now clean              -> provisional (never 'approved': approval stays the user's call);
                                             left alone when tighten_only
    A retain is judged on what its session had read when it was made (transcript up to created_at); a capture or
    backfill summarises the whole conversation. Approved memories are never touched, nor are memories whose
    transcript is gone and that have no live taint rows."""
    out = []
    with connect() as conn:
        rows = conn.execute(
            "SELECT m.document_id, m.status, m.source, m.session_id, m.taint, m.created_at, r.root FROM brain.memory_docs m "
            "LEFT JOIN code.repos r ON r.slug = m.repo WHERE m.status IN ('provisional','quarantined') "
            "AND (m.source LIKE 'backfill:session:%%' OR m.session_id IS NOT NULL) "
            "AND (%s::text[] IS NULL OR m.document_id = ANY(%s::text[])) ORDER BY m.created_at",
            (doc_ids, doc_ids)).fetchall()
        for doc_id, status, source, session_id, old, created, root in rows:
            whole = source.startswith(("backfill:session:", "hook:session-end"))
            if session_id:
                f = transcript_for(session_id)
            else:
                prefix = source.split(":", 2)[2]
                files = list(transcript_dir(Path(root)).glob(f"{prefix}*.jsonl")) if root else []
                f = files[0] if len(files) == 1 else None
            live = [r[0] for r in conn.execute(
                "SELECT DISTINCT source FROM brain.session_taint WHERE session_id=%s AND (%s OR ts <= %s)",
                (session_id, whole, created)).fetchall()] if session_id else []
            if f is None and not live:
                out.append({"document_id": doc_id, "source": source, "result": f"transcript not found: left {status}"})
                continue
            new = sorted(set(live) | set(transcript_taint(f, None if whole else created) if f else []))
            old = sorted(old or [])
            if status == "provisional":
                if not new:
                    result = "clean"
                else:
                    result = f"quarantined: {', '.join(new)}"
                    if not dry_run:
                        conn.execute("UPDATE brain.memory_docs SET status='quarantined', taint=%s, decided_at=now(), "
                                     "decided_by='retaint' WHERE document_id=%s AND status='provisional'", (new, doc_id))
            elif new == old:
                result = "unchanged"
            elif new:
                result = f"still tainted: {', '.join(new)}"
                if not dry_run:
                    conn.execute("UPDATE brain.memory_docs SET taint=%s WHERE document_id=%s", (new, doc_id))
            elif tighten_only:
                result = "clean under current rules: left quarantined (tighten-only)"
            else:
                result = "clean under current rules -> provisional"
                if not dry_run:
                    conn.execute("UPDATE brain.memory_docs SET status='provisional', taint='{}', decided_at=now(), "
                                 "decided_by='retaint' WHERE document_id=%s AND status='quarantined'", (doc_id,))
            out.append({"document_id": doc_id, "source": source, "was": old, "now": new, "result": result})
        # retains no PreToolUse hook tied to a session (a script calling the tool, or the hook failed): provenance
        # unknown, quarantined like new ones (server.retain)
        for doc_id, source in conn.execute(
                "SELECT document_id, source FROM brain.memory_docs WHERE status='provisional' AND session_id IS NULL "
                "AND source IN ('claude-code','user') AND (%s::text[] IS NULL OR document_id = ANY(%s::text[])) ORDER BY created_at",
                (doc_ids, doc_ids)).fetchall():
            if not dry_run:
                conn.execute("UPDATE brain.memory_docs SET status='quarantined', taint=%s, decided_at=now(), decided_by='retaint' "
                             "WHERE document_id=%s AND status='provisional'", ([UNBOUND], doc_id))
            out.append({"document_id": doc_id, "source": source, "was": [], "now": [UNBOUND], "result": f"quarantined: {UNBOUND}"})
    return out


# --------------------------------------------------------------------------- orchestration
def bootstrap(path: Path, slug: str | None = None, backfill: bool = True, verbose: bool = True, dry_run: bool = False) -> dict:
    from .code.indexer import discover_files, DEFAULT_EXCLUDE, index_repo, repo_slug
    from .docs.store import index_repo_docs
    from .models import cfg
    root = git_root(path) or path.resolve()
    slug = slug or repo_slug(root)
    from .jobs import lease
    t0 = time.perf_counter()
    with lease(f"bootstrap:{slug}", wait_s=900, who="cli" if verbose else "gateway"):
        rep = index_repo(root, slug=slug, verbose=False)
        docs = index_repo_docs(root, slug)
        if cfg().get("locked"):
            from .code.embed import embed_repo
            embed_repo(slug, verbose=False)
    prof = repo_profile(root, discover_files(root, DEFAULT_EXCLUDE))
    plan: list[dict] = [{"source": "backfill:profile", "kind": "fact", "content": render_profile(slug, prof)}]
    if backfill:
        plan += adr_decisions(slug, root) + rule_sections(root) + past_sessions(root)
    if dry_run:
        out = {"repo": slug, "profile": render_profile(slug, prof),
               "plan": [{"kind": i["kind"], "source": i["source"], "timestamp": i.get("timestamp"),
                         "superseded": i.get("superseded", False), "chars": len(i["content"]),
                         "preview": i["content"][:160].replace("\n", " | ")} for i in plan]}
        if verbose:
            print(json.dumps(out, indent=1))
        return out
    with connect() as conn:
        conn.execute("UPDATE code.repos SET settings = settings || %s::jsonb WHERE slug=%s",
                     (json.dumps({"profile": prof, "bootstrapped_at": time.strftime("%Y-%m-%dT%H:%M:%S")}), slug))
        row = conn.execute("SELECT v FROM brain.kv WHERE k=%s", (f"backfill.{slug}",)).fetchone()
        done = set(row[0]) if row else set()
        queued = 0
        for item in plan:
            if item["source"] in done and item["source"] != "backfill:profile":
                continue
            conn.execute("INSERT INTO brain.events (kind, scope, payload) VALUES ('backfill.retain', %s, %s::jsonb)",
                         (slug, json.dumps(item)))
            done.add(item["source"])
            queued += 1
        conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, %s::jsonb) ON CONFLICT (k) DO UPDATE SET v=EXCLUDED.v, updated_at=now()",
                     (f"backfill.{slug}", json.dumps(sorted(done))))
        conn.execute("NOTIFY brain_events")
    out = {"repo": slug, "root": str(root), "files": rep.files, "symbols": rep.symbols, "docs": docs["docs"],
           "profile_commands": prof["commands"], "backfill_queued": queued,
           "backfill_by_kind": dict(Counter(i["kind"] for i in plan)), "seconds": round(time.perf_counter() - t0, 1)}
    if verbose:
        print(json.dumps(out, indent=1))
    return out
