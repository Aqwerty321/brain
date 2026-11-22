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
import re
import subprocess
import time
import tomllib
from collections import Counter
from pathlib import Path

from .db import connect

CLAUDE_PROJECTS = Path.home() / ".claude/projects"
# CLAUDE.md is deliberately excluded: Claude Code already loads it into every session (duplicating it as
# memory adds tokens, not knowledge, and project CLAUDE.md files often hold generic agent prompts rather
# than repo invariants). These files are NOT auto-loaded by Claude Code, so their rules are worth surfacing.
RULE_FILES = ("AGENTS.md", "CONTRIBUTING.md", ".github/copilot-instructions.md", ".cursorrules", "docs/CONVENTIONS.md")
RULE_LINE = re.compile(r"\b(must|never|always|do not|don't|avoid|required|forbidden|prefer|only)\b", re.I)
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


def repo_profile(root: Path, files: list[str] | None = None) -> dict:
    """Deterministic facts about how to work in this repo, from its own files."""
    from .code.indexer import CODE_EXT, discover_files, DEFAULT_EXCLUDE
    files = files if files is not None else discover_files(root, DEFAULT_EXCLUDE)
    langs = Counter(CODE_EXT.get(Path(f).suffix.lower()) for f in files if CODE_EXT.get(Path(f).suffix.lower()))
    prof: dict = {"languages": dict(langs.most_common(6)), "commands": {}, "tooling": [], "ci": [], "notes": []}
    cmds = prof["commands"]
    py = root / "pyproject.toml"
    if py.exists():
        try:
            data = tomllib.loads(_read(py))
        except tomllib.TOMLDecodeError:
            data = {}
        proj = data.get("project", {})
        if proj.get("requires-python"):
            prof["tooling"].append(f"python {proj['requires-python']}")
        bs = data.get("build-system", {}).get("build-backend")
        if bs:
            prof["tooling"].append(f"build backend {bs}")
        tool = data.get("tool", {})
        venv = ".venv/bin/python" if (root / ".venv/bin/python").exists() else "python"
        if "pytest" in tool or (root / "tests").is_dir() or (root / "pytest.ini").exists():
            cmds.setdefault("test", f"{venv} -m pytest -q")
        if "ruff" in tool:
            cmds.setdefault("lint", f"{venv} -m ruff check . && {venv} -m ruff format --check .")
        if "mypy" in tool:
            cmds.setdefault("typecheck", f"{venv} -m mypy .")
        for name in (proj.get("scripts") or {}):
            prof["notes"].append(f"console script `{name}`")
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
def adr_decisions(slug: str) -> list[dict]:
    """Decision (+ status) sections of ADR-like docs already in the docs layer, dated from the ADR."""
    out = []
    with connect() as conn:
        docs = conn.execute(
            "SELECT id, rel_path, title FROM docs.documents WHERE repo=%s AND valid_to IS NULL AND "
            "(rel_path ~* '(^|/)(adr|adrs|decisions?)/' OR title ~* '^ADR[ -]?[0-9]')", (slug,)).fetchall()
        for doc_id, rel, title in docs:
            nodes = conn.execute("SELECT title, text FROM docs.nodes WHERE doc_id=%s ORDER BY start_line", (doc_id,)).fetchall()
            head = nodes[0][1] if nodes else ""
            status = re.search(r"\*\*Status:?\*\*:?\s*(.+)", head) or re.search(r"(?im)^status:?\s*(.+)$", head)
            date = DATE.search(status.group(1)) if status else DATE.search(head)
            dec = [t for nt, t in nodes if re.match(r"(?i)^(decision|decisions|the decision|outcome)\b", nt)]
            body = (dec[0] if dec else head)[:3000]
            superseded = bool(status and re.search(r"(?i)supersed|deprecat|rejected", status.group(1)))
            out.append({"source": f"backfill:adr:{rel}", "kind": "decision",
                        "content": f"{title} ({rel}){' [STATUS: ' + status.group(1).strip()[:120] + ']' if status else ''}\n{body}",
                        "timestamp": date.group(1) + "T12:00:00Z" if date else None, "superseded": superseded})
    return out


def rule_sections(root: Path) -> list[dict]:
    out = []
    for name in RULE_FILES:
        f = root / name
        if not f.exists():
            continue
        text = _read(f, 60_000)
        for sec in re.split(r"(?m)^(?=#{1,3}\s)", text):
            rules = [l.strip() for l in sec.splitlines() if RULE_LINE.search(l) and len(l.strip()) > 20]
            if len(rules) >= 2:
                title = sec.splitlines()[0].lstrip("# ").strip() if sec.strip() else name
                out.append({"source": f"backfill:rules:{name}#{title[:60]}", "kind": "constraint",
                            "content": f"Repo rules from {name} › {title}:\n" + "\n".join(f"- {r.lstrip('-* ')}" for r in rules[:25])})
    return out


def transcript_dir(root: Path) -> Path:
    return CLAUDE_PROJECTS / re.sub(r"[^A-Za-z0-9]", "-", str(root))


def transcript_taint(path: Path) -> list[str]:
    """Untrusted sources a past session read (same rules as the live hooks)."""
    from .taint import taint_source
    found: set[str] = set()
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for b in (e.get("message") or {}).get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        src = taint_source(b.get("name", ""), b.get("input") or {})
                        if src:
                            found.add(src)
    except OSError:
        pass
    return sorted(found)


def past_sessions(root: Path, max_sessions: int = 20) -> list[dict]:
    from .redact import redact
    from .transcript import condense
    d = transcript_dir(root)
    out = []
    for f in sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)[-max_sessions:] if d.is_dir() else []:
        text, _ = redact(condense(str(f), 6000))
        if len(text) >= 400:
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(f.stat().st_mtime))
            out.append({"source": f"backfill:session:{f.stem[:12]}", "kind": "observation",
                        "content": "Past Claude Code session summary (conversation only):\n" + text, "timestamp": ts,
                        "taint": transcript_taint(f)})
    return out


# --------------------------------------------------------------------------- orchestration
def bootstrap(path: Path, slug: str | None = None, backfill: bool = True, verbose: bool = True, dry_run: bool = False) -> dict:
    from .code.indexer import discover_files, DEFAULT_EXCLUDE, index_repo, repo_slug
    from .docs.store import index_repo_docs
    from .models import cfg
    root = git_root(path) or path.resolve()
    slug = slug or repo_slug(root)
    t0 = time.perf_counter()
    rep = index_repo(root, slug=slug, verbose=False)
    docs = index_repo_docs(root, slug)
    if cfg().get("locked"):
        from .code.embed import embed_repo
        embed_repo(slug, verbose=False)
    prof = repo_profile(root, discover_files(root, DEFAULT_EXCLUDE))
    plan: list[dict] = [{"source": "backfill:profile", "kind": "fact", "content": render_profile(slug, prof)}]
    if backfill:
        plan += adr_decisions(slug) + rule_sections(root) + past_sessions(root)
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
