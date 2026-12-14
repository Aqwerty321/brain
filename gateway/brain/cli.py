"""brain CLI.

  brain doctor | status
  brain add-repo <path> [--slug S] [--no-mcp]     index code (+ vectors if models locked), create the
                                                  repo memory bank, register a LOCAL-scope MCP entry
  brain remove-repo <slug>                         unregister + mark repo rows invalid (no data deleted)
  brain reindex <slug>                             incremental reindex (+ vectors)
  brain review [--approve ID ...] [--reject ID ...] [--approve-all-older-than DAYS]
  brain mcp-install                                user-scope `brain` MCP entry (global bank)
  brain hooks-install [--dry-run]                  merge brain hooks into ~/.claude/settings.json (backup first)
  brain eval | backup | rebuild | index-doc        (see README; added as phases land)
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

GATEWAY_URL = "http://127.0.0.1:7777/mcp"
HOOK_URL = "http://127.0.0.1:7777/hooks"
CLAUDE_SETTINGS = Path.home() / ".claude/settings.json"


def _claude(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["claude", *args], cwd=cwd, capture_output=True, text=True, timeout=60)


def _models_locked() -> bool:
    from .models import cfg
    return bool(cfg().get("locked"))


def cmd_add_repo(a) -> int:
    from .code.indexer import index_repo, repo_slug
    root = Path(a.path).expanduser().resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    slug = a.slug or repo_slug(root)
    print(f"indexing {root} as {slug} …")
    index_repo(root, slug=slug)
    from .docs.store import index_repo_docs
    print("docs:", index_repo_docs(root, slug))
    if _models_locked():
        from .code.embed import embed_repo
        embed_repo(slug)
    else:
        print("models not locked yet: skipping vectors (code_context runs lexical + graph + symbol)")
    try:
        from .memory import Memory
        async def mk():
            m = Memory()
            try:
                await m.ensure_bank(f"repo-{slug}")
            finally:
                await m.close()
        asyncio.run(mk())
        print(f"memory bank repo-{slug} ready")
    except Exception as e:
        print(f"memory bank not created (Hindsight down?): {e}")
    if not a.no_mcp:
        _claude("mcp", "remove", "-s", "local", "brain", cwd=root)
        r = _claude("mcp", "add", "-s", "local", "-t", "http", "brain", GATEWAY_URL, "-H", f"X-Brain-Repo: {slug}",
                    "-H", f"Authorization: Bearer {_token()}", cwd=root)
        print(("registered local-scope MCP 'brain' for " + str(root)) if r.returncode == 0 else f"mcp add failed: {r.stderr.strip()}")
    return 0


def cmd_remove_repo(a) -> int:
    from .db import connect
    with connect() as conn:
        row = conn.execute("SELECT root FROM code.repos WHERE slug=%s", (a.slug,)).fetchone()
        if not row:
            print(f"unknown repo {a.slug}")
            return 2
        conn.execute("UPDATE code.files SET valid_to=now() WHERE repo=%s AND valid_to IS NULL", (a.slug,))
        conn.execute("UPDATE code.symbols SET valid_to=now() WHERE repo=%s AND valid_to IS NULL", (a.slug,))
        conn.execute("UPDATE code.chunks SET valid_to=now() WHERE repo=%s AND valid_to IS NULL", (a.slug,))
    _claude("mcp", "remove", "-s", "local", "brain", cwd=Path(row[0]))
    print(f"unregistered {a.slug}; its rows are marked invalid (history and memory bank kept)")
    return 0


def cmd_reindex(a) -> int:
    from .code.sync import synchronize
    from .db import connect
    with connect() as conn:
        row = conn.execute("SELECT root FROM code.repos WHERE slug=%s", (a.slug,)).fetchone()
    if not row:
        print(f"unknown repo {a.slug}")
        return 2
    res = synchronize(a.slug, Path(row[0]), force=getattr(a, "force", False), include_embeddings=_models_locked())
    print(f"sync: gen={res.generation} mode={res.sync_mode} rebuilt={res.rebuilt} ({res.latency_ms:.0f} ms)")
    from .docs.store import index_repo_docs
    print("docs:", index_repo_docs(Path(row[0]), a.slug))
    return 0


def cmd_status(_a) -> int:
    from .db import connect
    from . import doctor
    rc = doctor.run(verbose=False)
    with connect() as conn:
        print("\nrepos:")
        for slug, root, at, head in conn.execute("SELECT slug, root, indexed_at, head_commit FROM code.repos ORDER BY slug"):
            n = conn.execute("SELECT count(*), count(emb) FROM code.chunks WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchone() \
                if _has_emb(conn) else conn.execute("SELECT count(*), 0 FROM code.chunks WHERE repo=%s AND valid_to IS NULL", (slug,)).fetchone()
            print(f"  {slug:24s} {str(at)[:16]} @{(head or '')[:8]}  chunks {n[0]} (vectors {n[1]})  {root}")
        m = conn.execute("SELECT status, count(*) FROM brain.memory_docs GROUP BY status").fetchall()
        print("memories:", ", ".join(f"{s} {c}" for s, c in m) or "none yet")
        p = conn.execute("SELECT count(*) FROM brain.proposals WHERE status='open'").fetchone()[0]
        print(f"open proposals: {p}")
    return rc


def _has_emb(conn) -> bool:
    return conn.execute("SELECT 1 FROM pg_attribute WHERE attrelid='code.chunks'::regclass AND attname='emb' AND NOT attisdropped").fetchone() is not None


def cmd_review(a) -> int:
    from .memory import Memory

    if getattr(a, "retaint", False):
        from .bootstrap import retaint
        for r in retaint(dry_run=a.dry_run):
            print(f"{r['document_id']}  {r.get('source') or ''}  {r['result']}")
        if a.dry_run:
            print("(dry run: nothing changed)")
        return 0

    if a.accept_proposal or a.dismiss_proposal:
        from .supersede import resolve
        for pid in a.accept_proposal or []:
            print(resolve(pid, True))
        for pid in a.dismiss_proposal or []:
            print(resolve(pid, False))
        return 0

    async def run():
        m = Memory()
        try:
            for d in a.approve or []:
                print(await m.decide(d, True))
            for d in a.reject or []:
                print(await m.decide(d, False))
            if a.approve_all_older_than is not None:
                from .db import aconnect
                async with await aconnect() as conn:
                    cur = await conn.execute(
                        "UPDATE brain.memory_docs SET status='approved', decided_at=now(), decided_by='auto-promote' "
                        "WHERE status='provisional' AND created_at < now() - make_interval(days => %s) RETURNING document_id",
                        (a.approve_all_older_than,))
                    print(f"auto-promoted {len(await cur.fetchall())}")
            if not (a.approve or a.reject or a.approve_all_older_than is not None):
                rows = await m.pending(100)
                if not rows:
                    print("nothing pending")
                for doc, bank, kind, source, ts, content, status, taint, flags in rows:
                    tag = status + (f" taint:{','.join(taint)}" if taint else "") + (" FLAGGED" if flags else "")
                    print(f"{doc}  [{tag}] {bank:22s} {kind:11s} {str(ts)[:16]}  {content.replace(chr(10), ' ')[:140]}")
                print("\napprove: brain review --approve <id> ... | reject (deletes): brain review --reject <id> ...")
                from .db import aconnect as _ac
                async with await _ac() as conn:
                    cur = await conn.execute("SELECT id, summary FROM brain.proposals WHERE status='open' AND kind='supersede' ORDER BY id")
                    props = await cur.fetchall()
                if props:
                    print("\nopen supersede proposals (the new memory replaces the old one):")
                    for pid, summary in props:
                        print(f"  #{pid}  {summary}")
                    print("  apply: brain review --accept-proposal N ... | close: brain review --dismiss-proposal N ...")
                from .db import aconnect
                async with await aconnect() as conn:
                    cur = await conn.execute(
                        "SELECT g.document_id, g.quiet_sessions, g.shown, left(m.content, 110) FROM brain.guardrail_stats g "
                        "JOIN brain.memory_docs m USING (document_id) WHERE g.quiet_sessions >= 2 "
                        "AND m.status IN ('approved','provisional') ORDER BY g.quiet_sessions DESC LIMIT 10")
                    noisy = await cur.fetchall()
                if noisy:
                    print("\nnoisy guardrails (matched edit after edit by file name; went quiet in several sessions):")
                    for doc, q, n, content in noisy:
                        print(f"  {doc}  quiet in {q} sessions, shown {n}x: {content.replace(chr(10), ' ')}")
                    print("  narrow the wording to the files it governs, or reject it")
        finally:
            await m.close()
    asyncio.run(run())
    return 0


def _token() -> str:
    from .db import secrets
    return secrets()["BRAIN_TOKEN"]


CODEX_CONFIG = Path.home() / ".codex/config.toml"
CODEX_HOOKS = Path.home() / ".codex/hooks.json"
CODEX_AGENTS = Path.home() / ".codex/AGENTS.md"
CODEX_SKILLS = Path.home() / ".codex/skills"
AGY_CONFIG_DIR = Path.home() / ".gemini/config"
AGY_PLUGIN_DIR = AGY_CONFIG_DIR / "plugins/brain"
COPILOT_MCP = Path.home() / ".copilot/mcp-config.json"


def _codex_install_mcp() -> bool:
    """Update [mcp_servers.brain] in ~/.codex/config.toml when ~/.codex exists."""
    if not CODEX_CONFIG.parent.exists():
        return True
    block = (
        f"[mcp_servers.brain]\n"
        f'url = "{GATEWAY_URL}"\n\n'
        f"[mcp_servers.brain.http_headers]\n"
        f'Authorization = "Bearer {_token()}"\n'
    )
    raw = CODEX_CONFIG.read_text() if CODEX_CONFIG.exists() else ""
    if "[mcp_servers.brain]" in raw:
        # Remove existing [mcp_servers.brain] and [mcp_servers.brain.http_headers] sections up to next [section]
        raw = re.sub(
            r"(?ms)^\[mcp_servers\.brain(?:\.http_headers)?\]\n.*?(?=^\[|\Z)",
            "",
            raw,
        ).rstrip()
    updated = (raw + "\n\n" + block) if raw.strip() else block
    CODEX_CONFIG.write_text(updated.rstrip() + "\n")
    print(f"registered Codex MCP 'brain' in {CODEX_CONFIG}")
    return True


def _codex_install_hooks(dry_run: bool = False) -> None:
    if not CODEX_HOOKS.parent.exists():
        return
    raw = CODEX_HOOKS.read_text() if CODEX_HOOKS.exists() else ""
    st = json.loads(raw) if raw else {}
    hooks = st.setdefault("hooks", {})
    for event, entries in brain_hooks().items():
        if event == "PostToolUseFailure":
            continue  # Codex hooks schema may not include PostToolUseFailure; keep compatible events
        lst = hooks.setdefault(event, [])
        lst[:] = [e for e in lst if not any(HOOK_URL in (x.get("command", "")) for x in e.get("hooks", []))]
        lst.extend(entries)
    if dry_run:
        return
    if CODEX_HOOKS.exists():
        _backup(CODEX_HOOKS)
    CODEX_HOOKS.write_text(json.dumps(st, indent=2) + "\n")
    print(f"installed Codex brain hooks in {CODEX_HOOKS}")


def _agy_hooks_spec() -> dict:
    tok = _token()

    def cmd(event: str, timeout: int, fallback: str = "{}") -> dict:
        c = f"curl -s -m {max(1, timeout - 1)} -H 'X-Brain-Token: {tok}' --data-binary @- {HOOK_URL}/agy/{event} || echo '{fallback}'"
        return {"type": "command", "command": c, "timeout": timeout}

    return {
        "brain": {
            "SessionStart": [cmd("session-start", 5)],
            "PreInvocation": [cmd("pre-invocation", 3)],
            "PreToolUse": [{
                "matcher": "run_command|view_file|read_file|replace_file_content|multi_replace_file_content|write_to_file|edit_file|write_file|grep_search|find_by_name|call_mcp_tool|mcp_brain_.*|mcp__brain__.*",
                "hooks": [cmd("pre-tool", 5, '{"decision":"allow"}')],
            }],
            "PostToolUse": [{
                "matcher": "run_command|view_file|read_file|replace_file_content|multi_replace_file_content|write_to_file|edit_file|write_file|search_web|read_url_content|call_mcp_tool|mcp_.*",
                "hooks": [cmd("post-tool", 3)],
            }],
            "Stop": [cmd("stop", 6)],
        }
    }


def _agy_install_plugin(include_hooks: bool = True, include_rules: bool = True) -> None:
    """Install/update native Antigravity plugin under ~/.gemini/config/plugins/brain/."""
    if not AGY_CONFIG_DIR.exists():
        return
    AGY_PLUGIN_DIR.mkdir(parents=True, exist_ok=True)
    plugin_json = {
        "name": "brain",
        "displayName": "Brain",
        "version": "0.1.0",
        "description": "Local GraphKV code graph, long-term memory, doc trees, and WAKE BRAIN protocol.",
        "suggestedPrompts": [
            "Wake Brain and summarize the architecture of this repository",
            "Find callers and blast radius before editing a function",
            "Write back an architectural decision or debugging finding to Brain",
        ],
    }
    (AGY_PLUGIN_DIR / "plugin.json").write_text(json.dumps(plugin_json, indent=2) + "\n")
    mcp_cfg = {
        "mcpServers": {
            "brain": {
                "url": GATEWAY_URL,
                "headers": {"Authorization": f"Bearer {_token()}"},
            }
        }
    }
    (AGY_PLUGIN_DIR / "mcp_config.json").write_text(json.dumps(mcp_cfg, indent=2) + "\n")
    # Ensure no duplicate standalone 'brain' entry in ~/.gemini/config/mcp_config.json
    standalone_mcp = AGY_CONFIG_DIR / "mcp_config.json"
    if standalone_mcp.exists() and standalone_mcp.read_text().strip():
        try:
            sm = json.loads(standalone_mcp.read_text())
            if isinstance(sm, dict) and isinstance(sm.get("mcpServers"), dict) and "brain" in sm["mcpServers"]:
                del sm["mcpServers"]["brain"]
                standalone_mcp.write_text(json.dumps(sm, indent=2) + "\n")
        except json.JSONDecodeError:
            pass
    if include_hooks:
        (AGY_PLUGIN_DIR / "hooks.json").write_text(json.dumps(_agy_hooks_spec(), indent=2) + "\n")
    if include_rules:
        rules_dir = AGY_PLUGIN_DIR / "rules"
        rules_dir.mkdir(exist_ok=True)
        src_rules = Path.home() / "brain/config/AGENTS.global.md"
        if src_rules.exists():
            (rules_dir / "AGENTS.md").write_text(src_rules.read_text())
        skills_dst = AGY_PLUGIN_DIR / "skills"
        skills_dst.mkdir(exist_ok=True)
        for src in sorted(SKILLS_SRC.iterdir()):
            if not src.is_dir():
                continue
            dst = skills_dst / src.name
            if dst.is_symlink() and dst.resolve() == src.resolve():
                continue
            if dst.exists() or dst.is_symlink():
                continue
            dst.symlink_to(src)
    print(f"installed Antigravity plugin 'brain' in {AGY_PLUGIN_DIR}")


def _copilot_install_mcp() -> None:
    """Register Brain HTTP MCP in ~/.copilot/mcp-config.json when ~/.copilot exists."""
    if not COPILOT_MCP.parent.exists():
        return
    raw = COPILOT_MCP.read_text() if COPILOT_MCP.exists() else ""
    cfg = json.loads(raw) if raw.strip() else {}
    servers = cfg.setdefault("mcpServers", {})
    servers["brain"] = {
        "type": "http",
        "url": GATEWAY_URL,
        "headers": {"Authorization": f"Bearer {_token()}"},
    }
    COPILOT_MCP.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"registered Copilot MCP 'brain' in {COPILOT_MCP}")


def cmd_mcp_install(_a) -> int:
    _claude("mcp", "remove", "-s", "user", "brain")
    r = _claude("mcp", "add", "-s", "user", "-t", "http", "brain", GATEWAY_URL, "-H", f"Authorization: Bearer {_token()}")
    print("registered user-scope MCP 'brain' (global bank)" if r.returncode == 0 else f"failed: {r.stderr.strip()}")
    _codex_install_mcp()
    _agy_install_plugin(include_hooks=False, include_rules=False)
    _copilot_install_mcp()
    return r.returncode


def cmd_rotate_token(_a) -> int:
    """Rotate the gateway token everywhere it lives, then prove the old one is dead. Never prints a token
    (fingerprints only). Order: read the local-scope MCP entries to re-register, write secrets.env, re-register
    the user + local-scope MCP entries (keeping each X-Brain-Repo), reinstall hooks, restart the gateway, verify."""
    import hashlib
    import os
    import re as _re
    import secrets as _secrets
    import time
    import types
    import httpx
    from .db import secrets as _sec
    fp = lambda t: hashlib.sha256(t.encode()).hexdigest()[:8]  # noqa: E731
    home = Path.home()
    sec = home / "brain/config/secrets.env"
    old, new = _token(), _secrets.token_hex(24)
    cj = json.loads((home / ".claude.json").read_text())
    local = [(path, ((pr.get("mcpServers") or {}).get("brain") or {}).get("headers", {}).get("X-Brain-Repo"))
             for path, pr in (cj.get("projects") or {}).items() if (pr.get("mcpServers") or {}).get("brain")]
    text = sec.read_text()
    if not _re.search(r"(?m)^BRAIN_TOKEN=", text):
        print("secrets.env has no BRAIN_TOKEN line; nothing rotated")
        return 2
    sec.write_text(_re.sub(r"(?m)^BRAIN_TOKEN=.*$", f"BRAIN_TOKEN={new}", text))
    os.chmod(sec, 0o600)
    _sec.cache_clear()
    print(f"secrets.env: token {fp(old)} -> {fp(new)}")
    rc = cmd_mcp_install(None)
    for path, slug in local:
        root = Path(path)
        if not root.is_dir():
            print(f"skipped local-scope entry for missing folder {path}")
            continue
        _claude("mcp", "remove", "-s", "local", "brain", cwd=root)
        hdr = (["-H", f"X-Brain-Repo: {slug}"] if slug else []) + ["-H", f"Authorization: Bearer {_token()}"]
        r = _claude("mcp", "add", "-s", "local", "-t", "http", "brain", GATEWAY_URL, *hdr, cwd=root)
        rc |= r.returncode
        print(f"local-scope MCP 'brain' for {path} (repo={slug}): " + ("re-registered" if r.returncode == 0 else f"FAILED {r.stderr.strip()}"))
    rc |= cmd_hooks_install(types.SimpleNamespace(dry_run=False))
    subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brain.gateway"], capture_output=True)
    for _ in range(60):
        try:
            if httpx.get(f"{GATEWAY_URL.rsplit('/mcp', 1)[0]}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    probe = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
             "capabilities": {}, "clientInfo": {"name": "rotate-token-check", "version": "0"}}}
    hdrs = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    st_old = httpx.post(GATEWAY_URL, json=probe, headers=hdrs | {"Authorization": f"Bearer {old}"}, timeout=10).status_code
    st_new = httpx.post(GATEWAY_URL, json=probe, headers=hdrs | {"Authorization": f"Bearer {new}"}, timeout=10).status_code
    ok = st_old == 403 and st_new == 200
    print(f"gateway restarted: old token -> HTTP {st_old} (want 403), new token -> HTTP {st_new} (want 200): "
          + ("OK" if ok else "CHECK FAILED"))
    live = _running_claude_cwds()
    print("Hooks use the new token at once (Claude Code re-reads them). Sessions that were already running lose brain's "
          "tools until they restart or resume: their MCP connection retries with the old token, then stops. "
          + (f"Running now ({len(live)}): " + ", ".join(live) if live else "None are running now."))
    return 0 if ok and rc == 0 else 1


def _running_claude_cwds() -> list[str]:
    """Working folders of running Claude Code processes (CLI and desktop-app sessions). -a: macOS pgrep otherwise
    skips its own ancestors, i.e. the session that ran `brain rotate-token`, which loses its tools too."""
    pids = subprocess.run(["pgrep", "-a", "-x", "claude"], capture_output=True, text=True).stdout.split()
    cwds: set[str] = set()
    for pid in pids:
        out = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        cwds |= {line[1:] for line in out.splitlines() if line.startswith("n")}
    return sorted(cwds)


def brain_hooks() -> dict:
    """Command hooks (curl -> gateway); always exit 0 (fail open), short timeouts."""
    def h(event: str, timeout: int) -> dict:
        cmd = f"curl -s -m {max(1, timeout - 1)} -H 'X-Brain-Token: {_token()}' --data-binary @- {HOOK_URL}/{event} || true"
        return {"type": "command", "command": cmd, "timeout": timeout}
    return {
        "SessionStart": [{"hooks": [h("session-start", 5)]}],
        "PreCompact": [{"hooks": [h("pre-compact", 8)]}],
        "PreToolUse": [{"matcher": "Edit|Write|MultiEdit|NotebookEdit|Bash|Read|Grep|Glob|Agent|Task|Workflow|mcp__brain__retain|mcp__brain__code_context|mcp__brain__recall|mcp__brain__brain_prepare|mcp__brain__brain_writeback|mcp__brain__brain_graph_query|mcp__brain__brain_decide",
                        "hooks": [h("pre-tool", 5)]}],   # 5 s: the commit gate also runs gitleaks
        "PostToolUse": [{"matcher": "Read|Edit|Write|MultiEdit|NotebookEdit|Bash|Grep|Glob|WebFetch|WebSearch|mcp__.*", "hooks": [h("post-tool", 3)]}],
        # every subagent, workflow agents included, starts with the context-economy brief (economy.py)
        "SubagentStart": [{"hooks": [h("subagent-start", 3)]}],
        # a failed call never reaches PostToolUse: failing test runs (non-zero exit) and output the model still saw
        "PostToolUseFailure": [{"matcher": "Bash|WebFetch|WebSearch|mcp__.*", "hooks": [h("post-tool-failure", 3)]}],
        "Stop": [{"hooks": [h("stop", 6)]}],
        "SessionEnd": [{"hooks": [h("session-end", 3)]}],
    }


def cmd_hooks_install(a) -> int:
    raw = CLAUDE_SETTINGS.read_text() if CLAUDE_SETTINGS.exists() else ""
    settings = json.loads(raw) if raw else {}
    m = re.search(r"\n( +)\"", raw)
    indent = len(m.group(1)) if m else 2   # keep the file's own indentation
    hooks = settings.setdefault("hooks", {})
    changed = []
    for event, entries in brain_hooks().items():
        lst = hooks.setdefault(event, [])
        lst[:] = [e for e in lst if not any(HOOK_URL in (x.get("command", "")) for x in e.get("hooks", []))]
        lst.extend(entries)
        changed.append(event)
    if a.dry_run:
        print(json.dumps({"hooks": {k: hooks[k] for k in changed}}, indent=1))
        return 0
    if CLAUDE_SETTINGS.exists():
        bak = CLAUDE_SETTINGS.with_name(f"settings.json.bak-brain-{dt.datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(CLAUDE_SETTINGS, bak)
        print(f"backup: {bak}")
    CLAUDE_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    CLAUDE_SETTINGS.write_text(json.dumps(settings, indent=indent) + "\n")
    print(f"installed brain hooks for: {', '.join(changed)} (existing non-brain hooks kept)")
    _codex_install_hooks(dry_run=a.dry_run)
    if not a.dry_run:
        _agy_install_plugin(include_hooks=True, include_rules=False)
    return 0


CLAUDE_MD = Path.home() / ".claude/CLAUDE.md"
SKILLS_SRC = Path.home() / "brain/skills"
SKILLS_DST = Path.home() / ".claude/skills"
BEGIN, END = "<!-- brain:begin (managed by `brain install`; edit ~/brain/config/CLAUDE.global.md) -->", "<!-- brain:end -->"
AGENTS = ["com.brain.omlx", "com.brain.hindsight", "com.brain.system1", "com.brain.gateway", "com.brain.nightly"]


def _backup(p: Path) -> None:
    if p.exists():
        bak = p.with_name(f"{p.name}.bak-brain-{dt.datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(p, bak)
        print(f"  backup {bak}")


def cmd_install(a) -> int:
    """Install brain into this Mac's Claude Code: services, MCP, hooks, global CLAUDE.md block, skills."""
    plan = [
        f"LaunchAgents: {', '.join(AGENTS)} (scripts/install-launchd.sh)",
        "user-scope MCP 'brain' -> http://127.0.0.1:7777/mcp (Claude Code, Codex, Antigravity, Copilot)",
        f"hooks in {CLAUDE_SETTINGS}, {CODEX_HOOKS}, and {AGY_PLUGIN_DIR / 'hooks.json'}",
        f"managed instructions in {CLAUDE_MD}, {CODEX_AGENTS}, and {AGY_PLUGIN_DIR / 'rules/AGENTS.md'}",
        f"skills symlinked into {SKILLS_DST}, {CODEX_SKILLS}, and {AGY_PLUGIN_DIR / 'skills'}",
    ]
    print("brain install plan:\n  - " + "\n  - ".join(plan))
    if a.dry_run:
        return 0
    subprocess.run([str(Path.home() / "brain/scripts/install-launchd.sh"), *AGENTS], check=False)
    cmd_mcp_install(a)
    cmd_hooks_install(argparse.Namespace(dry_run=False))
    block = f"{BEGIN}\n{(Path.home() / 'brain/config/CLAUDE.global.md').read_text().strip()}\n{END}\n"
    text = CLAUDE_MD.read_text() if CLAUDE_MD.exists() else ""
    _backup(CLAUDE_MD)
    if BEGIN.split(" (")[0] in text:
        import re as _re
        text = _re.sub(r"<!-- brain:begin.*?<!-- brain:end -->\n?", block, text, flags=_re.S)
    else:
        text = (text.rstrip() + "\n\n" if text.strip() else "") + block
    CLAUDE_MD.parent.mkdir(parents=True, exist_ok=True)
    CLAUDE_MD.write_text(text)
    print(f"  wrote managed block in {CLAUDE_MD}")
    if CODEX_AGENTS.parent.exists():
        c_src = Path.home() / "brain/config/AGENTS.global.md"
        if c_src.exists():
            c_begin = "<!-- brain:begin (managed by `brain install`; edit ~/brain/config/AGENTS.global.md) -->"
            c_block = f"{c_begin}\n{c_src.read_text().strip()}\n{END}\n"
            c_text = CODEX_AGENTS.read_text() if CODEX_AGENTS.exists() else ""
            _backup(CODEX_AGENTS)
            if BEGIN.split(" (")[0] in c_text:
                import re as _re
                c_text = _re.sub(r"<!-- brain:begin.*?<!-- brain:end -->\n?", c_block, c_text, flags=_re.S)
            else:
                c_text = (c_text.rstrip() + "\n\n" if c_text.strip() else "") + c_block
            CODEX_AGENTS.write_text(c_text)
            print(f"  wrote managed block in {CODEX_AGENTS}")
    _agy_install_plugin(include_hooks=True, include_rules=True)
    for dst_root in (SKILLS_DST, CODEX_SKILLS):
        if dst_root == CODEX_SKILLS and not CODEX_CONFIG.parent.exists():
            continue
        dst_root.mkdir(parents=True, exist_ok=True)
        for src in sorted(SKILLS_SRC.iterdir()):
            if not src.is_dir():
                continue
            dst = dst_root / src.name
            if dst.is_symlink() and dst.resolve() == src.resolve():
                continue
            if dst.exists() or dst.is_symlink():
                print(f"  skip skill {src.name}: {dst} exists and is not brain's")
                continue
            dst.symlink_to(src)
            print(f"  linked skill {src.name} -> {dst_root}")
    print("done. Restart Claude Code / Codex / Antigravity sessions to pick up MCP + hooks + rules + skills.")
    return 0


def cmd_uninstall(a) -> int:
    """Remove only what `brain install` added (hooks, MCP entry, CLAUDE.md/AGENTS.md block, Antigravity plugin,
    skill links, LaunchAgents). Never deletes data (Postgres, mirror, backups, models stay)."""
    if a.dry_run:
        print("would remove: brain hooks, MCP 'brain', CLAUDE.md/AGENTS.md blocks, Antigravity plugin, skill links, LaunchAgents " + ", ".join(AGENTS))
        return 0
    if CLAUDE_SETTINGS.exists():
        _backup(CLAUDE_SETTINGS)
        st = json.loads(CLAUDE_SETTINGS.read_text())
        for ev, entries in list(st.get("hooks", {}).items()):
            st["hooks"][ev] = [e for e in entries if not any(HOOK_URL in x.get("command", "") for x in e.get("hooks", []))]
            if not st["hooks"][ev]:
                del st["hooks"][ev]
        CLAUDE_SETTINGS.write_text(json.dumps(st, indent=2) + "\n")
    _claude("mcp", "remove", "-s", "user", "brain")
    if CODEX_CONFIG.exists():
        raw = re.sub(r"(?ms)^\[mcp_servers\.brain(?:\.http_headers)?\]\n.*?(?=^\[|\Z)", "", CODEX_CONFIG.read_text()).rstrip()
        CODEX_CONFIG.write_text(raw + "\n")
    if CODEX_HOOKS.exists():
        st = json.loads(CODEX_HOOKS.read_text())
        for ev, entries in list(st.get("hooks", {}).items()):
            st["hooks"][ev] = [e for e in entries if not any(HOOK_URL in x.get("command", "") for x in e.get("hooks", []))]
            if not st["hooks"][ev]:
                del st["hooks"][ev]
        CODEX_HOOKS.write_text(json.dumps(st, indent=2) + "\n")
    if AGY_PLUGIN_DIR.exists():
        shutil.rmtree(AGY_PLUGIN_DIR, ignore_errors=True)
    if COPILOT_MCP.exists():
        try:
            cfg = json.loads(COPILOT_MCP.read_text())
            if isinstance(cfg.get("mcpServers"), dict) and "brain" in cfg["mcpServers"]:
                del cfg["mcpServers"]["brain"]
                COPILOT_MCP.write_text(json.dumps(cfg, indent=2) + "\n")
        except json.JSONDecodeError:
            pass
    for md in (CLAUDE_MD, CODEX_AGENTS):
        if md.exists():
            import re as _re
            _backup(md)
            md.write_text(_re.sub(r"\n*<!-- brain:begin.*?<!-- brain:end -->\n?", "\n", md.read_text(), flags=_re.S))
    for dst_root in (SKILLS_DST, CODEX_SKILLS):
        for dst in dst_root.iterdir() if dst_root.exists() else []:
            if dst.is_symlink() and str(dst.resolve()).startswith(str(SKILLS_SRC)):
                dst.unlink()
    import os as _os
    for label in AGENTS:
        subprocess.run(["launchctl", "bootout", f"gui/{_os.getuid()}/{label}"], capture_output=True)
    print("uninstalled brain integration (data kept). Postgres stays managed by `brew services`.")
    return 0


def cmd_lock_models(a) -> int:
    """Lock the model choice everywhere it matters: config/models.json (gateway + code layer),
    config/hindsight.env (memory layer), oMLX per-model settings (pin embedder + reranker; LLM idle-unload,
    thinking off, optional TurboQuant KV), and an explicit last-token pooling config for the embedder.
    Runs oMLX's own settings API in its venv; restarts oMLX (and Hindsight if loaded) to apply."""
    import os
    import re as _re
    home = Path.home()
    mj = home / "brain/config/models.json"
    cfg = json.loads(mj.read_text())
    cfg["embedder"]["model"], cfg["embedder"]["dims"] = a.embedder, a.dims
    cfg["reranker"]["model"] = a.reranker
    cfg["reranker"]["max_chars"] = a.rerank_chars
    if a.llm:
        cfg["extraction_llm"]["model"] = a.llm
    cfg["locked"] = True
    cfg["locked_at"] = dt.datetime.now().isoformat(timespec="seconds")
    mj.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"models.json locked: embedder {a.embedder}@{a.dims}, reranker {a.reranker} ({a.rerank_chars} chars), llm {cfg['extraction_llm']['model']}")
    pool = home / "brain/models" / a.embedder / "1_Pooling"
    if not (pool / "config.json").exists():
        pool.mkdir(parents=True, exist_ok=True)
        (pool / "config.json").write_text(json.dumps({"pooling_mode_lasttoken": True, "pooling_mode_mean_tokens": False,
                                                      "pooling_mode_cls_token": False, "include_prompt": True}, indent=1) + "\n")
        print(f"declared last-token pooling in {pool}/config.json")
    hs = home / "brain/config/hindsight.env"
    t = hs.read_text()
    t = _re.sub(r"(?m)^HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL=.*$", f"HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL={a.embedder}", t)
    t = _re.sub(r"(?m)^HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS=.*$", f"HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS={a.dims}", t)
    if a.llm:
        t = _re.sub(r"(?m)^HINDSIGHT_API_LLM_MODEL=.*$", f"HINDSIGHT_API_LLM_MODEL={a.llm}", t)
    t = t.replace("# Models are PROVISIONAL until EVAL.md locks them", f"# Models LOCKED {cfg['locked_at']} (EVAL.md 'Model decisions')")
    hs.write_text(t)
    print("hindsight.env updated")
    llms = [m for m in (a.llm, *(a.other_llms or [])) if m]
    script = f"""
from pathlib import Path
from omlx.model_settings import ModelSettingsManager, ModelSettings
m = ModelSettingsManager(Path({str(home / 'brain/omlx-base')!r}))
def put(mid, **kw):
    cur = m.get_settings(mid) if hasattr(m, 'get_settings') else None
    s = cur or ModelSettings()
    for k, v in kw.items():
        setattr(s, k, v)
    m.set_settings(mid, s)
    print('  oMLX settings', mid, kw)
# on demand (the user, 2026-12-05): loaded by the first request, unloaded after --retrieval-ttl idle seconds
put({a.embedder!r}, is_pinned=False, ttl_seconds={a.retrieval_ttl}, model_type_override='embedding')
put({a.reranker!r}, is_pinned=False, ttl_seconds={a.retrieval_ttl}, model_type_override='reranker')
for llm in {llms!r}:
    put(llm, is_pinned=False, ttl_seconds={a.llm_ttl}, enable_thinking=False,
        turboquant_kv_enabled={bool(a.turboquant)}, **({{'turboquant_kv_scheme': 'turboquant', 'turboquant_kv_bits': 4}} if {bool(a.turboquant)} else {{}}))
"""
    r = subprocess.run([str(home / "brain/.venvs/omlx/bin/python"), "-c", script], capture_output=True, text=True,
                       env={**os.environ, "OMLX_BASE_PATH": str(home / "brain/omlx-base")})
    print(r.stdout.strip() or r.stderr.strip()[-800:])
    subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brain.omlx"], capture_output=True)
    print("restarted oMLX (models load on first use)")
    # Hindsight reads hindsight.env only at start: restart it too, once oMLX answers again (it embeds on start-up)
    import time
    import httpx
    for _ in range(180):
        try:
            if httpx.get("http://127.0.0.1:8000/v1/models", timeout=2).status_code < 500:
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    hs_r = subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brain.hindsight"], capture_output=True)
    print("restarted Hindsight (hindsight.env re-read)" if hs_r.returncode == 0 else "Hindsight not loaded: not restarted")
    return 0 if r.returncode == 0 else 1


PAUSE_ORDER = ["com.brain.nightly", "com.brain.gateway", "com.brain.system1", "com.brain.hindsight", "com.brain.omlx"]
PAUSE_STATE = Path.home() / "brain/var/paused.json"
HEALTH = {"com.brain.omlx": "http://127.0.0.1:8000/v1/models", "com.brain.hindsight": "http://127.0.0.1:8888/health",
          "com.brain.system1": "http://127.0.0.1:8011/health", "com.brain.gateway": "http://127.0.0.1:7777/health"}


def quiet_report() -> tuple[bool, list[str]]:
    """Benchmarks need an otherwise idle machine (the user, 2026-12-14): memory free, swap, load, and the heaviest
    processes that are not brain's own."""
    notes, ok = [], True
    free = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout.strip().splitlines()
    pct = int(re.search(r"(\d+)%", free[-1]).group(1)) if free and re.search(r"(\d+)%", free[-1]) else 0
    load1 = os.getloadavg()[0]
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    used = float(m.group(1)) if (m := re.search(r"used = ([\d.]+)M", swap)) else 0.0
    notes.append(f"memory free {pct}% · load {load1:.2f} · swap used {used / 1024:.1f} GB")
    if pct < 40 or load1 > 2.5:
        ok = False
        notes.append("busy: need >= 40% memory free and load <= 2.5")
    top = subprocess.run(["ps", "-Ao", "%cpu,rss,comm", "-r"], capture_output=True, text=True).stdout.splitlines()[1:]
    heavy = [l.split(None, 2) for l in top if l.strip()]
    heavy = [(float(c), int(r) / 1048576, n) for c, r, n in heavy if float(c) >= 15 or int(r) > 1_500_000]
    for c, gb, n in heavy[:6]:
        notes.append(f"  {c:5.1f}% cpu {gb:5.2f} GB  {n[-70:]}")
    return ok, notes


def cmd_pause_resume(a) -> int:
    uid = os.getuid()
    agents_dir = Path.home() / "Library/LaunchAgents"
    if a.cmd == "quiet-check":
        ok, notes = quiet_report()
        print("\n".join(notes))
        print("quiet: ok" if ok else "quiet: NOT quiet")
        return 0 if ok else 1
    if a.cmd == "pause":
        running = []
        for label in PAUSE_ORDER:
            r = subprocess.run(["launchctl", "print", f"gui/{uid}/{label}"], capture_output=True, text=True)
            if r.returncode == 0:
                running.append(label)
                subprocess.run(["launchctl", "bootout", f"gui/{uid}/{label}"], capture_output=True)
        PAUSE_STATE.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(PAUSE_STATE.read_text()).get("stopped", []) if PAUSE_STATE.exists() else []
        PAUSE_STATE.write_text(json.dumps({"stopped": sorted(set(prev) | set(running)), "at": dt.datetime.now().isoformat()}))
        print(f"paused: {', '.join(running) or 'nothing was running'} (Postgres stays up; hooks fail open meanwhile)")
        print("resume with: brain resume")
        time.sleep(3)   # let the model processes give their memory back
        ok, notes = quiet_report()
        print("\n".join(notes))
        if not ok and not a.force:
            print("the machine is still busy without brain: benchmark numbers would be noisy (see above)")
        return 0
    # resume: in dependency order (models, memory engine, decision worker, gateway, nightly)
    stopped = json.loads(PAUSE_STATE.read_text()).get("stopped", []) if PAUSE_STATE.exists() else PAUSE_ORDER
    for label in reversed(PAUSE_ORDER):
        if label not in stopped:
            continue
        plist = agents_dir / f"{label}.plist"
        r = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(plist)], capture_output=True, text=True)
        if r.returncode not in (0, 5, 37):   # 5/37: already loaded
            print(f"{label}: launchctl bootstrap failed ({r.returncode}): {r.stderr.strip()[:200]}")
        url = HEALTH.get(label)
        for _ in range(90 if url else 0):
            try:
                import httpx
                if httpx.get(url, timeout=2).status_code < 500:
                    break
            except Exception:
                pass
            time.sleep(1)
        print(f"resumed {label}")
    PAUSE_STATE.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain", description="local brain: memory + code + docs retrieval for Claude Code")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="health of every service, ports, RAM, offline check")
    sub.add_parser("status", help="services + repos + memory governance summary")
    s = sub.add_parser("add-repo"); s.add_argument("path"); s.add_argument("--slug"); s.add_argument("--no-mcp", action="store_true")
    s = sub.add_parser("remove-repo"); s.add_argument("slug")
    s = sub.add_parser("reindex"); s.add_argument("slug"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("review"); s.add_argument("--approve", nargs="*"); s.add_argument("--reject", nargs="*")
    s.add_argument("--accept-proposal", type=int, nargs="*", help="apply supersede proposals (by number)")
    s.add_argument("--dismiss-proposal", type=int, nargs="*", help="close supersede proposals without applying them")
    s.add_argument("--retaint", action="store_true",
                   help="re-check session-derived memories (provisional and quarantined) against the current taint rules and their "
                        "transcripts: newly found untrusted reads quarantine; quarantined ones now clean go back to provisional")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--approve-all-older-than", type=int)
    s = sub.add_parser("bootstrap", help="index + profile + backfill a repo (default: current directory)")
    s.add_argument("path", nargs="?", default=".")
    s.add_argument("--slug")
    s.add_argument("--dry-run", action="store_true", help="show the profile and backfill plan, change nothing")
    s.add_argument("--no-backfill", action="store_true")
    s = sub.add_parser("install", help="services + MCP + hooks + CLAUDE.md block + skills (backs up first)")
    s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("uninstall", help="remove only what install added; never deletes data")
    s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("lock-models", help="lock embedder/reranker/LLM in models.json, hindsight.env and oMLX settings")
    s.add_argument("--embedder", required=True); s.add_argument("--dims", type=int, default=1024)
    s.add_argument("--reranker", required=True); s.add_argument("--rerank-chars", type=int, default=800)
    s.add_argument("--llm"); s.add_argument("--other-llms", nargs="*"); s.add_argument("--llm-ttl", type=int, default=300)
    s.add_argument("--retrieval-ttl", type=int, default=600, help="idle seconds before the embedder and reranker unload")
    s.add_argument("--turboquant", action="store_true", help="TurboQuant 4-bit KV cache for the LLMs")
    sub.add_parser("mcp-install")
    s = sub.add_parser("hooks-install"); s.add_argument("--dry-run", action="store_true")
    sub.add_parser("rotate-token", help="new gateway token in secrets.env, MCP entries, hooks; restart; verify")
    s = sub.add_parser("backup", help="export the Markdown mirror (git) + pg_dump (14 dailies)")
    s.add_argument("--restore-test", action="store_true", help="restore the newest dump into a scratch database and compare")
    sub.add_parser("nightly", help="reindex, prune, auto-promote, mirror, backup")
    s = sub.add_parser("docs-summarize", help="one-line LLM summaries for long doc sections (local model)")
    s.add_argument("--doc", help="doc id, path or title fragment")
    s.add_argument("--repo", help="every indexed doc of this repo")
    s = sub.add_parser("coverage-map", help="map tests to the lines they execute (runs the repo's tests under coverage)")
    s.add_argument("slug")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--enable", action="store_true", help="opt the repo in (nightly refreshes it weekly), then build")
    g.add_argument("--disable", action="store_true", help="opt the repo out")
    s = sub.add_parser("eval", help="run evals on the real pipeline: code | recall | docs | usage | all")
    s.add_argument("suite", nargs="?", default="code", choices=["code", "recall", "docs", "usage", "all"])
    s.add_argument("--label", default="cli")
    s.add_argument("--record", action="store_true", help="append the results to EVAL.md's self-eval table")
    s = sub.add_parser("rebuild", help="recreate indexes from mirror + repos into BRAIN_PG_DSN (test on a scratch DB)")
    s.add_argument("--scratch", action="store_true", help="target the brain_scratch database")
    s = sub.add_parser("index-doc", help="index a Markdown or PDF document outside any repo (specs, papers) as a global doc")
    s.add_argument("path")
    s.add_argument("--repo", help="attach it to a repo's docs instead of the global ones")
    s.add_argument("--summarize", action="store_true", help="also write the sections' one-line summaries now (local LLM)")
    s = sub.add_parser("system1-status", help="check System 1 local MLX decision worker status and memory")
    sub.add_parser("system1-reload", help="hot-reload the configured System 1 decision model")
    s = sub.add_parser("pause", help="stop brain's services (models, gateway, nightly) for a clean benchmark; Postgres stays")
    s.add_argument("--force", action="store_true", help="pause even if the machine is busy")
    sub.add_parser("resume", help="start the services `brain pause` stopped, and wait until they answer")
    sub.add_parser("quiet-check", help="is this Mac quiet enough to benchmark on? (memory, swap, load, busy processes)")
    a = p.parse_args(argv)
    if a.cmd == "pause" or a.cmd == "resume" or a.cmd == "quiet-check":
        return cmd_pause_resume(a)
    if a.cmd == "system1-status":
        from .system1.engine import get_engine
        print(json.dumps(get_engine().health(), indent=2))
        return 0
    if a.cmd == "system1-reload":
        import httpx
        from .db import secrets
        r = httpx.post("http://127.0.0.1:8011/v1/reload", headers={"X-Brain-Token": secrets()["BRAIN_TOKEN"]}, timeout=60)
        r.raise_for_status()
        print(r.text)
        return 0
    if a.cmd == "doctor":
        from . import doctor
        return doctor.run(verbose=True)
    if a.cmd == "bootstrap":
        from .bootstrap import bootstrap
        bootstrap(Path(a.path).expanduser(), slug=a.slug, backfill=not a.no_backfill, dry_run=a.dry_run)
        return 0
    if a.cmd == "eval":
        from .evals import SUITES, run
        from .jobs import lease
        with lease("eval", wait_s=600, who="cli"):
            rows = run(list(SUITES) if a.suite == "all" else [a.suite], a.label, a.record)
        for r in rows:
            print(f"{r['suite']:7s} {r['set']}: {r['result']}  ({r['latency']} ms)")
        if a.record:
            print("recorded in EVAL.md")
        return 0 if not any(r["result"].startswith("FAILED") for r in rows) else 1
    if a.cmd == "index-doc":
        from .docs.store import index_file
        p = Path(a.path).expanduser().resolve()
        doc_id, changed = index_file(p, a.repo, p.name)
        print(f"doc {doc_id}: {'indexed' if changed else 'unchanged'} ({p.name}); browse with doc_tree('{doc_id}')")
        if a.summarize:
            from .docs.summarize import summarise_doc
            print(f"{summarise_doc(doc_id)} sections summarised")
        return 0
    if a.cmd == "docs-summarize":
        from .db import connect
        from .docs.store import resolve_doc
        from .docs.summarize import summarise_doc
        from .jobs import lease
        with connect() as conn:
            if a.doc:
                d = resolve_doc(conn, a.doc, a.repo)
                ids = [d[0]] if d else []
            else:
                ids = [r[0] for r in conn.execute("SELECT id FROM docs.documents WHERE valid_to IS NULL AND repo IS NOT DISTINCT FROM %s "
                                                  "ORDER BY line_count DESC", (a.repo,))]
        with lease("docs-summarize", wait_s=600, who="cli"):
            for i in ids:
                print(f"doc {i}: {summarise_doc(i)} sections summarised", flush=True)
        return 0
    if a.cmd == "coverage-map":
        from .db import connect
        if a.enable or a.disable:
            with connect() as conn:
                conn.execute("UPDATE code.repos SET settings = settings || %s::jsonb WHERE slug=%s",
                             (json.dumps({"coverage_map": bool(a.enable)}), a.slug))
            print(f"coverage map {'enabled' if a.enable else 'disabled'} for {a.slug}")
            if a.disable:
                return 0
        from .code.coverage_map import build
        from .jobs import lease
        with lease(f"coverage:{a.slug}", wait_s=600, who="cli"):
            print(json.dumps(build(a.slug), indent=1))
        return 0
    if a.cmd == "rebuild":
        import os
        if a.scratch:
            from .db import dsn
            os.environ["BRAIN_PG_DSN"] = dsn().rsplit("/", 1)[0] + "/brain_scratch"
            dsn.cache_clear()
        from .maintenance import rebuild
        rebuild()
        return 0
    if a.cmd == "backup":
        if a.restore_test:
            from .jobs import lease
            from .maintenance import restore_test
            with lease("restore-test", wait_s=600, who="cli"):
                r = restore_test()
            print(json.dumps(r, indent=1))
            return 0 if r["ok"] else 1
        from .maintenance import export_mirror, pg_backup
        print(json.dumps({"mirror": export_mirror(), "backup": pg_backup()}, indent=1))
        return 0
    if a.cmd == "nightly":
        from .maintenance import nightly
        print(json.dumps(nightly(), indent=1, default=str))
        return 0
    handlers = {"lock-models": cmd_lock_models, "install": cmd_install, "uninstall": cmd_uninstall, "status": cmd_status, "add-repo": cmd_add_repo, "remove-repo": cmd_remove_repo, "reindex": cmd_reindex,
                "review": cmd_review, "mcp-install": cmd_mcp_install, "hooks-install": cmd_hooks_install,
                "rotate-token": cmd_rotate_token}
    if a.cmd in handlers:
        return handlers[a.cmd](a)
    print(f"brain {a.cmd}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
