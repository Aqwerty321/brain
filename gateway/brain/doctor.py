"""`brain doctor` / `brain status`: health of every service, ports, RAM, offline flags."""
from __future__ import annotations
import json, os, plistlib, re, shutil, subprocess, urllib.request
from pathlib import Path
from .config import SERVICES, BUDGET_STEADY_GB, BUDGET_PEAK_GB, OFFLINE_ENV, HOME, ROOT

OK, WARN, FAIL = "\033[32mok\033[0m", "\033[33mwarn\033[0m", "\033[31mFAIL\033[0m"


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def launchd_state(label: str) -> tuple[bool, int | None]:
    out = _run(["launchctl", "print", f"gui/{os.getuid()}/{label}"])
    if not out:
        return False, None
    m = re.search(r"\bpid = (\d+)", out)
    return True, int(m.group(1)) if m else None


def listeners(port: int) -> list[tuple[str, int]]:
    """Return [(address, pid)] for LISTEN sockets on port."""
    out = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpn"])
    res, pid = [], None
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n"):
            res.append((line[1:].rsplit(":", 1)[0], pid))
    return res


def _footprint_bytes(pid: int) -> tuple[int, int]:
    """(phys_footprint, phys_footprint_peak) in bytes. The formatted output rounds anything >= 10 GiB to a
    whole GiB ("13 GB"), so read exact bytes; the peak is the kernel's lifetime high-water mark for the
    process (catches spikes a sampler misses)."""
    import re as _re
    out = _run(["footprint", "-f", "bytes", "-p", str(pid)])
    cur = _re.search(r"phys_footprint:\s*(\d+)\s*B", out)
    peak = _re.search(r"phys_footprint_peak:\s*(\d+)\s*B", out)
    return (int(cur.group(1)) if cur else 0, int(peak.group(1)) if peak else 0)


def tree_footprint_gb(pid: int) -> float:
    """Physical footprint (macOS `footprint`, GiB) summed over the process tree. Unlike RSS this includes
    Metal/IOAccelerator memory, which is where MLX keeps model weights (RSS under-reports ~20x)."""
    return sum(_footprint_bytes(p)[0] for p in tree_pid_list(pid)) / 2**30


def tree_footprint_peak_gb(pid: int) -> float:
    """Sum of each process's lifetime peak footprint (GiB): an upper bound on the tree's peak since start."""
    return sum(_footprint_bytes(p)[1] for p in tree_pid_list(pid)) / 2**30


def tree_rss_gb(pid: int) -> float:
    """RSS of pid plus all descendants, in GB (measured via ps)."""
    out = _run(["ps", "-axo", "pid=,ppid=,rss="])
    kids: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for line in out.splitlines():
        p, pp, r = map(int, line.split())
        kids.setdefault(pp, []).append(p)
        rss[p] = r
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack.extend(kids.get(p, []))
    return total / 1024 / 1024


def external_connections(pids: list[int]) -> list[str]:
    """Established TCP connections from these processes to anything that is not loopback."""
    if not pids:
        return []
    out = _run(["lsof", "-nP", "-a", "-iTCP", "-sTCP:ESTABLISHED", "-p", ",".join(map(str, pids))])
    bad = []
    for line in out.splitlines()[1:]:
        name = line.split()[-2] if line.endswith("(ESTABLISHED)") else line.split()[-1]
        remote = name.split("->")[-1] if "->" in name else ""
        host = remote.rsplit(":", 1)[0].strip("[]")
        if remote and host not in ("127.0.0.1", "::1", "localhost"):
            bad.append(f"{line.split()[0]}({line.split()[1]})->{remote}")
    return bad


def tree_pid_list(pid: int) -> list[int]:
    out = _run(["ps", "-axo", "pid=,ppid="])
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        p, pp = map(int, line.split())
        kids.setdefault(pp, []).append(p)
    res, stack = [], [pid]
    while stack:
        q = stack.pop()
        res.append(q)
        stack.extend(kids.get(q, []))
    return res


def http_ok(url: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200, r.read(300).decode(errors="replace")
    except Exception as e:
        return False, type(e).__name__


def plist_env(label: str) -> dict:
    p = HOME / "Library/LaunchAgents" / f"{label}.plist"
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return plistlib.load(f).get("EnvironmentVariables", {})


def extra_checks() -> list[tuple[str, str, str]]:
    """(name, status, note) rows: hooks/token sanity, index staleness, backup age, governance queue."""
    import datetime as dt
    rows: list[tuple[str, str, str]] = []
    # hooks installed + carrying the current token + matchers covering the guarded tools
    settings = HOME / ".claude/settings.json"
    try:
        from .db import secrets
        tok = secrets().get("BRAIN_TOKEN", "")
        st = json.loads(settings.read_text()) if settings.exists() else {}
        cmds = [(ev, e.get("matcher", ""), x.get("command", "")) for ev, entries in st.get("hooks", {}).items()
                for e in entries for x in e.get("hooks", []) if "127.0.0.1:7777/hooks" in x.get("command", "")]
        if not cmds:
            rows.append(("hooks", WARN, "brain hooks not installed (brain install)"))
        else:
            stale_tok = [ev for ev, _m, c in cmds if tok and tok not in c]
            pre = " ".join(m for ev, m, _c in cmds if ev == "PreToolUse")
            post = " ".join(m for ev, m, _c in cmds if ev == "PostToolUse")
            fail = " ".join(m for ev, m, _c in cmds if ev == "PostToolUseFailure")
            missing = [f"{ev}:{t}" for ev, t, m in (("PreToolUse", "mcp__brain__retain", pre), ("PreToolUse", "Bash", pre),
                                                    ("PreToolUse", "Edit", pre), ("PostToolUse", "WebFetch", post),
                                                    ("PostToolUse", "mcp__", post), ("PostToolUseFailure", "Bash", fail)) if t not in m]
            ok = not stale_tok and not missing
            rows.append(("hooks", OK if ok else FAIL, f"{len(cmds)} brain hooks" + (f"; STALE TOKEN in {stale_tok}" if stale_tok else "")
                         + (f"; matchers miss {missing}" if missing else "")))
    except Exception as e:
        rows.append(("hooks", WARN, f"cannot read settings: {e}"))
    # index staleness + governance queue
    try:
        from .db import connect
        with connect() as conn:
            for slug, root, head, gen, sstatus in conn.execute(
                "SELECT slug, root, head_commit, active_generation, sync_status FROM code.repos WHERE slug NOT LIKE 'eval-%%' ORDER BY slug"
            ):
                if not head or not Path(root, ".git").exists():
                    continue
                behind = _run(["git", "-C", root, "rev-list", "--count", f"{head}..HEAD"]).strip() or "?"
                dirty = len([l for l in _run(["git", "-C", root, "status", "--porcelain"]).splitlines() if l.strip()])
                stale = behind not in ("0", "?") or sstatus != "ready"
                rows.append((f"index:{slug}", WARN if stale else OK,
                             f"gen={gen} ({sstatus}), {behind} commits since index, {dirty} uncommitted files"
                             + (" (brain reindex)" if stale else "")))
            q = dict(conn.execute("SELECT status, count(*) FROM brain.memory_docs GROUP BY status").fetchall())
            props = conn.execute("SELECT count(*) FROM brain.proposals WHERE status='open'").fetchone()[0]
            failed = conn.execute("SELECT count(*) FROM brain.events WHERE status='failed'").fetchone()[0]
            rows.append(("governance", WARN if q.get("quarantined") or failed else OK,
                         f"provisional {q.get('provisional', 0)}, quarantined {q.get('quarantined', 0)}, approved {q.get('approved', 0)}, "
                         f"open proposals {props}, failed events {failed}"))
    except Exception as e:
        rows.append(("db", FAIL, f"query failed: {e}"))
    # backup age
    dumps = sorted((ROOT / "backups").glob("brain-*.dump"))
    if not dumps:
        rows.append(("backup", WARN, "no pg_dump yet (brain backup)"))
    else:
        age_h = (dt.datetime.now().timestamp() - dumps[-1].stat().st_mtime) / 3600
        rows.append(("backup", OK if age_h < 30 else WARN, f"latest {dumps[-1].name} ({age_h:.0f} h old, {len(dumps)} kept)"))
    rows += _restore_row() + _jobs_row() + _mcp_row() + _plugins_row()
    from .omlx_guard import doctor_row as _omlx_guard_row
    rows += _omlx_guard_row()
    return rows


TRIM_AFTER_DAYS = 30   # a plugin layer still unused this long after install doesn't earn its always-on tokens


def _plugins_row() -> list[tuple[str, str, str]]:
    """Use of user-installed plugin layers (Claude Code's own pluginUsage counters), judged TRIM_AFTER_DAYS after
    install: a layer nobody used by then is a candidate to uninstall (`claude plugin uninstall <name>`)."""
    import datetime as dt
    try:
        usage = json.loads((HOME / ".claude.json").read_text()).get("pluginUsage", {})
        installed = json.loads((HOME / ".claude/plugins/installed_plugins.json").read_text()).get("plugins", {})
    except Exception as e:
        return [("plugins", WARN, f"cannot read: {e}")]
    now = dt.datetime.now(dt.timezone.utc)
    rows = []
    by_market: dict[str, list[tuple[str, int, float]]] = {}
    for name, entries in installed.items():
        e = entries[0] if isinstance(entries, list) and entries else entries
        if not isinstance(e, dict) or e.get("scope") != "user" or not e.get("installedAt"):
            continue
        age = (now - dt.datetime.fromisoformat(e["installedAt"].replace("Z", "+00:00"))).days
        by_market.setdefault(name.split("@")[-1], []).append((name.split("@")[0], int(usage.get(name, {}).get("usageCount", 0)), age))
    for market, layers in sorted(by_market.items()):
        age = max(a for _, _, a in layers)
        unused = [n for n, u, a in layers if u == 0 and a >= TRIM_AFTER_DAYS]
        note = (f"{len(layers)} layers, {sum(u for _, u, _ in layers)} uses in {age} d ("
                + ", ".join(f"{n} {u}" for n, u, _ in sorted(layers)) + ")")
        if unused:
            note += f"; unused after {TRIM_AFTER_DAYS} d: {', '.join(unused)} (consider `claude plugin uninstall <layer>@{market}`)"
        elif age < TRIM_AFTER_DAYS:
            note += f"; trim check in {TRIM_AFTER_DAYS - age} d"
        rows.append((f"plugins:{market}", WARN if unused else OK, note))
    return rows


def _restore_row() -> list[tuple[str, str, str]]:
    """The last restore test (nightly, weekly): proof the dumps restore, not only that they exist."""
    import datetime as dt
    try:
        from .db import connect
        with connect() as conn:
            row = conn.execute("SELECT v, updated_at FROM brain.kv WHERE k='restore_test'").fetchone()
    except Exception as e:
        return [("restore", WARN, f"cannot read: {e}")]
    if not row:
        return [("restore", WARN, "never tested (brain backup --restore-test)")]
    v, at = row
    age_d = (dt.datetime.now(dt.timezone.utc) - at).total_seconds() / 86400
    status = FAIL if not v.get("ok") else OK if age_d < 8 else WARN
    return [("restore", status, f"{v.get('dump')} restored {age_d:.0f} d ago in {v.get('seconds')} s: "
             + ("ok" if v.get("ok") else f"FAILED {v.get('error', '')}")[:160])]


def _jobs_row() -> list[tuple[str, str, str]]:
    """Heavy-job lease holder, memory pressure, and runs that did not end ok in the last week."""
    try:
        from .db import connect
        from .jobs import CRITICAL, LEVELS, LOCK, pressure_level
        with connect() as conn:
            run = conn.execute("SELECT job, who, started_at FROM brain.jobs WHERE finished_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()
            held = conn.execute("SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND granted AND classid=%s AND objid=%s",
                                (LOCK >> 32, LOCK & 0xFFFFFFFF)).fetchone()[0]
            night = conn.execute("SELECT outcome, started_at FROM brain.jobs WHERE job='nightly' AND finished_at IS NOT NULL "
                                 "ORDER BY id DESC LIMIT 1").fetchone()
            # each job judged by its latest run this week: a failure a later run fixed is history, not a warning
            bad = conn.execute("SELECT job, outcome FROM (SELECT DISTINCT ON (job) job, outcome, id FROM brain.jobs "
                               "WHERE finished_at > now() - interval '7 days' ORDER BY job, id DESC) last WHERE outcome <> 'ok' "
                               "ORDER BY id DESC LIMIT 3").fetchall()
        lvl = pressure_level()
        note = (f"running {run[0]} ({run[1]}) since {run[2]:%H:%M}" if run else "lease held (a job is starting)" if held else "idle")
        note += f"; memory pressure {LEVELS.get(lvl, lvl)}"
        if night:
            note += f"; last nightly {night[0][:40]} ({night[1]:%m-%d %H:%M})"
        if bad:
            note += "; not ok this week: " + ", ".join(f"{j} {o[:40]}" for j, o in bad)
        return [("jobs", OK if lvl < CRITICAL and not bad else WARN, note)]
    except Exception as e:
        return [("jobs", WARN, f"cannot read: {e}")]


def _mcp_row() -> list[tuple[str, str, str]]:
    """Every `brain` MCP entry (user scope and per-project local scope) points at the gateway with the current
    token, and every brain tool a hook matcher names is one the gateway serves (a renamed tool or server would
    silently stop the taint binding)."""
    import asyncio
    try:
        from .db import secrets
        from .mcp_client import alist_tools
        tok = secrets().get("BRAIN_TOKEN", "")
        cj = json.loads((HOME / ".claude.json").read_text())
        entries = [("user", (cj.get("mcpServers") or {}).get("brain"))] + [
            (f"local:{Path(p).name}", (pc.get("mcpServers") or {}).get("brain")) for p, pc in (cj.get("projects") or {}).items()]
        entries = [(scope, e) for scope, e in entries if e]
        bad = [scope for scope, e in entries
               if "127.0.0.1:7777" not in e.get("url", "") or (tok and tok not in json.dumps(e.get("headers") or {}))]
        st = json.loads((HOME / ".claude/settings.json").read_text())
        named = {t.split("__", 2)[2] for entries_ in st.get("hooks", {}).values() for e in entries_
                 for t in (e.get("matcher") or "").split("|") if t.startswith("mcp__brain__") and "*" not in t}
        served = set(asyncio.run(alist_tools()))
        unknown = sorted(named - served)
        ok = bool(entries) and not bad and not unknown
        note = f"{len(entries)} entries ({', '.join(s for s, _ in entries)}), gateway serves {len(served)} tools"
        if bad:
            note += f"; WRONG URL OR STALE TOKEN in {bad} (brain rotate-token)"
        if unknown:
            note += f"; hook matchers name tools the gateway lacks: {unknown}"
        out_rows = [("mcp", OK if ok else FAIL, note)]
        codex_cfg = HOME / ".codex/config.toml"
        if codex_cfg.exists():
            ctext = codex_cfg.read_text()
            c_ok = "[mcp_servers.brain]" in ctext and "127.0.0.1:7777" in ctext and (not tok or tok in ctext)
            out_rows.append(("codex-mcp", OK if c_ok else FAIL,
                             "Codex MCP brain entry ok" if c_ok else "Codex MCP brain missing/stale token (brain mcp-install)"))
        agy_plugin = HOME / ".gemini/config/plugins/brain/mcp_config.json"
        if (HOME / ".gemini/config").exists():
            if agy_plugin.exists():
                atext = agy_plugin.read_text()
                a_ok = "127.0.0.1:7777" in atext and (not tok or tok in atext) and (HOME / ".gemini/config/plugins/brain/hooks.json").exists()
                out_rows.append(("agy-plugin", OK if a_ok else FAIL,
                                 "Antigravity plugin brain ok" if a_ok else "Antigravity plugin missing/stale token (brain install)"))
            else:
                out_rows.append(("agy-plugin", WARN, "Antigravity plugin not installed (brain install)"))
        copilot_mcp = HOME / ".copilot/mcp-config.json"
        if (HOME / ".copilot").exists():
            if copilot_mcp.exists() and "127.0.0.1:7777" in copilot_mcp.read_text() and (not tok or tok in copilot_mcp.read_text()):
                out_rows.append(("copilot", OK, "Copilot MCP brain entry ok"))
            else:
                out_rows.append(("copilot", WARN, "Copilot MCP brain missing/stale (brain mcp-install)"))
        return out_rows
    except Exception as e:
        return [("mcp", WARN, f"cannot check: {e}")]


def run(verbose: bool = True) -> int:
    failures = 0
    total_rss = 0.0
    total_peak = 0.0
    rows = []
    for name, s in SERVICES.items():
        loaded, pid = launchd_state(s["label"])
        if not loaded and s.get("planned"):
            rows.append((name, WARN, "not installed yet (planned)"))
            continue
        notes, status = [], OK
        if not loaded:
            status, failures = FAIL, failures + 1
            notes.append("launchd job not loaded")
        ls = listeners(s["port"])
        bad = [a for a, _ in ls if a not in ("127.0.0.1",)]
        if not ls:
            status, failures = FAIL, failures + 1
            notes.append(f"nothing listening on :{s['port']}")
        elif bad:
            status, failures = FAIL, failures + 1
            notes.append(f"NON-LOCAL bind {bad}")
        else:
            notes.append(f"127.0.0.1:{s['port']}")
        if s["health"]:
            ok, body = http_ok(s["health"])
            if not ok:
                status, failures = FAIL, failures + 1
            notes.append("health ok" if ok else f"health {body}")
        root_pid = pid or (ls[0][1] if ls else None)
        if root_pid:
            g, pk = tree_footprint_gb(root_pid), tree_footprint_peak_gb(root_pid)
            total_rss += g
            total_peak += pk
            notes.append(f"footprint {g:.2f} GB (lifetime peak {pk:.2f})")
            ext = external_connections(tree_pid_list(root_pid))
            if ext:
                status, failures = FAIL, failures + 1
                notes.append(f"EXTERNAL CONNECTIONS {ext[:3]}")
        if s["label"].startswith("com.brain."):
            env = plist_env(s["label"])
            missing = [k for k in OFFLINE_ENV if env.get(k) != "1"]
            if missing:
                status = FAIL if status == FAIL else WARN
                notes.append(f"offline env missing {missing}")
        rows.append((name, status, ", ".join(notes)))
    for name, st, note in rows:
        print(f"  {name:10s} {st:15s} {note}")
    # RAM budget: steady unless an LLM (the on-demand extraction model) is resident -> peak. The embedder and reranker
    # are on demand too (10 min idle unload) but count as steady: they are what every recall needs
    loaded, transient = [], []
    try:
        st_json = json.loads(_fetch("http://127.0.0.1:8000/v1/models/status"))
        for m in st_json.get("models", []):
            if m.get("loaded"):
                loaded.append(m["id"] + ("*" if m.get("pinned") else ""))
                if m.get("engine_type") not in ("embedding", "reranker"):
                    transient.append(m["id"])
    except Exception:
        pass
    budget, mode = (BUDGET_PEAK_GB, "peak") if transient else (BUDGET_STEADY_GB, "steady")
    st = OK if total_rss <= budget else FAIL
    if st == FAIL:
        failures += 1
    print(f"  {'ram':10s} {st:15s} stack physical footprint {total_rss:.2f} GB vs {mode} budget {budget} GB "
          f"(loaded: {', '.join(loaded) or '-'}; * = pinned)")
    # upper bound: each service's own high-water mark since it started (peaks need not coincide)
    print(f"  {'ram-peak':10s} {OK if total_peak <= BUDGET_PEAK_GB else WARN:15s} sum of lifetime peaks {total_peak:.2f} GB "
          f"vs peak budget {BUDGET_PEAK_GB} GB (upper bound since each service started; GB = GiB)")
    # system
    vm = _run(["memory_pressure", "-Q"]).strip().splitlines()
    print(f"  {'system':10s} {OK:15s} {vm[-1] if vm else ''}; disk free {shutil.disk_usage(HOME).free/1e9:.0f} GB")
    # omlx loaded models + system1 status
    ok_s1, body_s1 = http_ok("http://127.0.0.1:8011/health")
    if ok_s1:
        try:
            s1 = json.loads(body_s1 if body_s1.endswith("}") else _fetch("http://127.0.0.1:8011/health"))
            mlx_st = s1.get("mlx") or {}
            print(
                f"  {'system1':10s} {OK:15s} {s1.get('model_id') or '-'} "
                f"({s1.get('quantization') or 'unloaded'}, text_only={s1.get('text_only')}, "
                f"rss={s1.get('rss_mb')} MB, mlx_peak={mlx_st.get('peak_mb')} MB, served={s1.get('requests_served', 0)})"
            )
        except Exception:
            pass
    ok, body = http_ok("http://127.0.0.1:8000/v1/models")
    if ok:
        try:
            ids = [m["id"] for m in json.loads(body if body.endswith("}") else _fetch("http://127.0.0.1:8000/v1/models"))["data"]]
        except Exception:
            ids = []
        print(f"  {'models':10s} {OK:15s} {len(ids)} discovered: {', '.join(ids) or '-'}")
    for name, st, note in extra_checks():
        if st == FAIL:
            failures += 1
        print(f"  {name:10s} {st:15s} {note}")
    print("\nhealthy" if failures == 0 else f"\n{failures} problem(s)")
    return 1 if failures else 0


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=3) as r:
        return r.read().decode()
