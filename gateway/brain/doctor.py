"""`brain doctor` / `brain status`: health of every service, ports, RAM, offline flags."""
from __future__ import annotations
import json, os, plistlib, re, shutil, subprocess, urllib.request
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


def run(verbose: bool = True) -> int:
    failures = 0
    total_rss = 0.0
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
            g = tree_rss_gb(root_pid)
            total_rss += g
            notes.append(f"rss {g:.2f} GB")
        if s["label"].startswith("com.brain."):
            env = plist_env(s["label"])
            missing = [k for k in OFFLINE_ENV if env.get(k) != "1"]
            if missing:
                status = FAIL if status == FAIL else WARN
                notes.append(f"offline env missing {missing}")
        rows.append((name, status, ", ".join(notes)))
    for name, st, note in rows:
        print(f"  {name:10s} {st:15s} {note}")
    # RAM budget
    st = OK if total_rss <= BUDGET_STEADY_GB else FAIL
    if st == FAIL:
        failures += 1
    print(f"  {'ram':10s} {st:15s} stack RSS {total_rss:.2f} GB (steady budget {BUDGET_STEADY_GB} GB, peak {BUDGET_PEAK_GB} GB)")
    # system
    vm = _run(["memory_pressure", "-Q"]).strip().splitlines()
    print(f"  {'system':10s} {OK:15s} {vm[-1] if vm else ''}; disk free {shutil.disk_usage(HOME).free/1e9:.0f} GB")
    # omlx loaded models
    ok, body = http_ok("http://127.0.0.1:8000/v1/models")
    if ok:
        try:
            ids = [m["id"] for m in json.loads(body if body.endswith("}") else _fetch("http://127.0.0.1:8000/v1/models"))["data"]]
        except Exception:
            ids = []
        print(f"  {'models':10s} {OK:15s} {len(ids)} discovered: {', '.join(ids) or '-'}")
    print("\nhealthy" if failures == 0 else f"\n{failures} problem(s)")
    return 1 if failures else 0


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=3) as r:
        return r.read().decode()
