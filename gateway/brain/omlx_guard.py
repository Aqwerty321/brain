"""Restart oMLX when, idle, it holds far more memory than its loaded models need.

Why (2026-12-14, EVAL.md "System 1 on real data, on demand"): the engine pool unloaded qwen3.5-9b-4bit on its TTL
while embedding requests were in flight, logged "Settle ... indeterminate under concurrent activity; skipping settle
wait", and kept ~7.7 GB of GPU memory. The process sat at 12.1 GB with only the 4.4 GB embedder loaded, the Mac
swapped, and requests to oMLX hung. Only a restart gives the memory back.

The check: every `check_s`, if oMLX has had no request for `idle_s` (no active/waiting/loading requests, the request
counter unchanged, every model's last_access older than idle_s), compare its process-tree phys_footprint with the sum
of the loaded models' actual_size plus `slack_gb`. An excess on `strikes` checks in a row (each idle) restarts it with
`launchctl kickstart -k`, under the heavy-job lease so it never cuts an indexing or nightly run short, and no more
than once per `cooldown_s`. The restart is recorded in brain.jobs (job 'omlx-restart') and shown by `brain doctor`.
A restart unloads every model; they load again on their next request (the embedder in ~3 s).

Thresholds: config/models.json "omlx_guard" overrides DEFAULTS. Measured baseline 2026-12-14: footprint 12.12 GiB
with 11.16 GiB of models loaded, i.e. ~1 GiB of runtime overhead, so 2.5 GiB of slack leaves room for KV caches and
MLX's buffer cache without firing on a healthy server."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field

log = logging.getLogger("brain.omlx_guard")
LABEL = "com.brain.omlx"
JOB = "omlx-restart"
GIB = 2**30
DEFAULTS = {"enabled": True, "check_s": 120, "idle_s": 300, "slack_gb": 2.5, "strikes": 2, "cooldown_s": 1800}


def settings() -> dict:
    try:
        from .models import cfg
        return {**DEFAULTS, **(cfg().get("omlx_guard") or {})}
    except Exception:
        return dict(DEFAULTS)


@dataclass
class Sample:
    """One look at oMLX: its footprint and what /api/status and /v1/models/status say."""
    footprint_gb: float
    loaded: dict[str, float]          # model id -> actual_size (GiB) of each loaded model
    active: int = 0
    waiting: int = 0
    loading: int = 0
    total_requests: int = 0
    last_access: float = 0.0          # newest last_access over all models (epoch s); 0 when none
    pid: int | None = None

    @property
    def models_gb(self) -> float:
        return sum(self.loaded.values())

    def excess_gb(self, slack_gb: float) -> float:
        return self.footprint_gb - self.models_gb - slack_gb


@dataclass
class Guard:
    """The decision, with no I/O: feed it samples, it says what to do."""
    idle_s: float = DEFAULTS["idle_s"]
    slack_gb: float = DEFAULTS["slack_gb"]
    strikes_needed: int = DEFAULTS["strikes"]
    cooldown_s: float = DEFAULTS["cooldown_s"]
    strikes: int = 0
    last_total: int | None = None
    last_pid: int | None = None
    last_restart: float = 0.0
    history: list[str] = field(default_factory=list)

    def idle(self, s: Sample, now: float) -> bool:
        if s.active or s.waiting or s.loading:
            return False
        if self.last_total is not None and s.total_requests != self.last_total and s.pid == self.last_pid:
            return False   # requests came in since the last check
        return not s.last_access or now - s.last_access >= self.idle_s

    def step(self, s: Sample, now: float) -> str:
        """'busy' (requests recently: no judgement), 'ok', 'suspect' (an excess, strike n of strikes_needed),
        'cooldown' (would restart, but one ran less than cooldown_s ago) or 'restart'."""
        idle = self.idle(s, now)
        self.last_total, self.last_pid = s.total_requests, s.pid
        if not idle:
            self.strikes = 0
            return "busy"
        if s.excess_gb(self.slack_gb) <= 0:
            self.strikes = 0
            return "ok"
        self.strikes += 1
        if self.strikes < self.strikes_needed:
            return "suspect"
        if self.last_restart and now - self.last_restart < self.cooldown_s:
            return "cooldown"
        return "restart"

    def restarted(self, now: float) -> None:
        self.strikes, self.last_restart, self.last_total, self.last_pid = 0, now, None, None


def _get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=5) as r:
        return json.loads(r.read().decode())


def _base() -> str:
    try:
        from .models import cfg
        return cfg()["omlx"].rstrip("/")
    except Exception:
        return "http://127.0.0.1:8000"


def take_sample() -> Sample | None:
    """None when oMLX is down or does not answer (nothing to judge: launchd restarts a crashed server)."""
    from .doctor import launchd_state, tree_footprint_gb
    _loaded, pid = launchd_state(LABEL)
    if not pid:
        return None
    try:
        base = _base()
        st, ms = _get(base, "/api/status"), _get(base, "/v1/models/status")
    except Exception:
        return None
    models = ms.get("models") or []
    loaded = {m["id"]: float(m.get("actual_size") or m.get("estimated_size") or 0) / GIB for m in models if m.get("loaded")}
    return Sample(footprint_gb=tree_footprint_gb(pid), loaded=loaded,
                  active=int(st.get("active_requests") or 0), waiting=int(st.get("waiting_requests") or 0),
                  loading=int(st.get("models_loading") or 0) + sum(1 for m in models if m.get("is_loading")),
                  total_requests=int(st.get("total_requests") or 0),
                  last_access=max((float(m.get("last_access") or 0) for m in models), default=0.0), pid=pid)


def describe(s: Sample, slack_gb: float) -> str:
    models = ", ".join(f"{k} {v:.2f}" for k, v in s.loaded.items()) or "none"
    return (f"footprint {s.footprint_gb:.2f} GiB vs loaded models {s.models_gb:.2f} GiB ({models}) + slack {slack_gb:.1f}: "
            f"excess {max(0.0, s.excess_gb(slack_gb)):.2f} GiB")


def restart(guard: Guard, why: str) -> bool:
    """kickstart -k oMLX under the heavy-job lease, after checking once more that it is still idle. False when the
    lease is held (a heavy job is running: try again on the next check) or oMLX got busy meanwhile."""
    from .jobs import Busy, lease
    s = take_sample()   # checked just before the lease, so a called-off restart leaves no brain.jobs row
    if s is None or not guard.idle(s, time.time()) or s.excess_gb(guard.slack_gb) <= 0:
        log.info("omlx_guard: restart called off, oMLX is busy, down or no longer over")
        return False
    try:
        with lease(JOB, wait_s=0, pressure=False, who="omlx_guard"):
            log.warning("omlx_guard: restarting oMLX (pid %s): %s", s.pid, why)
            r = subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/{LABEL}"],
                               capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                raise RuntimeError(f"launchctl kickstart exited {r.returncode}: {r.stderr.strip()[:200]}")
            return True
    except Busy as e:
        log.info("omlx_guard: restart deferred: %s", e)
        return False


def check_once(guard: Guard) -> str:
    s = take_sample()
    if s is None:
        return "down"
    verdict = guard.step(s, time.time())
    if verdict in ("suspect", "cooldown", "restart"):
        log.info("omlx_guard: %s (strike %d/%d): %s", verdict, guard.strikes, guard.strikes_needed, describe(s, guard.slack_gb))
    if verdict == "restart":
        if restart(guard, describe(s, guard.slack_gb)):
            guard.restarted(time.time())
            return "restarted"
    return verdict


async def run_forever(stop: asyncio.Event) -> None:
    """Gateway background task (started in server.lifespan)."""
    cfg = settings()
    guard = Guard(idle_s=cfg["idle_s"], slack_gb=cfg["slack_gb"], strikes_needed=cfg["strikes"], cooldown_s=cfg["cooldown_s"])
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=cfg["check_s"])
            break
        except asyncio.TimeoutError:
            pass
        if not cfg.get("enabled", True):
            continue
        try:
            await asyncio.to_thread(check_once, guard)
        except Exception as e:
            log.warning("omlx_guard check failed: %s", e)


def doctor_row() -> list[tuple[str, str, str]]:
    """`brain doctor`: oMLX's footprint against its loaded models now, and the last restart the guard made."""
    from .doctor import OK, WARN
    cfg = settings()
    try:
        s = take_sample()
        last = None
        try:
            from .db import connect
            with connect() as conn:
                last = conn.execute(f"SELECT started_at, outcome FROM brain.jobs WHERE job='{JOB}' ORDER BY id DESC LIMIT 1").fetchone()
        except Exception:
            pass
        tail = f"; last restart {last[0]:%m-%d %H:%M} ({(last[1] or 'running')[:40]})" if last else "; no restarts yet"
        if not cfg.get("enabled", True):
            tail += "; DISABLED in config/models.json"
        if s is None:
            return [("omlx-guard", WARN, "oMLX not answering" + tail)]
        over = s.excess_gb(cfg["slack_gb"]) > 0
        note = describe(s, cfg["slack_gb"]) + (" (the guard restarts it once idle)" if over else "") + tail
        return [("omlx-guard", WARN if over else OK, note)]
    except Exception as e:
        return [("omlx-guard", WARN, f"cannot check: {e}")]
