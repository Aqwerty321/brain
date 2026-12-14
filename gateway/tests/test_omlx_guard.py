"""omlx_guard: restart oMLX only when it is idle and holds far more than its loaded models, twice in a row."""
import contextlib

from brain import omlx_guard
from brain.omlx_guard import Guard, Sample

NOW = 1_800_000_000.0


def sample(fp=12.1, loaded=None, active=0, waiting=0, loading=0, total=100, ago=900.0, pid=4242):
    # the 2026-12-14 incident: 12.1 GiB with only the 4.4 GB embedder loaded
    return Sample(footprint_gb=fp, loaded={"qwen3-embed-4b-8bit": 4.16} if loaded is None else loaded, active=active,
                  waiting=waiting, loading=loading, total_requests=total, last_access=NOW - ago, pid=pid)


def healthy():
    return sample(fp=12.12, loaded={"embed": 4.16, "rerank": 1.24, "qwen3.5-9b-4bit": 6.0})


def test_incident_restarts_on_the_second_idle_check():
    g = Guard()
    assert g.step(sample(), NOW) == "suspect"
    assert g.step(sample(), NOW + 120) == "restart"


def test_excess_is_footprint_minus_models_minus_slack():
    assert round(sample().excess_gb(2.5), 2) == 5.44
    assert healthy().excess_gb(2.5) < 0


def test_healthy_server_never_restarts():
    g = Guard()
    assert [g.step(healthy(), NOW + i * 120) for i in range(5)] == ["ok"] * 5


def test_within_slack_is_ok():
    g = Guard(slack_gb=2.5)
    assert g.step(sample(fp=4.16 + 2.4), NOW) == "ok"
    assert g.step(sample(fp=4.16 + 2.6), NOW + 120) == "suspect"


def test_in_flight_waiting_or_loading_is_busy_and_resets_strikes():
    for busy in (dict(active=1), dict(waiting=2), dict(loading=1)):
        g = Guard()
        assert g.step(sample(), NOW) == "suspect"
        assert g.step(sample(**busy), NOW + 120) == "busy"
        assert g.strikes == 0
        assert g.step(sample(), NOW + 240) == "suspect"


def test_recent_access_is_busy():
    g = Guard(idle_s=300)
    assert g.step(sample(ago=60), NOW) == "busy"
    assert g.step(sample(ago=299), NOW) == "busy"
    assert g.step(sample(ago=301), NOW) == "suspect"


def test_requests_between_checks_are_busy():
    g = Guard()
    assert g.step(sample(total=100), NOW) == "suspect"
    assert g.step(sample(total=101), NOW + 120) == "busy"   # last_access lag cannot hide a request
    assert g.step(sample(total=101), NOW + 240) == "suspect"


def test_counter_reset_by_a_new_process_is_not_activity():
    g = Guard()
    assert g.step(sample(total=500, pid=1), NOW) == "suspect"
    assert g.step(sample(total=3, pid=2), NOW + 120) == "restart"


def test_no_models_loaded_counts_all_memory_as_excess():
    g = Guard()
    assert g.step(sample(fp=7.9, loaded={}), NOW) == "suspect"
    s = Sample(footprint_gb=7.9, loaded={}, last_access=0.0, total_requests=100, pid=4242)
    assert g.step(s, NOW + 120) == "restart"


def test_cooldown_after_a_restart():
    g = Guard(cooldown_s=1800)
    g.step(sample(), NOW)
    assert g.step(sample(), NOW + 120) == "restart"
    g.restarted(NOW + 120)
    assert g.strikes == 0
    g.step(sample(), NOW + 240)
    assert g.step(sample(), NOW + 360) == "cooldown"
    assert g.step(sample(), NOW + 120 + 1801) == "restart"


def test_strikes_setting():
    g = Guard(strikes_needed=3)
    assert [g.step(sample(), NOW + i) for i in range(3)] == ["suspect", "suspect", "restart"]


# --- I/O shell, with oMLX, the lease and launchctl faked ---------------------------------------------------------

class FakeRun:
    def __init__(self, rc=0):
        self.calls, self.rc = [], rc

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        return type("R", (), {"returncode": self.rc, "stderr": "", "stdout": ""})()


def fake_lease(log):
    @contextlib.contextmanager
    def lease(job, wait_s=0.0, pressure_wait_s=600.0, who="gateway", pressure=True):
        log.append((job, wait_s, pressure, who))
        yield 1
    return lease


def test_check_once_kickstarts_under_the_lease(monkeypatch):
    import brain.jobs
    leases, run = [], FakeRun()
    monkeypatch.setattr(omlx_guard, "take_sample", lambda: sample())
    monkeypatch.setattr(omlx_guard.time, "time", lambda: NOW)
    monkeypatch.setattr(omlx_guard.subprocess, "run", run)
    monkeypatch.setattr(brain.jobs, "lease", fake_lease(leases))
    g = Guard()
    assert omlx_guard.check_once(g) == "suspect"
    assert run.calls == []
    assert omlx_guard.check_once(g) == "restarted"
    assert leases == [("omlx-restart", 0, False, "omlx_guard")]   # no pressure wait: the restart relieves pressure
    assert run.calls[0][:3] == ["launchctl", "kickstart", "-k"] and run.calls[0][3].endswith("/com.brain.omlx")
    assert g.last_restart == NOW and g.strikes == 0


def test_restart_deferred_while_a_heavy_job_holds_the_lease(monkeypatch):
    import brain.jobs

    @contextlib.contextmanager
    def busy_lease(*a, **kw):
        raise brain.jobs.Busy("omlx-restart: the lease is held by nightly")
        yield

    run = FakeRun()
    monkeypatch.setattr(omlx_guard, "take_sample", lambda: sample())
    monkeypatch.setattr(omlx_guard.time, "time", lambda: NOW)
    monkeypatch.setattr(omlx_guard.subprocess, "run", run)
    monkeypatch.setattr(brain.jobs, "lease", busy_lease)
    g = Guard()
    omlx_guard.check_once(g)
    assert omlx_guard.check_once(g) == "restart"   # not restarted: try again next check
    assert run.calls == [] and g.last_restart == 0.0
    assert omlx_guard.check_once(g) == "restart"   # strikes kept, so it goes as soon as the lease frees


def test_restart_called_off_when_requests_arrive(monkeypatch):
    import brain.jobs
    leases, run = [], FakeRun()
    samples = iter([sample(), sample(), sample(active=1)])
    monkeypatch.setattr(omlx_guard, "take_sample", lambda: next(samples))
    monkeypatch.setattr(omlx_guard.time, "time", lambda: NOW)
    monkeypatch.setattr(omlx_guard.subprocess, "run", run)
    monkeypatch.setattr(brain.jobs, "lease", fake_lease(leases))
    g = Guard()
    omlx_guard.check_once(g)
    assert omlx_guard.check_once(g) == "restart"
    assert leases == [] and run.calls == []


def test_down_server_is_not_judged(monkeypatch):
    monkeypatch.setattr(omlx_guard, "take_sample", lambda: None)
    assert omlx_guard.check_once(Guard()) == "down"


def test_take_sample_parses_status(monkeypatch):
    import brain.doctor
    status = {"active_requests": 0, "waiting_requests": 1, "models_loading": 0, "total_requests": 42}
    models = {"models": [
        {"id": "embed", "loaded": True, "actual_size": 4 * 2**30, "last_access": NOW - 10, "is_loading": False},
        {"id": "9b", "loaded": False, "actual_size": None, "estimated_size": 6 * 2**30, "last_access": 0.0, "is_loading": True},
        {"id": "rerank", "loaded": True, "actual_size": None, "estimated_size": 2**30, "last_access": NOW - 5},
    ]}
    monkeypatch.setattr(brain.doctor, "launchd_state", lambda label: (True, 77))
    monkeypatch.setattr(brain.doctor, "tree_footprint_gb", lambda pid: 9.5)
    monkeypatch.setattr(omlx_guard, "_get", lambda base, path: status if path == "/api/status" else models)
    s = omlx_guard.take_sample()
    assert s.loaded == {"embed": 4.0, "rerank": 1.0}
    assert (s.footprint_gb, s.waiting, s.loading, s.total_requests, s.pid) == (9.5, 1, 1, 42, 77)
    assert s.last_access == NOW - 5


def test_settings_override(monkeypatch):
    import brain.models
    monkeypatch.setattr(brain.models, "cfg", lambda: {"omlx_guard": {"slack_gb": 3.0}})
    s = omlx_guard.settings()
    assert s["slack_gb"] == 3.0 and s["strikes"] == 2
