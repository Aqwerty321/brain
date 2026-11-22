"""Measure memory of a process tree: physical footprint (macOS `footprint`, includes Metal/
unified-memory allocations) and a background RSS peak sampler."""
from __future__ import annotations

import re
import subprocess
import threading
import time


def pid_on_port(port: int) -> int | None:
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def tree_pids(root: int) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        p, pp = map(int, line.split())
        kids.setdefault(pp, []).append(p)
    res, stack = [], [root]
    while stack:
        p = stack.pop()
        res.append(p)
        stack.extend(kids.get(p, []))
    return res


def rss_gb(root: int) -> float:
    pids = ",".join(map(str, tree_pids(root)))
    out = subprocess.run(["ps", "-o", "rss=", "-p", pids], capture_output=True, text=True).stdout.split()
    return sum(int(x) for x in out) / 1024 / 1024


def footprint_gb(root: int) -> float:
    total = 0.0
    for pid in tree_pids(root):
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
        m = re.search(r"phys_footprint:\s*([\d.]+)\s*(KB|MB|GB)", out)
        if m:
            total += float(m.group(1)) * {"KB": 1 / 1024 / 1024, "MB": 1 / 1024, "GB": 1.0}[m.group(2)]
    return total


class PeakSampler:
    """with PeakSampler(pid) as s: ...; s.peak_gb"""

    def __init__(self, pid: int, interval: float = 1.0):
        self.pid, self.interval, self.peak_gb = pid, interval, 0.0
        self._stop = threading.Event()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_gb = max(self.peak_gb, footprint_gb(self.pid))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self) -> "PeakSampler":
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()
