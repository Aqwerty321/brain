"""Static service registry for the local brain stack (all 127.0.0.1)."""
from pathlib import Path

HOME = Path.home()
ROOT = HOME / "brain"
LOGS = HOME / "Library/Logs/brain"

# name -> launchd label, port, health URL (None = TCP only), process match for RSS
SERVICES = {
    "postgres": {"label": "sh.brew.postgresql@18", "port": 5432, "health": None, "proc": "postgres"},
    "omlx":     {"label": "com.brain.omlx", "port": 8000, "health": "http://127.0.0.1:8000/health", "proc": "omlx"},
    "hindsight": {"label": "com.brain.hindsight", "port": 8888, "health": "http://127.0.0.1:8888/health", "proc": "hindsight"},
    "system1":  {"label": "com.brain.system1", "port": 8011, "health": "http://127.0.0.1:8011/health", "proc": "brain.system1.worker"},
    "gateway":  {"label": "com.brain.gateway", "port": 7777, "health": "http://127.0.0.1:7777/health", "proc": "brain.gateway"},
}

BUDGET_STEADY_GB = 12.0  # raised 2026-11-22 by the user ("raise the cap a bit")
BUDGET_PEAK_GB = 18.0  # user: "even 6GB free in total is completely fine at peak" (24 GB machine)
OFFLINE_ENV = ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"]
