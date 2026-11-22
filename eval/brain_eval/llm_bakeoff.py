"""Extraction-LLM bake-off on Hindsight's REAL retain pipeline.

For each candidate LLM: write config/hindsight.override.env (HINDSIGHT_API_LLM_MODEL), restart the
Hindsight LaunchAgent, retain the same sample documents into a fresh bank, poll the async operations
to completion, then record: failed operations, facts extracted, per-document latency, oMLX peak
footprint, schema/parse errors in the Hindsight log, and a knowledge-update check (after retaining an
old and a newer session about the same fact, does recall surface the NEW value?).
Extracted facts are saved for manual quality review.

  ~/brain/.venvs/brain/bin/python -m brain_eval.llm_bakeoff qwen3.5-9b-4bit gemma4-12b-it-qat-4bit qwen3-14b-4bit
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

from brain.docs.store import resolve_doc
from brain.db import connect
from brain.redact import redact
from brain.transcript import condense

from . import omlx
from .bakeoff import LME, RESULTS
from .memprobe import PeakSampler, footprint_gb, pid_on_port

HS = "http://127.0.0.1:8888"
OVERRIDE = Path.home() / "brain/config/hindsight.override.env"
HS_LOG = Path.home() / "Library/Logs/brain/hindsight.err.log"
ERROR_RE = re.compile(r"(validation error|failed to parse|JSONDecodeError|json_repair|retrying|schema|ValidationError|Traceback)", re.I)


def samples() -> tuple[list[dict], list[dict]]:
    docs = []
    for f in sorted(glob.glob(os.path.expanduser("~/.claude/projects/-Users-aadityasoni-stratakinesis/*.jsonl")), key=os.path.getsize)[:3]:
        text, _ = redact(condense(f, 4000))
        docs.append({"id": f"session-{Path(f).stem[:8]}", "kind": "session", "content": "Session summary (conversation only):\n" + text})
    with connect() as conn:
        for name, node_title in (("ADR 0012", "Decision"), ("ADR 0011", "Decision"), ("ADR 0008", "Decision")):
            d = resolve_doc(conn, name, "eval-stratakinesis")
            if not d:
                continue
            row = conn.execute("SELECT text FROM docs.nodes WHERE doc_id=%s AND title ILIKE %s ORDER BY start_line LIMIT 1",
                               (d[0], f"%{node_title}%")).fetchone() or conn.execute(
                "SELECT text FROM docs.nodes WHERE doc_id=%s ORDER BY length(text) DESC LIMIT 1", (d[0],)).fetchone()
            docs.append({"id": f"adr-{name.split()[-1]}", "kind": "adr", "content": f"{d[3]}\n\n{row[0][:3500]}"})
    data = json.loads(LME.read_text())
    ku = [q for q in data if q["question_type"] == "knowledge-update" and len(q["answer_session_ids"]) >= 2][:2]
    checks = []
    for q in ku:
        sess = {sid: (date, s) for sid, date, s in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"])}
        for sid in sorted(q["answer_session_ids"], key=lambda s: sess[s][0]):  # oldest first, like real life
            date, s = sess[sid]
            text = "\n".join(f"{t['role']}: {t['content'][:1200]}" for t in s)[:5000]
            docs.append({"id": f"lme-{sid}", "kind": "conversation", "content": text, "timestamp": date})
        checks.append({"question": q["question"], "answer": q["answer"], "question_date": q["question_date"]})
    return docs, checks


def restart_hindsight(model: str) -> None:
    OVERRIDE.write_text(f"HINDSIGHT_API_LLM_MODEL={model}\n")
    subprocess.run(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brain.hindsight"], check=True)
    for _ in range(120):
        try:
            if httpx.get(f"{HS}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("hindsight did not become healthy")


def answer_hit(answer: str, texts: list[str]) -> bool:
    keys = [k for k in re.findall(r"[A-Za-z0-9:.$%]{2,}", answer.lower()) if k not in {"the", "and", "or", "of", "a"}][:6]
    blob = " ".join(texts).lower()
    return bool(keys) and sum(k in blob for k in keys) >= max(1, len(keys) // 2)


def run(model: str) -> dict:
    docs, checks = samples()
    restart_hindsight(model)
    bank = "bakeoff-" + re.sub(r"[^a-z0-9]+", "-", model.lower())
    c = httpx.Client(base_url=HS, timeout=120)
    c.delete(f"/v1/default/banks/{bank}")  # fresh bank per run (bake-off scratch data only)
    c.put(f"/v1/default/banks/{bank}", json={"name": bank}).raise_for_status()
    log_start = HS_LOG.stat().st_size if HS_LOG.exists() else 0
    pid = pid_on_port(8000)
    t0 = time.perf_counter()
    ops: dict[str, tuple[str, float]] = {}
    with PeakSampler(pid, interval=1.0) as ps:
        for d in docs:
            item = {"content": d["content"], "document_id": d["id"], "context": d["kind"]}
            if d.get("timestamp"):
                item["timestamp"] = d["timestamp"].replace("/", "-").split(" (")[0] + "T12:00:00Z"
            r = c.post(f"/v1/default/banks/{bank}/memories", json={"items": [item], "async": True})
            r.raise_for_status()
            ops[r.json().get("operation_id")] = (d["id"], time.perf_counter())
        status: dict[str, str] = {}
        while len(status) < len(ops) and time.perf_counter() - t0 < 3600:
            for op, (did, _) in ops.items():
                if op in status:
                    continue
                s = c.get(f"/v1/default/banks/{bank}/operations/{op}").json().get("status")
                if s in ("completed", "failed", "cancelled", "not_found"):
                    status[op] = s
            time.sleep(3)
    total_s = time.perf_counter() - t0
    mems = c.get(f"/v1/default/banks/{bank}/memories/list", params={"limit": 500}).json()
    items = mems.get("items") or mems.get("memories") or mems.get("results") or []
    log_tail = HS_LOG.read_text(errors="replace")[log_start:] if HS_LOG.exists() else ""
    errors = [l for l in log_tail.splitlines() if ERROR_RE.search(l)]
    ku = []
    for chk in checks:
        res = c.post(f"/v1/default/banks/{bank}/memories/recall", json={"query": chk["question"], "max_tokens": 1500}).json()
        texts = [x["text"] for x in res.get("results", [])[:5]]
        ku.append({"question": chk["question"], "answer": chk["answer"], "top": texts[:3], "new_answer_in_top5": answer_hit(chk["answer"], texts)})
    out = {"model": model, "docs": len(docs), "ops_completed": sum(s == "completed" for s in status.values()),
           "ops_failed": [ops[o][0] for o, s in status.items() if s != "completed"], "total_s": round(total_s, 1),
           "facts": len(items), "log_error_lines": len(errors), "error_samples": errors[:5],
           "omlx_peak_footprint_gb": round(ps.peak_gb, 2), "knowledge_update": ku,
           "facts_sample": [x.get("text") for x in items[:40]]}
    (RESULTS / f"llm_bakeoff_{bank}.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    results = []
    try:
        for model in sys.argv[1:]:
            omlx.unload_all()
            r = run(model)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ("facts_sample", "error_samples")}, indent=1), flush=True)
    finally:
        OVERRIDE.unlink(missing_ok=True)  # back to the configured model
    print(json.dumps([{k: r[k] for k in ("model", "ops_completed", "ops_failed", "facts", "total_s", "log_error_lines",
                                         "omlx_peak_footprint_gb")} | {"ku_hits": sum(x["new_answer_in_top5"] for x in r["knowledge_update"])}
                      for r in results], indent=1))


if __name__ == "__main__":
    main()
