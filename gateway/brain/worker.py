"""Background worker inside the gateway: turns events into derived state. Deterministic, no LLM.

  evidence.use  -> Hebbian co-activation between symbols Claude actually read/edited together in a
                   session window (brain.learning.reinforce); watermark in brain.kv.
  memory.retained -> applies_to edges from the memory to code it mentions (paths, symbol names).
Runs every POLL seconds and on NOTIFY brain_events; every handler is isolated and fail-soft."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import defaultdict

from .db import connect
from .learning import reinforce

log = logging.getLogger("brain.worker")
POLL = 30.0
EDIT_W, READ_W = 1.0, 0.7
WINDOW = 40  # last N uses per session form one co-activation window


def _kv_get(conn, k: str, default):
    row = conn.execute("SELECT v FROM brain.kv WHERE k=%s", (k,)).fetchone()
    return row[0] if row else default


def _kv_set(conn, k: str, v) -> None:
    conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, %s::jsonb) ON CONFLICT (k) DO UPDATE SET v=EXCLUDED.v, updated_at=now()",
                 (k, json.dumps(v)))


def _symbols_for_use(conn, repo: str, path: str, start: int | None, end: int | None) -> list[tuple[str, str]]:
    """Symbols a read/edit touched: overlapping functions/methods/classes, else the module chunk key."""
    if start and end:
        rows = conn.execute(
            """SELECT key, path, start_line, end_line FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND path=%s
                 AND kind IN ('function','method','class') AND start_line <= %s AND end_line >= %s
               ORDER BY start_line""", (repo, path, end, start)).fetchall()
        covered = [r for r in rows if start <= r[2] and r[3] <= end]
        if covered:  # the range spans whole symbols: credit the outermost ones it covers (a class read whole)
            outer = [r for r in covered if not any(o is not r and o[2] <= r[2] and r[3] <= o[3] for o in covered)]
            return [(r[0], r[1]) for r in outer[:3]]
        containing = [r for r in rows if r[2] <= start and end <= r[3]]
        if containing:  # a narrow range inside a symbol: credit the innermost one
            r = min(containing, key=lambda r: r[3] - r[2])
            return [(r[0], r[1])]
        if rows:
            return [(r[0], r[1]) for r in rows[:3]]
    return [(f"file:{path}", path)]


def process_evidence(conn) -> int:
    last = _kv_get(conn, "worker.evidence_use.last_id", 0)
    rows = conn.execute(
        "SELECT id, session_id, item_id, action, path, start_line, end_line FROM brain.evidence_use WHERE id > %s ORDER BY id LIMIT 2000",
        (last,)).fetchall()
    if not rows:
        return 0
    by_session: dict[tuple[str, str], list] = defaultdict(list)
    for r in rows:
        if r[2]:  # item_id holds the repo slug for hook-recorded uses
            by_session[(r[1] or "", r[2])].append(r)
    pairs = 0
    for (session, repo), uses in by_session.items():
        # include recent prior uses in the same session so windows span worker batches
        prior = conn.execute(
            "SELECT id, session_id, item_id, action, path, start_line, end_line FROM brain.evidence_use "
            "WHERE session_id=%s AND item_id=%s AND id <= %s ORDER BY id DESC LIMIT %s", (session, repo, last, WINDOW)).fetchall()
        window = list(reversed(prior)) + uses
        for i in range(0, len(window), WINDOW):
            acts: dict[str, tuple[float, str]] = {}
            for _id, _s, _r, action, path, start, end in window[max(0, i - WINDOW // 2): i + WINDOW]:
                w = EDIT_W if action == "edit" else READ_W
                for key, p in _symbols_for_use(conn, repo, path, start, end):
                    if acts.get(key, (0.0, ""))[0] < w:
                        acts[key] = (w, p)
            if len(acts) >= 2:
                pairs += reinforce(conn, repo, acts)
    _kv_set(conn, "worker.evidence_use.last_id", rows[-1][0])
    conn.commit()
    return pairs


PATHISH = re.compile(r"[\w./-]+\.(py|ts|tsx|js|go|rs|c|h|cpp|java|rb|toml|yaml|yml|json|md)\b")
IDENTISH = re.compile(r"`([A-Za-z_][\w.]*)`|\b([A-Z][a-z0-9]+[A-Z]\w*|[a-z]+_[a-z0-9_]+)\b")


def link_memory_to_code(conn, document_id: str) -> int:
    row = conn.execute("SELECT repo, content FROM brain.memory_docs WHERE document_id=%s", (document_id,)).fetchone()
    if not row or not row[0]:
        return 0
    repo, content = row
    targets: set[str] = set()
    for m in PATHISH.finditer(content):
        p = m.group(0).lstrip("./")
        if conn.execute("SELECT 1 FROM code.files WHERE repo=%s AND valid_to IS NULL AND (path=%s OR path LIKE %s)",
                        (repo, p, f"%/{p}")).fetchone():
            targets.add(f"file:{p}")
    for m in IDENTISH.finditer(content):
        ident = next(g for g in m.groups() if g)
        for (key,) in conn.execute(
                "SELECT key FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND (qualname=%s OR name=%s) AND kind <> 'variable' LIMIT 3",
                (repo, ident, ident.split(".")[-1])).fetchall():
            targets.add(key)
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO code.edges (repo, src, dst, kind, weight) VALUES (%s,%s,%s,'applies_to',1.0) ON CONFLICT DO NOTHING",
                        [(repo, f"mem:{document_id}", t) for t in targets])
    return len(targets)


def retain_session(payload: dict, repo: str | None, session_id: str | None) -> bool:
    """Condense the ended session's conversation and retain it as a provisional observation; Hindsight's
    extractor turns it into facts/decisions. Skips trivial sessions. Quarantined when the session read untrusted
    content: the live taint rows plus a scan of the transcript, which also holds reads the hooks missed (made
    before brain's hooks existed, while the gateway was down, or under an earlier session id). Raises if
    Hindsight is unavailable (the event is retried)."""
    import asyncio as _aio
    from .memory import Memory
    from .taint import transcript_taint
    from .transcript import condense
    path = payload.get("transcript_path") or ""
    text = condense(path, 7000)
    if len(text) < 400:
        return False
    scanned = transcript_taint(path)

    async def go():
        m = Memory()
        try:
            if not await m.healthy():
                raise RuntimeError("hindsight unavailable")
            taint = sorted(set(await m.taint_of(session_id)) | set(scanned))
            return await m.retain("Session summary (conversation only):\n" + text, kind="observation",
                                  scope="repo" if repo else "global", repo=repo, source="hook:session-end",
                                  session_id=session_id, context="session-end", taint=taint)
        finally:
            await m.close()
    res = _aio.run(go())
    return bool(res.get("stored"))


def retain_backfill(item: dict, repo: str | None) -> bool:
    """Retain one backfilled item (ADR decision, repo rules, profile, past session) as a provisional memory.
    ADRs whose status says superseded/deprecated/rejected are stored as 'superseded' (kept, ranked low)."""
    import asyncio as _aio
    from .memory import Memory

    from .redact import redact

    async def go():
        m = Memory()
        try:
            if not await m.healthy():
                raise RuntimeError("hindsight unavailable")
            # the profile is re-derived on every bootstrap, and an edited ADR is re-queued by the nightly sync:
            # identical -> nothing to do; changed -> the new one supersedes the old (otherwise each re-run would
            # stack another live copy)
            prior: list[str] = []
            if item["source"] == "backfill:profile" or item["source"].startswith("backfill:adr:"):
                with connect() as conn:
                    rows = conn.execute("SELECT document_id, content FROM brain.memory_docs WHERE repo IS NOT DISTINCT FROM %s "
                                        "AND source=%s AND status IN ('provisional','approved')", (repo, item["source"][:120])).fetchall()
                if any(c == redact(item["content"])[0] for _, c in rows):
                    return {"stored": True, "skipped": "unchanged"}
                prior = [d for d, _ in rows]
            res = await m.retain(item["content"], kind=item["kind"], scope="repo" if repo else "global", repo=repo,
                                 source=item["source"][:120], context=item["source"].split(":")[1] if ":" in item["source"] else None,
                                 timestamp=item.get("timestamp"), initial_status="superseded" if item.get("superseded") else None,
                                 taint=item.get("taint"))
            if prior and res.get("stored") and res.get("document_id"):
                await m.supersede(prior, res["document_id"], by="bootstrap")
            return res
        finally:
            await m.close()
    return bool(_aio.run(go()).get("stored"))


HEAVY_EVENTS = {"session.ended", "backfill.retain", "docs.summarize", "memory.supersede_check"}
MAX_ATTEMPTS = {"session.ended": 40, "backfill.retain": 40}  # ~20 min of retries at the 30 s poll (Hindsight may be restarting)


def process_events(conn) -> int:
    rows = conn.execute(
        "SELECT id, kind, payload FROM brain.events WHERE status='pending' ORDER BY id LIMIT 200 FOR UPDATE SKIP LOCKED").fetchall()
    done = 0
    calm: bool | None = None   # LLM extraction (Hindsight) only under normal memory pressure; else the events wait
    for eid, kind, payload in rows:
        if kind in HEAVY_EVENTS:
            if calm is None:
                from .jobs import pressure_ok
                calm = pressure_ok()
            if not calm:
                continue
        try:
            if kind == "memory.retained":
                link_memory_to_code(conn, payload.get("document_id"))
            elif kind == "backfill.retain":
                row = conn.execute("SELECT scope FROM brain.events WHERE id=%s", (eid,)).fetchone()
                retain_backfill(payload, row[0])
            elif kind == "memory.supersede_check":
                from .supersede import check
                check(payload["new"], payload.get("old") or [])
            elif kind == "docs.summarize":
                from .docs.summarize import summarise_doc
                summarise_doc(int(payload["doc_id"]))
            elif kind == "session.ended":
                row = conn.execute("SELECT scope, session_id FROM brain.events WHERE id=%s", (eid,)).fetchone()
                retain_session(payload, row[0], row[1])
            conn.execute("UPDATE brain.events SET status='done', attempts=attempts+1 WHERE id=%s", (eid,))
            done += 1
        except Exception as e:
            conn.rollback()
            limit = MAX_ATTEMPTS.get(kind, 4)
            conn.execute("UPDATE brain.events SET attempts=attempts+1, error=%s, status=CASE WHEN attempts >= %s THEN 'failed' ELSE 'pending' END WHERE id=%s",
                         (str(e)[:500], limit, eid))
    conn.commit()
    return done


def tick() -> dict:
    out = {}
    with connect() as conn:
        for name, fn in (("evidence_pairs", process_evidence), ("events", process_events)):
            try:
                out[name] = fn(conn)
            except Exception as e:
                conn.rollback()
                log.warning("worker %s failed: %s", name, e)
    return out


async def run_forever(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            res = await asyncio.to_thread(tick)
            if any(res.values()):
                log.info("worker: %s", res)
        except Exception as e:
            log.warning("worker tick failed: %s", e)
        try:
            await asyncio.wait_for(stop.wait(), timeout=POLL)
        except asyncio.TimeoutError:
            pass
