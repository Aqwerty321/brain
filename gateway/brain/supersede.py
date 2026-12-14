"""Supersession proposals: when a retained decision / constraint / preference looks like an earlier one, the local LLM
judges whether the new one replaces it; if so, a `supersede` proposal is opened (brain.proposals), listed by
`brain review` and `review()`, and counted in the session brief. Applying it marks the old memory superseded (kept,
ranked far lower) and is reversible. Runs in the worker (event memory.supersede_check, under the memory-pressure
gate), so retain stays fast. A quarantined (untrusted) memory never proposes replacing anything."""
from __future__ import annotations

import json
import logging
import re

import httpx

from .db import connect
from .models import cfg

log = logging.getLogger("brain.supersede")
PROMPT = """Two rules recorded for the same project, OLD first, then NEW (written later).
Does NEW replace OLD, so that OLD should no longer be followed? Answer "yes" only if they are about the same thing and
NEW changes, reverses or narrows what OLD said. Two rules about different things, or NEW merely adding detail that agrees
with OLD, is "no".

OLD ({old_date}): {old}

NEW ({new_date}): {new}

Reply with JSON only: {{"replaces": true or false, "why": "<one short sentence>"}}"""


def judge(old: str, new: str, old_date: str = "", new_date: str = "", use_system1: bool = True) -> tuple[bool, str]:
    if use_system1:
        try:
            from .system1.engine import get_engine
            eng = get_engine()
            if eng.config.get("enabled", True):
                s1 = eng.predict(
                    f"OLD ({old_date}): {old[:1500]}\n\nNEW ({new_date}): {new[:1500]}",
                    task_type="supersede_check",
                )
                if not s1.get("requires_escalation") and not s1.get("fallback_used"):
                    replaces = s1.get("graphkv_operation") == "MEMORY_UPDATE_REQUIRED"
                    return replaces, f"system1 ({s1.get('reason_code')}, conf={s1.get('confidence', 0):.2f})"
        except Exception as e:
            log.debug("system1 supersede pre-check failed, escalating to LLM: %s", e)

    llm = cfg()["extraction_llm"]
    body = {"model": llm["model"], "temperature": 0, "max_tokens": 120,
            "messages": [{"role": "user", "content": PROMPT.format(old=old[:1500], new=new[:1500], old_date=old_date, new_date=new_date)}],
            **llm.get("extra_body", {})}
    r = httpx.post(f"{cfg()['omlx']}/v1/chat/completions", json=body, timeout=180)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return bool(d.get("replaces")), str(d.get("why", ""))[:240]


def check(new_id: str, old_ids: list[str]) -> list[int]:
    """Judge new vs each old memory; open a proposal for each replacement. Returns the proposal ids."""
    with connect() as conn:
        rows = {r[0]: r[1:] for r in conn.execute(
            "SELECT document_id, content, created_at, status, bank FROM brain.memory_docs WHERE document_id = ANY(%s)",
            ([new_id, *old_ids],))}
    if new_id not in rows or rows[new_id][2] in ("quarantined", "rejected"):
        return []
    new_content, new_at, _, bank = rows[new_id]
    opened = []
    for old in old_ids:
        if old not in rows or rows[old][2] not in ("provisional", "approved"):
            continue
        old_content, old_at, _, _ = rows[old]
        replaces, why = judge(old_content, new_content, f"{old_at:%Y-%m-%d}", f"{new_at:%Y-%m-%d}")
        if not replaces:
            continue
        with connect() as conn:
            exists = conn.execute("SELECT 1 FROM brain.proposals WHERE kind='supersede' AND status='open' AND evidence->>'old'=%s "
                                  "AND evidence->>'new'=%s", (old, new_id)).fetchone()
            if exists:
                continue
            pid = conn.execute(
                "INSERT INTO brain.proposals (kind, scope, priority, summary, evidence, suggested, status) "
                "VALUES ('supersede', %s, 2, %s, %s::jsonb, %s::jsonb, 'open') RETURNING id",
                (bank, f"{new_id} replaces {old}: {why}"[:500], json.dumps({"new": new_id, "old": old, "why": why}),
                 json.dumps({"call": f"review(action='supersede', ids=['{old}'], by='{new_id}')"}))).fetchone()[0]
        opened.append(pid)
        log.info("supersede proposal #%s: %s replaces %s", pid, new_id, old)
    return opened


def resolve(proposal_id: int, accept: bool, by: str = "user") -> str:
    with connect() as conn:
        row = conn.execute("SELECT evidence FROM brain.proposals WHERE id=%s AND kind='supersede' AND status='open'",
                           (proposal_id,)).fetchone()
        if not row:
            return f"no open supersede proposal #{proposal_id}"
        ev = row[0]
        if accept:
            conn.execute("UPDATE brain.memory_docs SET status='superseded', superseded_by=%s, decided_at=now(), decided_by=%s "
                         "WHERE document_id=%s AND status IN ('provisional','approved')", (ev["new"], by, ev["old"]))
        conn.execute("UPDATE brain.proposals SET status=%s, resolved_at=now(), resolved_by=%s WHERE id=%s",
                     ("accepted" if accept else "dismissed", by, proposal_id))
    return f"proposal #{proposal_id} {'accepted: ' + ev['old'] + ' superseded by ' + ev['new'] if accept else 'dismissed'}"
