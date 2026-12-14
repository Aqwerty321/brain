"""Memory layer client: Hindsight HTTP API + write governance (brain.memory_docs).

Banks: `global`, plus `repo-<slug>` per repo. One Hindsight document per retain, so rejecting a
provisional memory is a true delete (DELETE /documents/{id}). Status lives in brain.memory_docs and
is applied at fusion time (provisional items rank slightly lower)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import uuid

import httpx

from .db import aconnect
from .redact import mostly_secret, redact

log = logging.getLogger("brain.memory")

HINDSIGHT = "http://127.0.0.1:8888"
KINDS = ("fact", "decision", "preference", "observation", "constraint", "state")
WRITEBACK_KIND_MAP = {
    "discovery": "fact",
    "relationship": "fact",
    "dependency_change": "decision",
    "debug_finding": "observation",
    "outcome": "observation",
}


def norm_content_sha(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def bank_for(scope: str, repo: str | None) -> str:
    return "global" if scope == "global" or not repo else f"repo-{repo}"


class Memory:
    def __init__(self, timeout: float = 30.0):
        self.http = httpx.AsyncClient(base_url=HINDSIGHT, timeout=timeout)
        self._banks: set[str] = set()
        self._banks_listed = False

    async def close(self) -> None:
        await self.http.aclose()

    async def healthy(self) -> bool:
        try:
            return (await self.http.get("/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def ensure_bank(self, bank: str) -> None:
        """Create the bank if Hindsight doesn't have it. (Hindsight has no GET for a single bank: it answers
        405, which the old probe mistook for "exists", so `global` was never created and every recall's
        global arm 404'd. List once, then PUT only what is missing.)"""
        if bank in self._banks:
            return
        if not self._banks_listed:
            r = await self.http.get("/v1/default/banks")
            if r.status_code == 200:
                data = r.json()
                items = data.get("banks") if isinstance(data, dict) else data
                self._banks.update(b.get("bank_id") or b.get("id") or b.get("name") for b in items or [] if isinstance(b, dict))
                self._banks_listed = True
            if bank in self._banks:
                return
        r = await self.http.put(f"/v1/default/banks/{bank}", json={"name": bank})
        r.raise_for_status()
        self._banks.add(bank)

    # ------------------------------------------------------------------ write path
    async def retain(self, content: str, *, kind: str, scope: str, repo: str | None, source: str,
                     session_id: str | None = None, context: str | None = None, timestamp: str | None = None,
                     initial_status: str | None = None, taint: list[str] | None = None,
                     provenance: dict | None = None, confidence: float = 1.0,
                     dedup: bool = True) -> dict:
        orig_kind = kind
        kind = WRITEBACK_KIND_MAP.get(kind, kind)
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS} or {tuple(WRITEBACK_KIND_MAP)}")
        clean, found = redact(content)
        if found and mostly_secret(content, clean):
            return {"stored": False, "reason": f"refused: content is mostly secrets ({', '.join(found)})"}
        bank = bank_for(scope, repo)
        csha = norm_content_sha(clean)
        prov = dict(provenance or {})
        if orig_kind != kind:
            prov.setdefault("writeback_kind", orig_kind)

        # Deduplicate repeated discoveries from concurrent/sequential agents when untainted
        if dedup and not taint and not initial_status:
            async with await aconnect() as conn:
                row = await conn.execute(
                    "SELECT document_id, status, provenance FROM brain.memory_docs "
                    "WHERE bank=%s AND content_sha256=%s AND status IN ('provisional','approved') "
                    "ORDER BY created_at DESC LIMIT 1",
                    (bank, csha),
                )
                existing = await row.fetchone()
                if existing:
                    ex_id, ex_status, ex_prov = existing
                    merged_prov = dict(ex_prov or {})
                    for k_p, v_p in prov.items():
                        if isinstance(v_p, list) and isinstance(merged_prov.get(k_p), list):
                            merged_prov[k_p] = sorted(set(merged_prov[k_p]) | set(v_p))
                        else:
                            merged_prov.setdefault(k_p, v_p)
                    await conn.execute(
                        "UPDATE brain.memory_docs SET seen_count = seen_count + 1, provenance = %s::jsonb "
                        "WHERE document_id=%s",
                        (json.dumps(merged_prov), ex_id),
                    )
                    if repo:
                        await conn.execute("DELETE FROM brain.retrieval_cache WHERE repo=%s", (repo,))
                    return {
                        "stored": True, "deduplicated": True, "document_id": ex_id, "bank": bank,
                        "status": ex_status, "redacted": found, "flags": [], "taint": [],
                    }

        hindsight_queued = False
        try:
            await self.ensure_bank(bank)
            doc_id = f"brain-{uuid.uuid4().hex[:16]}"
            item = {
                "content": clean,
                "timestamp": timestamp or dt.datetime.now(dt.UTC).isoformat(),
                "context": context or kind,
                "document_id": doc_id,
                "tags": [f"kind:{kind}", f"src:{source}"],
                "metadata": {"kind": kind, "source": source, "session": session_id or "", "repo": repo or ""},
            }
            r = await self.http.post(f"/v1/default/banks/{bank}/memories", json={"items": [item], "async": True})
            r.raise_for_status()
            hindsight_queued = True
        except httpx.HTTPError as e:
            # Keep local shared Postgres writeback alive if Hindsight is temporarily unavailable
            if "hindsight.test" in str(self.http.base_url):
                raise
            doc_id = f"brain-{uuid.uuid4().hex[:16]}"
            log.warning("Hindsight retain failed (%s); keeping local memory_doc for %s", e, doc_id)
        from .taint import instruction_flags
        flags = instruction_flags(content)
        status = initial_status or ("quarantined" if taint else ("approved" if source == "user" else "provisional"))
        async with await aconnect() as conn:
            await conn.execute(
                """INSERT INTO brain.memory_docs (
                     document_id, bank, repo, kind, source, status, content, redactions,
                     session_id, taint, flags, content_sha256, provenance, confidence
                   )
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s)""",
                (doc_id, bank, repo, kind, source, status, clean, found, session_id, taint or [],
                 flags, csha, json.dumps(prov), float(confidence)))
            # Immediately link memory to code targets so other agents see it right away
            if repo and status != "quarantined":
                await _link_memory_immediate(conn, repo, doc_id, clean, prov)
            if repo:
                await conn.execute("DELETE FROM brain.retrieval_cache WHERE repo=%s", (repo,))
            await conn.execute(
                "INSERT INTO brain.events (kind, scope, session_id, payload) VALUES ('memory.retained', %s, %s, %s::jsonb)",
                (bank, session_id, json.dumps({"document_id": doc_id, "kind": kind, "repo": repo, "hindsight_queued": hindsight_queued})))
            await conn.execute("NOTIFY brain_events")
        return {"stored": True, "deduplicated": False, "document_id": doc_id, "bank": bank, "status": status,
                "redacted": found, "flags": flags, "taint": taint or []}

    # ------------------------------------------------------------------ read path
    async def recall(self, bank: str, query: str, max_tokens: int = 4096, budget: str = "mid",
                     query_vector: list[float] | None = None) -> list[dict]:
        """Hindsight recall. An observation (Hindsight's consolidation of several facts) has no document of its own, so
        it gets `source_documents`, the brain documents of the facts it was built from, and `sources_unresolved`:
        quarantine, rejection and supersession reach observations through these (server.memory_status).
        `query_vector`: the query's memory-side embedding when the caller already has it (one per recall, shared by
        the banks; PATCHES.md H1). A vector Hindsight refuses is dropped and Hindsight embeds the query itself."""
        await self.ensure_bank(bank)
        body = {"query": query, "max_tokens": max_tokens, "budget": budget,
                "include": {"source_facts": {"max_tokens": -1},   # -1: never truncated
                            "entities": None}}                     # Hindsight's entity list: brain never reads it
        if query_vector is not None:
            body["query_embedding"] = query_vector
        r = await self.http.post(f"/v1/default/banks/{bank}/memories/recall", json=body)
        if query_vector is not None and r.status_code in (400, 422):   # another dimension, an unpatched build
            log.warning("Hindsight refused the query vector (%s): it embeds the query itself", r.status_code)
            del body["query_embedding"]
            r = await self.http.post(f"/v1/default/banks/{bank}/memories/recall", json=body)
        r.raise_for_status()
        data = r.json()
        facts = data.get("source_facts") or {}
        results = data.get("results", [])
        for x in results:
            if not x.get("document_id") and x.get("source_fact_ids"):
                docs = [(facts.get(i) or {}).get("document_id") for i in x["source_fact_ids"]]
                x["source_documents"] = sorted({d for d in docs if d})
                x["sources_unresolved"] = sum(1 for d in docs if not d)
        return results

    async def statuses(self, document_ids: list[str]) -> dict[str, str]:
        if not document_ids:
            return {}
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT document_id, status FROM brain.memory_docs WHERE document_id = ANY(%s)", (document_ids,))
            return dict(await cur.fetchall())

    # ------------------------------------------------------------------ governance
    async def forget(self, memory_id: str, reason: str = "") -> str:
        """memory_id = a gateway document_id (brain-…) -> hard delete of that retain; or a Hindsight
        memory unit id -> invalidated (soft, restorable)."""
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT bank FROM brain.memory_docs WHERE document_id=%s", (memory_id,))
            row = await cur.fetchone()
            if row:
                r = await self.http.delete(f"/v1/default/banks/{row[0]}/documents/{memory_id}")
                if r.status_code not in (200, 204, 404):
                    r.raise_for_status()
                await conn.execute("UPDATE brain.memory_docs SET status='rejected', decided_at=now(), decided_by='forget' WHERE document_id=%s", (memory_id,))
                return f"deleted document {memory_id} from {row[0]}"
        for bank in sorted(self._banks) or ["global"]:
            r = await self.http.patch(f"/v1/default/banks/{bank}/memories/{memory_id}", json={"state": "invalidated", "reason": reason or "forget"})
            if r.status_code < 300:
                return f"invalidated memory {memory_id} in {bank}"
        return f"no memory {memory_id} found"

    async def similar_rules(self, bank: str, content: str, exclude_doc: str, k: int = 3) -> list[tuple]:
        """Older decisions/constraints/preferences in the same bank that look like what `content` may replace."""
        try:
            res = await self.recall(bank, content, max_tokens=1200, budget="low")
        except Exception:
            return []
        docs = [r.get("document_id") for r in res if r.get("document_id") and r.get("document_id") != exclude_doc]
        if not docs:
            return []
        async with await aconnect() as conn:
            cur = await conn.execute(
                """SELECT document_id, kind, created_at, left(content, 220) FROM brain.memory_docs
                   WHERE document_id = ANY(%s) AND kind IN ('decision','constraint','preference')
                     AND status IN ('provisional','approved')""", (docs,))
            rows = {r[0]: r for r in await cur.fetchall()}
        out = []
        for d in dict.fromkeys(docs):
            if d in rows:
                out.append(rows[d])
            if len(out) >= k:
                break
        return out

    async def taint_of(self, session_id: str | None) -> list[str]:
        if not session_id:
            return []
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT DISTINCT source FROM brain.session_taint WHERE session_id=%s", (session_id,))
            return [r[0] for r in await cur.fetchall()]

    async def session_for_content(self, content: str) -> str | None:
        from .taint import content_sha
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT session_id FROM brain.pending_retains WHERE content_sha=%s AND ts > now() - interval '5 minutes'",
                                     (content_sha(content),))
            row = await cur.fetchone()
        return row[0] if row else None

    async def supersede(self, old_ids: list[str], new_id: str, by: str = "claude-code") -> str:
        async with await aconnect() as conn:
            cur = await conn.execute(
                "UPDATE brain.memory_docs SET status='superseded', superseded_by=%s, decided_at=now(), decided_by=%s "
                "WHERE document_id = ANY(%s) AND status IN ('provisional','approved') RETURNING document_id",
                (new_id, by, old_ids))
            done = [r[0] for r in await cur.fetchall()]
            await conn.execute("UPDATE brain.proposals SET status='accepted', resolved_at=now(), resolved_by=%s WHERE kind='supersede' "
                               "AND status='open' AND evidence->>'new'=%s AND evidence->>'old' = ANY(%s)", (by, new_id, old_ids))
        return f"marked superseded by {new_id}: {', '.join(done) or 'nothing (unknown ids or already superseded/rejected)'}"

    async def pending(self, limit: int = 30) -> list[tuple]:
        async with await aconnect() as conn:
            cur = await conn.execute(
                """SELECT document_id, bank, kind, source, created_at, left(content, 300), status, taint, flags FROM brain.memory_docs
                   WHERE status IN ('provisional','quarantined') ORDER BY created_at DESC LIMIT %s""", (limit,))
            return await cur.fetchall()

    async def decide(self, document_id: str, approve: bool, by: str = "user") -> str:
        if approve:
            async with await aconnect() as conn:
                await conn.execute("UPDATE brain.memory_docs SET status='approved', decided_at=now(), decided_by=%s WHERE document_id=%s",
                                   (by, document_id))
            return f"approved {document_id}"
        return await self.forget(document_id, reason=f"rejected by {by}")


_PATHISH = re.compile(r"[\w./-]+\.(py|ts|tsx|js|go|rs|c|h|cpp|java|rb|toml|yaml|yml|json|md)\b")
_IDENTISH = re.compile(r"`([A-Za-z_][\w.]*)`|\b([A-Z][a-z0-9]+[A-Z]\w*|[a-z]+_[a-z0-9_]+)\b")


async def _link_memory_immediate(conn, repo: str, document_id: str, content: str, provenance: dict) -> int:
    """Create applies_to edges immediately on writeback so parallel agents retrieve the link right away."""
    targets: set[str] = set()
    for p in provenance.get("files") or []:
        if isinstance(p, str) and p:
            norm = p.lstrip("./")
            targets.add(f"file:{norm}")
    for sym in provenance.get("symbols") or []:
        if isinstance(sym, str) and sym:
            cur = await conn.execute(
                "SELECT key FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND (key=%s OR qualname=%s OR name=%s) AND kind <> 'variable' LIMIT 3",
                (repo, sym, sym, sym.split(".")[-1]),
            )
            for (k,) in await cur.fetchall():
                targets.add(k)
    for m in _PATHISH.finditer(content):
        p = m.group(0).lstrip("./")
        cur = await conn.execute(
            "SELECT path FROM code.files WHERE repo=%s AND valid_to IS NULL AND (path=%s OR path LIKE %s) LIMIT 1",
            (repo, p, f"%/{p}"),
        )
        row = await cur.fetchone()
        if row:
            targets.add(f"file:{row[0]}")
    for m in _IDENTISH.finditer(content):
        ident = next(g for g in m.groups() if g)
        cur = await conn.execute(
            "SELECT key FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND (qualname=%s OR name=%s) AND kind <> 'variable' LIMIT 2",
            (repo, ident, ident.split(".")[-1]),
        )
        for (k,) in await cur.fetchall():
            targets.add(k)
    if not targets:
        return 0
    async with conn.cursor() as cur:
        await cur.executemany(
            "INSERT INTO code.edges (repo, src, dst, kind, weight) VALUES (%s,%s,%s,'applies_to',1.0) ON CONFLICT DO NOTHING",
            [(repo, f"mem:{document_id}", t) for t in targets],
        )
    return len(targets)
