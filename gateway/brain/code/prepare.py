"""High-level WAKE -> PREFLIGHT -> SYNCHRONIZE -> RETRIEVE -> COVERAGE -> WRITEBACK engine.

Powers the model-agnostic MCP surface (`brain_prepare`, `brain_writeback`, `brain_status`,
`brain_graph_query`) shared across Claude Code, Codex, and any MCP client.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

from ..db import aconnect, connect
from .search import CodeContext, TEST_PATH, identifiers
from .sync import PreflightReport, asynchronize, preflight, resolve_repository

CACHE_TTL_SECONDS = 300
BUNDLE_WINDOW = "10 minutes"
_PATH_TOKEN_RE = re.compile(r"\b[\w./-]+\.(?:py|pyi|ts|tsx|js|jsx|go|rs|c|h|cc|cpp|hpp|java|rb|sql|sh|toml|yaml|yml|json|md)\b")


def _norm_query(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _cache_key(repo: str, generation: int, scope: str, task_context: str, token_budget: int) -> str:
    raw = f"{repo}|{generation}|{scope}|{_norm_query(task_context)}|{token_budget}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _session_key(client: str | None, session_id: str | None, agent_id: str | None) -> tuple[str, str, str, str]:
    c = (client or "mcp").strip() or "mcp"
    s = (session_id or "shared").strip() or "shared"
    a = (agent_id or "").strip()
    return f"{c}:{s}:{a}", c, s, a


async def _touch_agent_session(skey: str, client: str, sid: str, aid: str, repo: str | None, generation: int) -> set[str]:
    async with await aconnect() as conn:
        cur = await conn.execute("SELECT seen_facts FROM brain.agent_sessions WHERE session_key=%s", (skey,))
        row = await cur.fetchone()
        seen = set(row[0] or []) if row else set()
        await conn.execute(
            """INSERT INTO brain.agent_sessions (session_key, client, session_id, agent_id, repo, last_generation, preflight_count)
               VALUES (%s,%s,%s,%s,%s,%s,1)
               ON CONFLICT (session_key) DO UPDATE SET
                 repo=COALESCE(EXCLUDED.repo, brain.agent_sessions.repo),
                 last_generation=EXCLUDED.last_generation,
                 preflight_count=brain.agent_sessions.preflight_count + 1,
                 last_seen_at=now()""",
            (skey, client, sid, aid, repo, generation),
        )
    return seen


async def _update_seen_facts(skey: str, new_ids: list[str]) -> None:
    if not new_ids:
        return
    async with await aconnect() as conn:
        cur = await conn.execute("SELECT seen_facts FROM brain.agent_sessions WHERE session_key=%s", (skey,))
        row = await cur.fetchone()
        existing = list(row[0] or []) if row else []
        merged = list(dict.fromkeys(existing + new_ids))[-200:]
        await conn.execute(
            "UPDATE brain.agent_sessions SET seen_facts=%s::jsonb, last_seen_at=now() WHERE session_key=%s",
            (json.dumps(merged), skey),
        )


def _extract_code_packet(slug: str, task_context: str, max_symbols: int = 4) -> dict:
    """Retrieve structured, provenance-tagged code symbols, spans, callers, callees, and tests."""
    cc = CodeContext(slug)
    intent, hits = cc.rank(task_context, k=max_symbols * 2)
    items: list[dict] = []
    seen_keys: set[str] = set()
    matched_paths: set[str] = set()

    with connect() as conn:
        # Also include explicit file paths mentioned in task_context
        for m in _PATH_TOKEN_RE.finditer(task_context):
            p = m.group(0).lstrip("./")
            row = conn.execute(
                "SELECT path, file_kind, indexing_status, extraction_status FROM code.files "
                "WHERE repo=%s AND valid_to IS NULL AND (path=%s OR path LIKE %s) LIMIT 1",
                (slug, p, f"%/{p}"),
            ).fetchone()
            if row:
                matched_paths.add(row[0])

        for idx, h in enumerate(hits):
            if h.key in seen_keys:
                continue
            seen_keys.add(h.key)
            if h.key.startswith("file:"):
                path = h.key[5:]
                matched_paths.add(path)
                row = conn.execute(
                    "SELECT start_line, end_line, left(text, 1200) FROM code.chunks "
                    "WHERE repo=%s AND symbol_key=%s AND valid_to IS NULL ORDER BY start_line LIMIT 1",
                    (slug, h.key),
                ).fetchone()
                if row:
                    items.append({
                        "type": "file", "key": h.key, "path": path, "start_line": row[0], "end_line": row[1],
                        "score": round(h.score, 4), "why": h.why, "status": "fresh",
                        "snippet": "\n".join(row[2].splitlines()[:12]),
                    })
                continue

            row = conn.execute(
                "SELECT key, kind, qualname, path, start_line, end_line, signature, doc, body_sha256 "
                "FROM code.symbols WHERE repo=%s AND key=%s AND valid_to IS NULL",
                (slug, h.key),
            ).fetchone()
            if not row:
                continue
            key, kind, qualname, path, start, end, sig, doc, body_sha = row
            matched_paths.add(path)
            ev = cc.evidence(path, start, end, qualname, body_sha)
            lines = ev.get("lines") or []
            nb = cc.neighbours(conn, key, cap=6)
            snippet_lines = lines[start - 1 : min(end, start - 1 + (12 if len(items) == 0 else 6))] if lines else []
            items.append({
                "type": "symbol",
                "key": key,
                "kind": kind,
                "qualname": qualname,
                "path": path,
                "start_line": start,
                "end_line": end,
                "signature": sig or qualname,
                "doc": (doc or "")[:200],
                "evidence_id": ev.get("evidence_id"),
                "range_sha256": ev.get("range_sha256"),
                "status": ev.get("status", "fresh"),
                "score": round(h.score, 4),
                "why": h.why,
                "callers": [f"{c[0]} ({c[1]}:{c[2]})" for c in nb["callers"][:4]],
                "callees": [c[0] for c in nb["callees"][:4]],
                "tests": sorted({c[1] for c in nb["tests"]})[:4],
                "snippet": "\n".join(f"{start + i:>5}| {ln}" for i, ln in enumerate(snippet_lines)),
                "snippet_line_count": len(snippet_lines),
            })
            if len(items) >= max_symbols:
                break

        # Co-changed files & recent failures related to matched paths
        cochanged: list[str] = []
        if matched_paths:
            cc_rows = conn.execute(
                "SELECT substr(dst, 6), count FROM code.edges WHERE repo=%s AND kind='cochanged' "
                "AND src = ANY(%s) ORDER BY weight DESC, count DESC LIMIT 5",
                (slug, [f"file:{p}" for p in matched_paths]),
            ).fetchall()
            cochanged = [f"{p} ({n}x)" for p, n in cc_rows if p not in matched_paths]

        fail_rows = conn.execute(
            "SELECT command, excerpt, last_seen FROM code.failures WHERE repo=%s "
            "AND last_seen > now() - interval '24 hours' ORDER BY last_seen DESC LIMIT 3",
            (slug,),
        ).fetchall()
        failures = [{"command": r[0][:100], "excerpt": (r[1] or "")[:180], "when": str(r[2])[:16]} for r in fail_rows]

    return {
        "intent": intent,
        "items": items,
        "matched_paths": sorted(matched_paths),
        "cochanged": cochanged,
        "failures": failures,
    }


_MEM_STOP = frozenset("the and for are was were with that this from what which when where how does should can could would into onto about there their them they you your our its has have had not but all any work file code".split())


async def _fetch_memories_and_docs(slug: str | None, scope: str, task_context: str,
                                   matched_keys: list[str], matched_paths: list[str],
                                   memory_client, use_hindsight: bool = True, fetch_docs: bool = True) -> tuple[list[dict], list[dict]]:
    """Fetch governed memories (live Postgres + Hindsight, deduplicated) and matching docs."""
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", task_context) if t.lower() not in _MEM_STOP][:10]
    mems: list[dict] = []
    seen_doc_ids: set[str] = set()

    async with await aconnect() as conn:
        # 1. Memories explicitly linked via applies_to edges to matched code nodes
        edge_targets = list(dict.fromkeys(matched_keys + [f"file:{p}" for p in matched_paths]))
        if slug and edge_targets:
            cur = await conn.execute(
                """SELECT DISTINCT m.document_id, m.bank, m.kind, m.status, m.content, m.created_at, m.source
                   FROM code.edges e
                   JOIN brain.memory_docs m ON ('mem:' || m.document_id) = e.src
                   WHERE e.repo=%s AND e.kind='applies_to' AND e.dst = ANY(%s)
                     AND m.status IN ('approved','provisional')
                   ORDER BY m.created_at DESC LIMIT 8""",
                (slug, edge_targets),
            )
            for doc_id, bank, kind, status, content, created_at, source in await cur.fetchall():
                seen_doc_ids.add(doc_id)
                mems.append({
                    "id": doc_id, "bank": bank, "kind": kind, "status": status,
                    "text": content, "when": str(created_at)[:10], "source": source, "score": 1.2,
                })

        # 2. Recent / keyword-matching memories in Postgres (immediately visible after writeback!)
        cur = await conn.execute(
            """SELECT document_id, bank, kind, status, content, created_at, source
               FROM brain.memory_docs
               WHERE status IN ('approved','provisional')
                 AND (%s = 'global' AND bank = 'global'
                      OR %s <> 'global' AND (repo = %s OR bank = 'global'))
               ORDER BY (source LIKE 'writeback:%%') DESC, (kind IN ('constraint','decision')) DESC, created_at DESC
               LIMIT 40""",
            (scope, scope, slug),
        )
        for doc_id, bank, kind, status, content, created_at, source in await cur.fetchall():
            if doc_id in seen_doc_ids:
                continue
            low = content.lower()
            overlap = sum(1 for t in terms if t in low)
            is_wb = (source or "").startswith("writeback:")
            if kind == "observation" and overlap < 2 and not is_wb:
                continue
            if overlap == 0 and kind not in ("constraint", "decision") and not is_wb:
                continue
            score = 0.4 + 0.15 * overlap + (0.2 if bank.startswith("repo-") else 0.0) + (0.15 if status == "approved" else 0.0)
            if kind == "observation":
                score -= 0.25
            seen_doc_ids.add(doc_id)
            mems.append({
                "id": doc_id, "bank": bank, "kind": kind, "status": status,
                "text": content, "when": str(created_at)[:10], "source": source, "score": round(score, 3),
            })

    # 3. Also query Hindsight if healthy (graceful fail-open, bounded by System 1 policy)
    if memory_client is not None and use_hindsight:
        try:
            if await memory_client.healthy():
                from . import __name__ as _pkg  # noqa: F401
                from ..server import banks as server_banks
                for b in server_banks(scope, slug):
                    res = await memory_client.recall(b, task_context, max_tokens=1500, budget="low")
                    for i, r in enumerate(res[:8]):
                        did = r.get("document_id") or r.get("id")
                        if did and did in seen_doc_ids:
                            continue
                        if did:
                            seen_doc_ids.add(did)
                        mems.append({
                            "id": did or f"hs-{i}", "bank": b, "kind": r.get("type") or "fact",
                            "status": "approved", "text": r.get("text", ""),
                            "when": (r.get("mentioned_at") or "")[:10], "source": "hindsight",
                            "score": round(0.75 - i * 0.05, 3),
                        })
        except Exception:
            pass

    mems.sort(key=lambda m: -m["score"])

    # 4. Docs nodes
    if not fetch_docs:
        return mems[:8], []
    def _docs():
        from ..docs.store import search_nodes
        with connect() as c2:
            return search_nodes(c2, task_context, slug if scope != "global" else None, 4)

    try:
        drows = await asyncio.to_thread(_docs)
        docs = [{
            "id": f"{r[0]}:{r[1]}", "title": f"{r[2]} > {r[3]}",
            "path": f"{r[5]}:{r[6]}-{r[7]}", "lead": (r[4] or "")[:180],
        } for r in drows]
    except Exception:
        docs = []

    return mems[:8], docs[:4]


def evaluate_coverage(slug: str | None, pf: PreflightReport | None, task_context: str,
                      code_packet: dict, memories: list[dict], docs: list[dict]) -> dict:
    """Evaluate Repository Coverage and Task Coverage independently."""
    # 1. Repository coverage
    if not slug or pf is None or not pf.registered:
        repo_cov = {
            "status": "unindexed" if slug else "global_only",
            "coverage_ratio": 0.0,
            "generation": 0,
            "inventoried": 0,
            "represented": 0,
            "partial": 0,
            "failed": 0,
            "excluded": 0,
        }
    else:
        cov = pf.coverage
        if pf.needs_sync:
            r_status = "stale"
        elif cov.failed > 0 or cov.partial > 0 or cov.coverage_ratio < 0.99:
            r_status = "partial"
        else:
            r_status = "complete"
        repo_cov = {
            "status": r_status,
            "coverage_ratio": cov.coverage_ratio,
            "generation": pf.active_generation,
            "inventoried": cov.total_inventoried,
            "represented": cov.represented,
            "partial": cov.partial,
            "failed": cov.failed,
            "excluded": cov.excluded,
        }

    # 2. Task coverage
    missing_gaps: list[str] = []
    covered_aspects: list[str] = []
    items = code_packet.get("items") or []
    fresh_items = [it for it in items if it.get("status") == "fresh"]
    stale_items = [it for it in items if it.get("status") not in ("fresh", None)]
    for st_it in stale_items:
        missing_gaps.append(f"stale_span:{st_it.get('path')}:{st_it.get('start_line')}-{st_it.get('end_line')}")

    # Check explicit file paths mentioned in task_context
    mentioned_files = sorted({m.group(0).lstrip("./") for m in _PATH_TOKEN_RE.finditer(task_context)})
    matched_paths = set(code_packet.get("matched_paths") or [])
    if slug and mentioned_files:
        with connect() as conn:
            for mp in mentioned_files:
                row = conn.execute(
                    "SELECT path, indexing_status FROM code.files WHERE repo=%s AND valid_to IS NULL AND (path=%s OR path LIKE %s) LIMIT 1",
                    (slug, mp, f"%/{mp}"),
                ).fetchone()
                if not row:
                    excl = conn.execute(
                        "SELECT reason FROM code.manifest_exclusions WHERE repo=%s AND (path=%s OR path LIKE %s) LIMIT 1",
                        (slug, mp, f"%/{mp}"),
                    ).fetchone()
                    missing_gaps.append(f"excluded:{mp} ({excl[0]})" if excl else f"missing_file:{mp}")
                elif row[1] in ("failed", "partial"):
                    missing_gaps.append(f"failed_index:{row[0]} ({row[1]})")
                else:
                    covered_aspects.append(f"file:{row[0]}")

    # Check explicit identifiers mentioned in task_context
    req_idents = identifiers(task_context)[:4]
    found_idents = set()
    for it in fresh_items:
        qname = (it.get("qualname") or "").lower()
        for req in req_idents:
            rl = req.lower()
            if rl == qname or qname.endswith("." + rl) or rl in qname:
                found_idents.add(req)
    missing_idents = [req for req in req_idents if req not in found_idents]

    if fresh_items:
        covered_aspects.append(f"{len(fresh_items)}_fresh_code_spans")
    if memories:
        covered_aspects.append(f"{len(memories)}_memories")
    if docs:
        covered_aspects.append(f"{len(docs)}_doc_sections")

    # Compute verdict & confidence
    if not slug:
        verdict = "sufficient" if (memories or docs) else "insufficient"
        conf = 0.8 if (memories or docs) else 0.1
    elif missing_gaps:
        verdict = "partial" if (fresh_items or memories or docs) else "insufficient"
        conf = 0.55 if verdict == "partial" else 0.2
    elif req_idents and not found_idents and not fresh_items:
        verdict = "insufficient"
        conf = 0.15
        missing_gaps.extend(f"missing_symbol:{mi}" for mi in missing_idents)
    elif req_idents and missing_idents and len(fresh_items) == 0:
        verdict = "partial"
        conf = 0.5
        missing_gaps.extend(f"missing_symbol:{mi}" for mi in missing_idents)
    elif fresh_items or memories or docs:
        verdict = "sufficient"
        conf = 0.92 if (fresh_items and not missing_idents) else 0.8
    else:
        verdict = "insufficient"
        conf = 0.1
        missing_gaps.append("no_relevant_graph_hits")

    return {
        "repository_coverage": repo_cov,
        "task_coverage": {
            "verdict": verdict,
            "confidence": round(conf, 2),
            "covered": covered_aspects,
            "missing_gaps": missing_gaps,
        },
    }


def _render_prepared_packet(
    repo: str | None,
    pf: PreflightReport | None,
    sync_note: str,
    cache_hit: bool,
    code_packet: dict,
    memories: list[dict],
    docs: list[dict],
    coverage: dict,
    seen_evidence: dict[str, int],
    seen_facts: set[str],
    token_budget: int,
) -> tuple[str, list[tuple[str, int]], list[str]]:
    """Render compact, token-budgeted, deduplicated context packet. Returns (text, new_evidence, new_fact_ids)."""
    budget_chars = max(800, min(token_budget, 8000)) * 4
    repo_cov = coverage["repository_coverage"]
    task_cov = coverage["task_coverage"]

    lines: list[str] = []
    gen = pf.active_generation if pf else 0
    pf_ms = pf.latency_ms if pf else 0.0
    lines.append(
        f"brain_prepare repo={repo or 'global'} gen={gen} preflight={pf_ms:.1f}ms "
        f"sync={sync_note} cache={'hit' if cache_hit else 'miss'} "
        f"repo_cov={repo_cov['status']}({repo_cov['represented']}/{repo_cov['inventoried']}) "
        f"task_cov={task_cov['verdict']}({task_cov['confidence']})"
    )

    new_ev: list[tuple[str, int]] = []
    new_facts: list[str] = []

    # 1. Governing constraints, decisions, discoveries, & recent failures
    if memories:
        mem_lines: list[str] = []
        skipped_seen = 0
        for m in memories[:5]:
            mid = m["id"]
            if mid in seen_facts:
                skipped_seen += 1
            else:
                txt = re.sub(r"\s+", " ", m["text"]).strip()
                if len(txt) > 180:
                    txt = txt[:179] + "…"
                mem_lines.append(f"  - [{m['kind']} {m['status']} id:{mid[:12]}] {txt}")
                new_facts.append(mid)
        if mem_lines or skipped_seen:
            lines.append("Knowledge & Constraints:")
            lines.extend(mem_lines)
            if skipped_seen:
                lines.append(f"  (+{skipped_seen} previously delivered constraints/facts still in context)")

    if code_packet.get("failures"):
        lines.append("Recent Failures:")
        for fl in code_packet["failures"][:2]:
            lines.append(f"  - {fl['when']} `{fl['command']}` -> {fl['excerpt']}")

    # 2. Code Graph Hits
    items = code_packet.get("items") or []
    if items:
        lines.append(f"GraphKV Matches (intent={code_packet.get('intent', 'search')}):")
        for idx, it in enumerate(items, start=1):
            if it["type"] == "file":
                lines.append(f"  [{idx}] file {it['path']}:{it['start_line']}-{it['end_line']} [{it['status']}]")
                if idx <= 2 and it.get("snippet"):
                    lines.append("    " + "\n    ".join(it["snippet"].splitlines()[:6]))
                continue
            evid = it.get("evidence_id")
            hdr = (
                f"  [{idx}] {it['kind']} {it['qualname']}  {it['path']}:{it['start_line']}-{it['end_line']}  "
                f"ev:{evid or '-'} {it['status']} (why:{','.join(it.get('why') or [])})"
            )
            lines.append(hdr)
            if it.get("signature"):
                lines.append(f"    sig: {it['signature'][:200]}")
            if it.get("callers"):
                lines.append("    callers: " + " · ".join(it["callers"]))
            if it.get("callees"):
                lines.append("    calls: " + " · ".join(it["callees"]))
            if it.get("tests"):
                lines.append("    tests: " + " · ".join(it["tests"]))
            nlines = it.get("snippet_line_count", 0)
            if evid and seen_evidence.get(evid, 0) >= nlines and nlines > 0:
                lines.append(f"    (lines {it['start_line']}-{it['start_line'] + nlines - 1} unchanged in context, ev:{evid})")
            elif it.get("snippet") and idx <= 2:
                lines.append(it["snippet"])
                if evid and nlines > 0:
                    new_ev.append((evid, nlines))

    if code_packet.get("cochanged"):
        lines.append("Co-changed files: " + ", ".join(code_packet["cochanged"][:4]))

    # 3. Docs
    if docs:
        doc_lines: list[str] = []
        skipped_docs = 0
        for d in docs[:3]:
            did = f"doc:{d['id']}"
            if did in seen_facts:
                skipped_docs += 1
            else:
                doc_lines.append(f"  - doc_read('{d['id']}') {d['title']} ({d['path']}) — {d['lead']}")
                new_facts.append(did)
        if doc_lines or skipped_docs:
            lines.append("Docs:")
            lines.extend(doc_lines)
            if skipped_docs:
                lines.append(f"  (+{skipped_docs} doc ref(s) already in context)")

    # 4. Coverage directive
    if task_cov["verdict"] == "sufficient":
        # "sufficient" = fresh spans for the targets the task names (evaluate_coverage), not proof that everything a
        # change touches was seen: say what it means, so agents read the ranges they edit and skip only what they have
        lines.append("Directive: COVERAGE=SUFFICIENT for the named targets: use these spans instead of opening their files; "
                     "Read only the exact ranges you will edit; brain_writeback new discoveries.")
    elif task_cov["verdict"] == "partial":
        gaps = ", ".join(task_cov["missing_gaps"][:5]) or "unspecified"
        lines.append(f"Directive: COVERAGE=PARTIAL. Read ONLY missing targets ({gaps}); brain_writeback discoveries.")
    else:
        gaps = ", ".join(task_cov["missing_gaps"][:5]) or "targeted files"
        lines.append(f"Directive: COVERAGE=INSUFFICIENT ({gaps}). Read missing targets and brain_writeback discoveries.")

    text = "\n".join(lines)
    if len(text) > budget_chars:
        # Preserve header and final directive line while trimming body to budget
        directive = lines[-1]
        head = text[: max(200, budget_chars - len(directive) - 40)].rsplit("\n", 1)[0]
        text = f"{head}\n… (truncated to budget)\n{directive}"
    return text, new_ev, new_facts


_PREPARE_FLIGHTS: dict[tuple[int, str], asyncio.Future] = {}


async def _retrieve_and_cache(
    ckey: str, slug: str | None, gen: int, scope: str, task_context: str, pf: PreflightReport | None, memory_client,
    plan=None,
) -> tuple[dict, bool]:
    """Retrieve (code + memories + docs + coverage) with single-flight coalescing on simultaneous cold queries."""
    loop_key = (id(asyncio.get_running_loop()), ckey)
    flight = _PREPARE_FLIGHTS.get(loop_key)
    if flight is not None:
        payload = await flight
        return payload, True

    flight = asyncio.get_running_loop().create_future()
    _PREPARE_FLIGHTS[loop_key] = flight
    try:
        run_code = bool(plan.run_code) if plan is not None else True
        max_sym = int(plan.max_symbols) if (plan is not None and plan.max_symbols > 0) else 4
        run_mem = bool(plan.run_memories) if plan is not None else True
        run_hs = bool(plan.run_hindsight) if plan is not None else True
        run_docs = bool(plan.run_docs) if plan is not None else True

        if slug and pf and pf.registered and run_code:
            code_packet = await asyncio.to_thread(_extract_code_packet, slug, task_context, max_sym)
        else:
            code_packet = {"intent": plan.operation.lower() if plan else "global", "items": [], "matched_paths": [], "cochanged": [], "failures": []}
        matched_keys = [it["key"] for it in code_packet["items"] if it.get("key")]
        if run_mem:
            memories, docs = await _fetch_memories_and_docs(
                slug, scope, task_context, matched_keys, code_packet.get("matched_paths") or [],
                memory_client, use_hindsight=run_hs, fetch_docs=run_docs,
            )
        else:
            memories, docs = [], []
        coverage = await asyncio.to_thread(evaluate_coverage, slug, pf, task_context, code_packet, memories, docs)
        payload = {"code_packet": code_packet, "memories": memories, "docs": docs, "coverage": coverage}
        async with await aconnect() as conn:
            await conn.execute(
                f"""INSERT INTO brain.retrieval_cache (cache_key, repo, generation, kind, summary, hits_count, expires_at)
                    VALUES (%s,%s,%s,'prepare',%s::jsonb,%s, now() + interval '{CACHE_TTL_SECONDS} seconds')
                    ON CONFLICT (cache_key) DO UPDATE SET
                      summary=EXCLUDED.summary, hits_count=EXCLUDED.hits_count, expires_at=EXCLUDED.expires_at""",
                (ckey, slug, gen, json.dumps(payload), len(code_packet["items"]) + len(memories) + len(docs)),
            )
        if not flight.done():
            flight.set_result(payload)
        return payload, False
    except BaseException as exc:
        if not flight.done():
            flight.set_exception(exc)
        raise
    finally:
        _PREPARE_FLIGHTS.pop(loop_key, None)


async def brain_prepare_pipeline(
    task_context: str,
    repository_context: str | None = None,
    header_repo: str | None = None,
    token_budget: int = 2000,
    scope: str = "auto",
    sync_if_stale: bool = True,
    session_id: str | None = None,
    agent_id: str | None = None,
    client: str | None = None,
    memory_client=None,
    conversation_context: str = "",
    use_system1: bool = True,
    system1_engine=None,
) -> dict:
    """Execute WAKE -> SYSTEM1 CLASSIFY -> PREFLIGHT -> SYNCHRONIZE -> BOUNDED RETRIEVE -> COVERAGE -> COMPACT DELIVERY."""
    t0 = time.perf_counter()
    identity = await asyncio.to_thread(resolve_repository, repository_context, header_repo)
    slug = identity.slug if identity else None

    # Stage 1: System 1 intent & bounded GraphKV routing before triggering expensive retrieval
    sys1: dict | None = None
    plan = None
    if use_system1:
        from ..system1.engine import get_engine
        from ..system1.router import guard_plan, validate_graphkv_policy
        eng = system1_engine or get_engine()
        sys1 = await eng.apredict(
            task_context,
            available_context=conversation_context or (f"repo={slug}" if slug else ""),
            task_type="routing",
        )
        plan = guard_plan(validate_graphkv_policy(sys1, slug, task_context, conversation_context=conversation_context), sys1)

    skip_all_retrieval = plan is not None and not (plan.run_code or plan.run_memories or plan.run_docs)

    pf: PreflightReport | None = None
    sync_note = "none"
    sync_ms = 0.0
    sync_rebuilt = False
    joined_inflight = False

    if identity is not None and not skip_all_retrieval:
        if not identity.registered and sync_if_stale and identity.root.is_dir():
            s_res = await asynchronize(identity.slug, identity.root)
            pf = s_res.preflight
            sync_note = f"{s_res.sync_mode}({s_res.latency_ms:.0f}ms)"
            sync_ms = s_res.latency_ms
            sync_rebuilt = s_res.rebuilt
            joined_inflight = s_res.joined_inflight
        else:
            pf = await asyncio.to_thread(preflight, identity.slug, identity.root)
            if pf.needs_sync and sync_if_stale and identity.root.is_dir():
                s_res = await asynchronize(identity.slug, identity.root)
                pf = s_res.preflight
                sync_note = f"{s_res.sync_mode}{'+joined' if s_res.joined_inflight else ''}({s_res.latency_ms:.0f}ms)"
                sync_ms = s_res.latency_ms
                sync_rebuilt = s_res.rebuilt
                joined_inflight = s_res.joined_inflight
                # Incrementally update docs if any markdown changed
                if s_res.rebuilt and s_res.report and s_res.report.files_changed > 0:
                    try:
                        from ..docs.store import index_repo_docs
                        await asyncio.to_thread(index_repo_docs, identity.root, identity.slug)
                    except Exception:
                        pass
    elif identity is not None and identity.registered:
        pf = await asyncio.to_thread(preflight, identity.slug, identity.root)

    gen = pf.active_generation if pf else 0
    if skip_all_retrieval and sys1 is not None:
        cov = evaluate_coverage(
            slug, pf, task_context,
            {"intent": sys1["intent"].lower(), "items": [], "matched_paths": [], "cochanged": [], "failures": []},
            [], [],
        )
        cov["task_coverage"]["verdict"] = "sufficient" if plan.operation in ("NONE", "REUSE_CONTEXT") else cov["task_coverage"]["verdict"]
        cov["task_coverage"]["confidence"] = round(float(sys1.get("confidence", 0.9)), 2)
        esc_note = " ESCALATE=true" if plan.escalate else ""
        text = (
            f"brain_prepare repo={slug or 'global'} gen={gen} preflight={pf.latency_ms if pf else 0.0:.1f}ms "
            f"sync=skipped cache=bypass sys1={sys1['intent']}/{plan.operation}(conf={sys1['confidence']:.2f}{esc_note})\n"
            f"Directive: {plan.operation} ({sys1.get('reason_code', 'SKIP_MEMORY')}). "
            f"{'Proceed directly using existing conversation context / general knowledge without GraphKV or memory reads.' if not plan.escalate else 'Escalate or ask clarification cleanly without unnecessary GraphKV scans.'}"
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "text": text,
            "repo": slug,
            "generation": gen,
            "preflight_ms": pf.latency_ms if pf else 0.0,
            "sync_ms": 0.0,
            "sync_rebuilt": False,
            "joined_inflight": False,
            "retrieval_ms": 0.0,
            "total_ms": total_ms,
            "cache_hit": False,
            "skipped_retrieval": True,
            "coverage": cov,
            "system1": sys1,
            "policy_plan": plan.to_dict(),
        }

    skey, c_name, s_id, a_id = _session_key(client, session_id, agent_id)
    seen_facts = await _touch_agent_session(skey, c_name, s_id, a_id, slug, gen)

    # Read recent evidence bundle for this conversation context
    seen_evidence: dict[str, int] = {}
    if session_id:
        async with await aconnect() as conn:
            cur = await conn.execute(
                f"SELECT evidence_id, lines FROM brain.served_evidence "
                f"WHERE session_id=%s AND agent_id=%s AND ts > now() - interval '{BUNDLE_WINDOW}'",
                (s_id, a_id),
            )
            seen_evidence = dict(await cur.fetchall())

    # Check shared cross-agent retrieval cache (keyed by repo+gen+scope+op+query+budget)
    op_tag = plan.operation if plan else "FULL"
    ckey = _cache_key(f"{slug or 'global'}:{op_tag}", gen, scope, task_context, token_budget)
    cached_payload = None
    async with await aconnect() as conn:
        cur = await conn.execute(
            "SELECT summary FROM brain.retrieval_cache WHERE cache_key=%s AND expires_at > now()",
            (ckey,),
        )
        row = await cur.fetchone()
        if row:
            cached_payload = row[0]
            await conn.execute("UPDATE brain.retrieval_cache SET hit_count = hit_count + 1 WHERE cache_key=%s", (ckey,))

    t_ret = time.perf_counter()
    if cached_payload is not None:
        code_packet = cached_payload["code_packet"]
        memories = cached_payload["memories"]
        docs = cached_payload["docs"]
        coverage = cached_payload["coverage"]
        cache_hit = True
    else:
        payload, cache_hit = await _retrieve_and_cache(ckey, slug, gen, scope, task_context, pf, memory_client, plan=plan)
        code_packet = payload["code_packet"]
        memories = payload["memories"]
        docs = payload["docs"]
        coverage = payload["coverage"]
    retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 2)

    text, new_ev, new_facts = _render_prepared_packet(
        slug, pf, sync_note, cache_hit, code_packet, memories, docs, coverage, seen_evidence, seen_facts, token_budget
    )
    if sys1 is not None and plan is not None:
        sys1_line = f"System1: intent={sys1['intent']} op={plan.operation} conf={sys1['confidence']:.2f} esc={plan.escalate}"
        if plan.override_reason:
            sys1_line += f" policy_override={plan.override_reason}"
        head_nl = text.find("\n")
        text = f"{text[:head_nl]}\n{sys1_line}{text[head_nl:]}" if head_nl != -1 else f"{text}\n{sys1_line}"

    if session_id and new_ev:
        async with await aconnect() as conn:
            for evid, n in new_ev:
                await conn.execute(
                    """INSERT INTO brain.served_evidence (session_id, agent_id, evidence_id, lines)
                       VALUES (%s,%s,%s,%s)
                       ON CONFLICT (session_id, agent_id, evidence_id) DO UPDATE SET
                         lines=GREATEST(brain.served_evidence.lines, EXCLUDED.lines), ts=now()""",
                    (s_id, a_id, evid, n),
                )
    if new_facts:
        await _update_seen_facts(skey, new_facts)

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "text": text,
        "repo": slug,
        "generation": gen,
        "preflight_ms": pf.latency_ms if pf else 0.0,
        "sync_ms": sync_ms,
        "sync_rebuilt": sync_rebuilt,
        "joined_inflight": joined_inflight,
        "retrieval_ms": retrieval_ms,
        "total_ms": total_ms,
        "cache_hit": cache_hit,
        "skipped_retrieval": False,
        "coverage": coverage,
        "system1": sys1,
        "policy_plan": plan.to_dict() if plan else None,
    }


async def brain_writeback_pipeline(
    content: str,
    kind: str = "discovery",
    repository_context: str | None = None,
    header_repo: str | None = None,
    files: list[str] | None = None,
    symbols: list[str] | None = None,
    evidence_ids: list[str] | None = None,
    relationships: list[dict] | None = None,
    scope: str = "auto",
    session_id: str | None = None,
    agent_id: str | None = None,
    client: str | None = None,
    memory_client=None,
) -> dict:
    """Publish durable, source-backed knowledge & relationships to shared Brain immediately."""
    from ..taint import UNBOUND, transcript_for, transcript_taint

    identity = await asyncio.to_thread(resolve_repository, repository_context, header_repo)
    slug = identity.slug if identity else None
    sc = "global" if scope == "global" else ("repo" if slug else "global")

    # Determine session & taint safely across Claude Code, Codex, and MCP clients
    hook_sid = await memory_client.session_for_content(content)
    eff_sid = hook_sid or session_id
    taint: list[str] = []
    if hook_sid:
        taint = await memory_client.taint_of(hook_sid)
        tp = transcript_for(hook_sid)
        if tp:
            taint = sorted(set(taint) | set(await asyncio.to_thread(transcript_taint, tp)))
    elif session_id:
        taint = await memory_client.taint_of(session_id)
        tp = transcript_for(session_id)
        if tp:
            taint = sorted(set(taint) | set(await asyncio.to_thread(transcript_taint, tp)))
    elif not (slug and (files or symbols or evidence_ids)):
        # No session and no local code provenance -> conservative UNBOUND quarantine
        taint = [UNBOUND]

    # Verify local file provenance when provided
    verified_files: list[str] = []
    if slug and identity and files:
        for f in files:
            rel = f.lstrip("./")
            if (identity.root / rel).is_file():
                verified_files.append(rel)

    provenance = {
        "client": client or ("claude-code" if hook_sid else "mcp"),
        "agent_id": agent_id or "",
        "files": verified_files or (files or []),
        "symbols": symbols or [],
        "evidence_ids": evidence_ids or [],
        "generation": identity.active_generation if identity else 0,
    }
    src_label = f"writeback:{provenance['client']}"
    res = await memory_client.retain(
        content, kind=kind, scope=sc, repo=slug, source=src_label,
        session_id=eff_sid, taint=taint, provenance=provenance, dedup=True,
    )

    # Record explicit symbol-to-symbol relationships in GraphKV immediately if provided
    rel_edges = 0
    if slug and relationships and not taint:
        async with await aconnect() as conn:
            for rel in relationships:
                s_key = rel.get("src")
                d_key = rel.get("dst")
                ekind = rel.get("kind") or "references"
                if s_key and d_key and ekind in ("calls", "references", "imports", "implements", "contains", "tests"):
                    await conn.execute(
                        "INSERT INTO code.edges (repo, src, dst, kind, weight) VALUES (%s,%s,%s,%s,1.0) "
                        "ON CONFLICT (repo, src, dst, kind) DO UPDATE SET count = code.edges.count + 1",
                        (slug, s_key, d_key, ekind),
                    )
                    rel_edges += 1
            await conn.execute("DELETE FROM brain.retrieval_cache WHERE repo=%s", (slug,))

    res["relationships_added"] = rel_edges
    res["repo"] = slug
    return res


def brain_status_report(repository_context: str | None = None, header_repo: str | None = None,
                        include_manifest: bool = False) -> dict:
    """Return synchronization status, generation metadata, manifest coverage, and exclusions."""
    identity = resolve_repository(repository_context, header_repo)
    if identity is None:
        with connect() as conn:
            repos = conn.execute(
                "SELECT slug, root, active_generation, sync_status, indexed_at FROM code.repos ORDER BY slug"
            ).fetchall()
        return {
            "repos": [
                {"slug": r[0], "root": r[1], "active_generation": r[2], "sync_status": r[3], "indexed_at": str(r[4])[:19]}
                for r in repos
            ]
        }

    pf = preflight(identity.slug, identity.root)
    out = {
        "repo": identity.slug,
        "root": str(identity.root),
        "repo_identity": identity.repo_identity,
        "registered": pf.registered,
        "healthy": pf.healthy,
        "needs_sync": pf.needs_sync,
        "sync_mode": pf.sync_mode,
        "active_generation": pf.active_generation,
        "schema_version": pf.schema_version,
        "sync_status": pf.sync_status,
        "preflight_ms": pf.latency_ms,
        "reasons": pf.reasons,
        "coverage": pf.coverage.__dict__,
        "dirty": {
            "new": pf.new_files[:20],
            "modified": pf.modified_files[:20],
            "deleted": pf.deleted_files[:20],
            "failed": pf.failed_files[:20],
        },
    }
    if include_manifest:
        with connect() as conn:
            excl = conn.execute(
                "SELECT path, reason, file_kind FROM code.manifest_exclusions WHERE repo=%s ORDER BY path LIMIT 100",
                (identity.slug,),
            ).fetchall()
            gens = conn.execute(
                "SELECT generation, status, files_represented, files_failed, symbols_count, chunks_count, published_at "
                "FROM code.generations WHERE repo=%s ORDER BY generation DESC LIMIT 5",
                (identity.slug,),
            ).fetchall()
        out["exclusions_sample"] = [{"path": r[0], "reason": r[1], "kind": r[2]} for r in excl]
        out["recent_generations"] = [
            {
                "generation": g[0], "status": g[1], "represented": g[2], "failed": g[3],
                "symbols": g[4], "chunks": g[5], "published_at": str(g[6])[:19] if g[6] else None,
            }
            for g in gens
        ]
    return out
