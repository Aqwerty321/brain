"""brain-gateway: one MCP server (streamable HTTP, 127.0.0.1:7777/mcp) + hook endpoints.

Tools (small surface): recall, retain, reflect, code_context, doc_tree, doc_read, forget, review.
Hooks: POST /hooks/<event> receives Claude Code's hook JSON (via a tiny curl command hook) and
returns hook output JSON (or plain compaction instructions for pre-compact). Every hook path is
fail-open: errors return an empty 200.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response

from .code.search import CodeContext
from . import economy
from .db import aconnect
from .memory import Memory
from .models import Models
from .taint import UNBOUND, transcript_for, transcript_taint
from .transcript import extract_state, render_state

log = logging.getLogger("brain.gateway")
STATE: dict = {}


# ---------------------------------------------------------------------------- repo / scope resolution
_REPO_CACHE: dict[str, tuple[float, str | None]] = {}


_ROOTS: dict[str, str] = {}


async def _repo_root(slug: str | None) -> str | None:
    if not slug:
        return None
    if slug not in _ROOTS:
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT root FROM code.repos WHERE slug=%s", (slug,))
            row = await cur.fetchone()
        if not row:
            return None
        _ROOTS[slug] = row[0]
    return _ROOTS[slug]


async def repo_for_path(path: str | None) -> str | None:
    """The registered repo for `path`: the path's OWN git toplevel matched exactly (a separate repo nested
    inside a registered one is not attributed to the outer repo); for non-git directories (e.g. an eval
    snapshot), the longest registered root that contains the path. Cached 60 s (runs on every hook)."""
    if not path:
        return None
    hit = _REPO_CACHE.get(path)
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    from .bootstrap import git_root
    root = await asyncio.to_thread(git_root, Path(path))
    async with await aconnect() as conn:
        if root is not None:
            cur = await conn.execute("SELECT slug FROM code.repos WHERE root=%s", (str(root),))
        else:
            cur = await conn.execute(
                "SELECT slug FROM code.repos WHERE %s = root OR %s LIKE root || '/%%' ORDER BY length(root) DESC LIMIT 1",
                (path, path))
        row = await cur.fetchone()
    slug = row[0] if row else None
    _REPO_CACHE[path] = (time.monotonic(), slug)
    return slug


def header_repo(ctx: Context | None) -> str | None:
    try:
        h = ctx.headers if ctx else None
        return (h or {}).get("x-brain-repo") or None
    except Exception:
        return None


def _resolve_repo_slug(repo: str | None, ctx: Context | None) -> str | None:
    raw = repo or header_repo(ctx)
    if not raw:
        return None
    if "/" not in raw and raw not in (".", ".."):
        return raw
    from .code.sync import resolve_repository
    ident = resolve_repository(raw)
    return ident.slug if ident and ident.registered else raw


def banks(scope: str, repo: str | None) -> list[str]:
    if scope == "global" or not repo:
        return ["global"]
    if scope == "repo":
        return [f"repo-{repo}"]
    return [f"repo-{repo}", "global"]  # auto / all


def code_ctx(repo: str) -> CodeContext:
    cache = STATE.setdefault("cc", {})
    if repo not in cache:
        cache[repo] = CodeContext(repo)
    return cache[repo]


# ---------------------------------------------------------------------------- fusion
def _short(t: str, n: int) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[: n - 1] + "…"


# Recall depth presets (EVAL.md "Recall quality" / clean latency, stratakinesis, 27 q):
#   fast      gate 8 x 400 chars   p50 315 ms  p95 326   hit@1 0.70  MRR 0.76
#   balanced  gate 16 x 300        p50 404     p95 459   hit@1 0.82  MRR 0.85
#   deep      gate 40 x 300        p50 592     p95 614   hit@1 0.82  MRR 0.87   (gate 50: same quality, 828 ms)
# No preset meets p50 <= 300 ms with a top-50 rerank, so the default was the user's call (master prompt §3):
# they chose BALANCED on 2026-11-23 (config/brain.json "recall_default"). recall(depth=...) overrides per call.
RECALL_PRESETS = {"fast": ("0.95,6,8", 400), "balanced": ("0.95,12,16", 300), "deep": ("0.95,24,40", 300)}


def recall_cfg(depth: str = "auto") -> dict:
    """Recall ranking knobs, read per call. depth: auto (config/brain.json recall_default, else 'balanced') or a
    preset name. For evals, BRAIN_RECALL_GATE / BRAIN_RECALL_RERANK_CHARS override the auto preset."""
    name = depth if depth in RECALL_PRESETS else _brain_cfg().get("recall_default", "balanced")
    gate_spec, chars = RECALL_PRESETS.get(name, RECALL_PRESETS["fast"])
    if depth not in RECALL_PRESETS:
        gate_spec = os.getenv("BRAIN_RECALL_GATE", gate_spec)
        chars = int(os.getenv("BRAIN_RECALL_RERANK_CHARS", chars))
    g = [float(x) for x in gate_spec.split(",")]
    return {"gate": (g[0], int(g[1]), int(g[2])), "chars": int(chars), "preset": name,
            "passage": os.getenv("BRAIN_RECALL_PASSAGE", "1") == "1",
            "recency": float(os.getenv("BRAIN_RECALL_RECENCY", _brain_cfg().get("recall_recency_beta", 0.0)))}


def recency_factors(whens: list[str | None], beta: float) -> list[float]:
    """Score factors that put the newer of two near-equal memories first: 1 + beta * (r - 0.5), r the memory's date
    rank 0..1 among the distinct dates in the list. Centred, so memories as a whole gain nothing over code and docs.
    Undated memories, and lists with fewer than two dates, are left alone (factor 1)."""
    dated = sorted({w[:19] for w in whens if w})
    if beta <= 0 or len(dated) < 2:
        return [1.0] * len(whens)
    rank = {d: i / (len(dated) - 1) for i, d in enumerate(dated)}
    return [1 + beta * (rank[w[:19]] - 0.5) if w else 1.0 for w in whens]


def memory_status(c: dict, statuses: dict[str, str]) -> str:
    """A recall candidate's governance status. A fact has its own document. An observation (Hindsight's consolidation
    of several facts) has none and takes its sources': quarantined if ANY source is quarantined or rejected (poisoned or
    refused content must not come back through a summary), superseded only when every source is, provisional when a
    live source is unreviewed or a source could not be traced. Code and docs hits are approved."""
    if c.get("doc"):
        return statuses.get(c["doc"], "approved")
    srcs = [statuses.get(d, "approved") for d in c.get("sources") or []]
    if any(s in ("quarantined", "rejected") for s in srcs):
        return "quarantined"
    live = [s for s in srcs if s != "superseded"] + (["provisional"] if c.get("unresolved") else [])
    if srcs and not live:
        return "superseded"
    return "provisional" if "provisional" in live else "approved"


async def memory_query_vector(query: str) -> list[float] | None:
    """The memory arms' query vector, embedded once per recall. Hindsight would embed the same text once per bank, and
    the embedding server runs those one after another (two banks: ~112 ms of a ~216 ms arm stage). It equals
    Hindsight's own vector bit for bit only while config/models.json's `memory_query` instruction, model and dims match
    the Hindsight launch config (tests/test_query_vector.py checks). None (embedder down, a stub, or switched off with
    BRAIN_RECALL_SHARED_VECTOR=0): Hindsight embeds."""
    if os.getenv("BRAIN_RECALL_SHARED_VECTOR", "1") == "0":
        return None
    models = STATE.get("models")
    try:
        return (await models.embed_query(query, "memory_query")).tolist()
    except Exception as e:
        log.warning("memory query embedding failed, Hindsight embeds the query: %s", e)
        return None


async def recall_candidates(query: str, scope: str, repo: str | None, status: dict[str, str] | None = None,
                            memory_only: bool = False) -> list[dict]:
    """Run the memory / code / docs arms in parallel; candidates carry their per-arm rank. An arm that fails is
    recorded in `status` (layer -> reason), so the answer can say a layer is down instead of looking complete."""
    status = {} if status is None else status
    mem: Memory = STATE["memory"]
    cands: list[dict] = []
    vector = asyncio.create_task(memory_query_vector(query))   # one embedding for every bank's arm

    async def mem_arm(bank: str):
        try:
            res = await mem.recall(bank, query, max_tokens=3000, query_vector=await vector)
        except Exception as e:  # memory layer down -> degrade, never fail the call, but say so
            log.warning("recall %s failed: %s", bank, e)
            status[f"memory {bank}"] = f"{type(e).__name__} {str(e)[:60]}".strip()
            return []
        return [{"layer": "memory", "bank": bank, "id": r["id"], "doc": r.get("document_id"), "text": r["text"],
                 "type": r.get("type"), "when": r.get("mentioned_at") or r.get("occurred_start"), "rank": i,
                 "sources": r.get("source_documents") or [], "unresolved": r.get("sources_unresolved", 0)}
                for i, r in enumerate(res[:30])]

    async def code_arm():
        if not repo or scope == "global":
            return []
        try:
            cc = code_ctx(repo)
            # no inner rerank (recall reranks ONCE) and no dense sub-arm: a code vector would be a second embedding
            # (another instruction) on the GPU the memory arms' one is using; code_context remains the full
            # dense+rerank code tool
            intent, hits = await asyncio.to_thread(cc.rank, query, 15, False, False)
        except Exception as e:
            log.warning("code arm failed: %s", e)
            status["code"] = f"{type(e).__name__} {str(e)[:60]}".strip()
            return []
        out = []
        async with await aconnect() as conn:
            for i, h in enumerate(hits):
                if h.key.startswith("file:"):
                    # a file's head chunk (module docstring, imports): brain keeps much of its design rationale there
                    cur = await conn.execute("SELECT path, start_line, end_line, left(text, 4000) FROM code.chunks WHERE repo=%s "
                                             "AND symbol_key=%s AND valid_to IS NULL ORDER BY start_line LIMIT 1", (repo, h.key))
                    row = await cur.fetchone()
                    if row:
                        path, s, e, body = row
                        lead = next((ln.strip(' "#\'') for ln in body.splitlines()[1:] if ln.strip(' "#\'')), "")
                        out.append({"layer": "code", "id": f"{path}:{s}-{e}", "text": f"{path} (module)\n{body}",
                                    "display": f"module {path}:{s}-{e}" + (f" — {_short(lead, 120)}" if lead else ""), "rank": i})
                    continue
                cur = await conn.execute(
                    "SELECT s.qualname, s.kind, s.path, s.start_line, s.end_line, s.signature, s.doc, "
                    "(SELECT left(c.text, 4000) FROM code.chunks c WHERE c.repo=s.repo AND c.symbol_key=s.key AND c.valid_to IS NULL "
                    " ORDER BY c.start_line LIMIT 1) FROM code.symbols s WHERE s.repo=%s AND s.key=%s AND s.valid_to IS NULL",
                    (repo, h.key))
                row = await cur.fetchone()
                if row:
                    q, kind, path, s, e, sig, doc, body = row
                    # the body lets the reranker see the passage that answers the question (best_passage picks it)
                    out.append({"layer": "code", "id": f"{path}:{s}-{e}",
                                "text": f"{path} :: {q}\n{sig or ''}\n{doc or ''}\n{body or ''}",
                                "display": f"{kind} {q}  {path}:{s}-{e}" + (f" — {_short(doc, 120)}" if doc else ""), "rank": i})
        return out

    async def docs_arm():
        from .docs.store import search_nodes
        def run():
            from .db import connect
            with connect() as conn:
                return search_nodes(conn, query, repo if scope != "global" else None, 12)
        try:
            rows = await asyncio.to_thread(run)
        except Exception as e:
            log.warning("docs arm failed: %s", e)
            status["docs"] = f"{type(e).__name__} {str(e)[:60]}".strip()
            return []
        return [{"layer": "docs", "id": f"{r[0]}:{r[1]}", "text": f"{r[2]} › {r[3]}\n{r[9]}",
                 "display": f"{r[2]} › {r[3]}  ({r[5]}:{r[6]}-{r[7]}) doc_read('{r[0]}:{r[1]}')",
                 "lead": r[4] or "",
                 "rank": i} for i, r in enumerate(rows)]

    arms = [mem_arm(b) for b in banks(scope, repo)] + ([] if memory_only else [code_arm(), docs_arm()])
    for res in await asyncio.gather(*arms):
        cands.extend(res)
    return cands


_PSTOP = frozenset("the and for are was were with that this from what which when where how does should can could "
                   "would into onto about there their them they you your our its has have had not but all any".split())


def _pterms(text: str) -> set[str]:
    """Crude stems of content words (for passage selection only)."""
    out = set()
    for t in re.findall(r"[a-z0-9_]{3,}", text.lower()):
        if t in _PSTOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                t = t[: -len(suf)]
                break
        out.add(t)
    return out


def best_passage(text: str, query: str, chars: int) -> str:
    """The `chars`-long window of consecutive sentences sharing the most query terms (the first line, a
    'Doc › Section' title for docs, is always kept). A section's answer is often past its first 400 chars."""
    if len(text) <= chars:
        return text
    head, _, body = text.partition("\n")
    head = head[:120]
    room = max(80, chars - len(head) - 1)
    # a markdown line wrap is not a boundary: re-join wrapped lines, keep bullets/blank lines/headings apart
    body = re.sub(r"\n(?!\s*(?:[-*+]|\d+[.)])\s|\s*\n|\s*#|\s*\|)\s*", " ", body)
    sents = [x for x in re.split(r"(?<=[.!?;:])\s+|\n+", body) if x.strip()]
    q = _pterms(query)
    best, best_score = body[:room], (-1, -1)
    for i in range(len(sents)):
        win, j = "", i
        while j < len(sents) and len(win) + len(sents[j]) + 1 <= room:
            win, j = (win + " " if win else "") + sents[j], j + 1
        win = win or sents[i][:room]
        # most query terms in the window; on a tie, the window that STARTS with the best sentence (the
        # answer first, so a truncated display still shows it)
        score = (len(q & _pterms(win)), len(q & _pterms(sents[i])))
        if score > best_score:
            best, best_score = win, score
    return head + "\n" + best


async def rank_candidates(query: str, cands: list[dict], depth: str = "auto") -> tuple[list[dict], float]:
    """Status prefilter -> RRF across arms (k=60) -> MDEMG sparse gate -> ONE cross-encoder rerank -> score.
    Quarantined/rejected memories, and observations consolidated from them (memory_status), are dropped BEFORE the
    gate so they never take a rerank slot."""
    mem: Memory = STATE["memory"]
    models: Models = STATE["models"]
    cfg = recall_cfg(depth)
    from .code.gate import sparse_gate
    statuses = await mem.statuses(sorted({d for c in cands for d in ([c["doc"]] if c.get("doc") else c.get("sources") or [])}))
    for c in cands:
        c["status"] = memory_status(c, statuses)
    cands = [c for c in cands if c["status"] not in ("quarantined", "rejected")]
    for c in cands:
        c["rrf"] = 1.0 / (60 + c["rank"] + 1)
    ordered = sorted(cands, key=lambda c: -c["rrf"])
    active, _dropped = sparse_gate([(str(i), c["rrf"]) for i, c in enumerate(ordered[: max(40, cfg["gate"][2])])], *cfg["gate"])
    pool = [ordered[int(i)] for i, _ in active]
    texts = [best_passage(c["text"], query, cfg["chars"]) if cfg["passage"] else c["text"][: cfg["chars"]] for c in pool]
    for c, t in zip(pool, texts):
        c["passage"] = t
    t_rr = time.perf_counter()
    try:
        scores = await models.rerank(query, texts)
    except Exception as e:
        log.warning("rerank failed (%s); using RRF order", e)
        scores = [c["rrf"] for c in pool]
    rerank_ms = (time.perf_counter() - t_rr) * 1000
    for c, sc in zip(pool, scores):
        c["score"] = sc * {"provisional": 0.9, "superseded": 0.4}.get(c["status"], 1.0) * (
            1.1 if (c.get("bank", "").startswith("repo-") or c["layer"] in ("code", "docs")) else 1.0)
    if cfg["recency"]:   # newer of two near-equal memories first (config/brain.json recall_recency_beta; EVAL.md)
        mems = [c for c in pool if c["layer"] == "memory"]
        for c, f in zip(mems, recency_factors([c.get("when") for c in mems], cfg["recency"]), strict=True):
            c["score"] *= f
    pool.sort(key=lambda c: -c["score"])
    return pool, rerank_ms


async def fused_recall(query: str, scope: str, repo: str | None, token_budget: int, session_id: str | None = None,
                       depth: str = "auto") -> str:
    t0 = time.perf_counter()
    status: dict[str, str] = {}
    cands = await recall_candidates(query, scope, repo, status)
    arms_ms = (time.perf_counter() - t0) * 1000
    layer_counts = {L: sum(1 for c in cands if c["layer"] == L) for L in ("memory", "code", "docs")}

    def layer(L: str) -> str:   # count, plus any arm of that layer that failed (results are then incomplete)
        down = [f"{k.partition(' ')[2] or L} {v}".strip() for k, v in status.items() if k.partition(" ")[0] == L]
        return f"{L}={layer_counts[L]}" + (f" (DOWN: {'; '.join(down)})" if down else "")
    layers = " ".join(layer(L) for L in layer_counts)
    if not cands:
        return f"recall: nothing found for {query!r} (scope={scope}, repo={repo or '-'}; layers {layers})"
    pool, rerank_ms = await rank_candidates(query, cands, depth)
    lines, used = [], 0
    budget_chars = token_budget * 4
    for c in pool:
        if c["layer"] == "memory":
            when = (c.get("when") or "")[:10]
            flag = {"provisional": " provisional", "superseded": " SUPERSEDED"}.get(c["status"], "")
            line = f"- [mem {c['bank']} {c.get('type') or ''} {when}{flag} {c['score']:.2f} id:{c['id'][:12]}] {_short(c['text'], 400)}"
        else:
            line = f"- [{c['layer']} {c['score']:.2f}] {c['display']}"
            if c["layer"] == "docs":
                # show the passage that matches the query (often the answer), not the section's first lines
                body = best_passage(c["text"], query, 300).partition("\n")[2] or c.get("lead", "")
                if body:
                    line += f" — {_short(body, 260)}"
        if used + len(line) > budget_chars:
            break
        lines.append(line)
        used += len(line)
    ms = (time.perf_counter() - t0) * 1000
    await log_activation("recall", session_id, repo, query, pool[: len(lines)], ms)
    return (f"recall scope={scope} repo={repo or '-'} depth={recall_cfg(depth)['preset']} "
            f"({ms:.0f} ms: arms {arms_ms:.0f}, rerank {rerank_ms:.0f} on {len(pool)}; "
            f"{len(lines)}/{len(cands)} items; layers {layers})\n" + "\n".join(lines))


async def log_activation(tool: str, session_id: str | None, repo: str | None, query: str, items: list[dict], ms: float) -> None:
    try:
        async with await aconnect() as conn:
            await conn.execute(
                "INSERT INTO brain.activations (session_id, tool, repo, query, items, latency_ms) VALUES (%s,%s,%s,%s,%s::jsonb,%s)",
                (session_id, tool, repo, query[:2000],
                 json.dumps([{k: c.get(k) for k in ("layer", "id", "bank", "score")} for c in items]), ms))
    except Exception as e:
        log.debug("activation log failed: %s", e)


# ---------------------------------------------------------------------------- MCP server
@asynccontextmanager
async def lifespan(_server):
    from .jobs import reconcile
    from .migrate import migrate
    from .worker import run_forever
    try:
        applied = await asyncio.to_thread(migrate, False)
        if applied:
            log.info("migrations applied: %s", applied)
    except Exception as e:
        log.warning("migrations failed: %s", e)
    STATE["models"] = Models()
    STATE["memory"] = Memory()
    stop = asyncio.Event()
    task = asyncio.create_task(run_forever(stop))
    from . import omlx_guard
    guard = asyncio.create_task(omlx_guard.run_forever(stop))   # restarts oMLX when it strands memory after an unload

    async def _reconcile():
        try:
            res = await asyncio.to_thread(reconcile)
            if res["interrupted"] or res["refreshed"]:
                log.info("reconciler: %s", res)
        except Exception as e:
            log.warning("reconciler failed: %s", e)
    STATE["reconcile"] = asyncio.create_task(_reconcile())
    try:
        yield {}
    finally:
        stop.set()
        await task
        await guard
        await STATE["models"].close()
        await STATE["memory"].close()


INSTRUCTIONS = """brain: Shared local GraphKV + System 1 decision + memory layer across coding agents (Claude Code, Codex, MCP).
MANDATORY LIFECYCLE (WAKE -> SYSTEM1 CLASSIFY -> PREFLIGHT -> SYNCHRONIZE -> BOUNDED RETRIEVE -> WORK -> WRITEBACK):
- brain_prepare: MANDATORY FIRST CALL before broad repository exploration. Runs System 1 intent/routing
  classification (skipping GraphKV/memory on NO_MEMORY_REQUIRED or sufficient existing context), fast metadata
  preflight, single-flight synchronization if stale, bounded retrieval, and independent coverage determination.
  Trust sufficient GraphKV output; never dump full GraphKV caches; read ONLY missing files when incomplete.
- brain_decide: Direct System 1 decision engine (intent, GraphKV routing op, confidence, escalation check).
- brain_writeback: Publish durable architectural discoveries, constraints, symbol relationships, and
  verified debugging findings immediately to shared Brain (deduplicated & source-backed).
- code_context: Targeted symbol/caller/impact/trace navigation with verified disk-checked spans.
- brain_graph_query / brain_status / brain_sync: Targeted graph traversal, manifest health, sync.
- recall / retain / reflect / doc_tree / doc_read / forget / review: Memory & document tools."""

mcp = MCPServer(name="brain", instructions=INSTRUCTIONS, lifespan=lifespan)


@mcp.tool(structured_output=False)
async def brain_prepare(
    task_context: str,
    repository_context: str | None = None,
    token_budget: int = 2000,
    scope: str = "auto",
    sync_if_stale: bool = True,
    session_id: str | None = None,
    agent_id: str | None = None,
    client: str | None = None,
    conversation_context: str = "",
    ctx: Context = None,
) -> str:
    """Initialize Brain for a task (WAKE -> SYSTEM1 -> PREFLIGHT -> SYNCHRONIZE -> RETRIEVE -> COVERAGE).
    Call this FIRST before reading files manually or running grep loops. Skips GraphKV/memory reads on generic
    NO_MEMORY_REQUIRED queries, else returns compact provenance-backed spans, constraints, and coverage verdict."""
    from .code.prepare import brain_prepare_pipeline
    bound = await _bound("brain_prepare", task_context)
    sid = session_id or (bound[0] if bound else None)
    aid = agent_id or (bound[1] if bound else None)
    res = await brain_prepare_pipeline(
        task_context=task_context,
        repository_context=repository_context,
        header_repo=header_repo(ctx),
        token_budget=token_budget,
        scope=scope,
        sync_if_stale=sync_if_stale,
        session_id=sid,
        agent_id=aid,
        client=client,
        memory_client=STATE.get("memory"),
        conversation_context=conversation_context,
    )
    await log_activation(
        "brain_prepare", sid, res.get("repo"), task_context,
        [{"layer": "prepare", "id": f"gen:{res['generation']}", "score": res["coverage"]["task_coverage"]["confidence"]}],
        res["total_ms"],
    )
    return res["text"]


@mcp.tool(structured_output=False)
async def brain_decide(
    input_text: str,
    available_context: str = "",
    task_type: str = "routing",
    available_actions: list[str] | None = None,
    ctx: Context = None,
) -> str:
    """Run Brain's local System 1 decision model for intent classification, bounded GraphKV routing,
    memory necessity check, calibrated confidence estimation, and escalation judgment."""
    from .system1.engine import get_engine
    res = await get_engine().apredict(
        input_text=input_text,
        available_context=available_context,
        task_type=task_type,
        available_actions=available_actions,
    )
    return json.dumps(res, indent=1)


@mcp.tool(structured_output=False)
async def brain_writeback(
    content: str,
    kind: str = "discovery",
    repository_context: str | None = None,
    files: list[str] | None = None,
    symbols: list[str] | None = None,
    evidence_ids: list[str] | None = None,
    relationships: list[dict] | None = None,
    scope: str = "auto",
    session_id: str | None = None,
    agent_id: str | None = None,
    client: str | None = None,
    ctx: Context = None,
) -> str:
    """Publish durable, source-backed knowledge back to shared Brain so all agents retrieve it immediately.
    kind: discovery | relationship | constraint | decision | dependency_change | debug_finding | outcome | fact | preference.
    relationships (optional): list of {"src": key, "dst": key, "kind": "calls|references|imports|implements"}."""
    from .code.prepare import brain_writeback_pipeline
    res = await brain_writeback_pipeline(
        content=content,
        kind=kind,
        repository_context=repository_context,
        header_repo=header_repo(ctx),
        files=files,
        symbols=symbols,
        evidence_ids=evidence_ids,
        relationships=relationships,
        scope=scope,
        session_id=session_id,
        agent_id=agent_id,
        client=client,
        memory_client=STATE["memory"],
    )
    if not res.get("stored"):
        return f"not stored: {res.get('reason')}"
    dedup = " (deduplicated existing knowledge)" if res.get("deduplicated") else ""
    rel = f", {res['relationships_added']} graph edge(s)" if res.get("relationships_added") else ""
    out = f"stored {res['document_id']} in {res['bank']} as {res['status']}{dedup}{rel}"
    if res.get("taint"):
        out += f"\nQuarantined ({', '.join(res['taint'])}): review via `brain review`."
    return out


@mcp.tool(structured_output=False)
async def brain_status(repository_context: str | None = None, include_manifest: bool = False,
                       ctx: Context = None) -> str:
    """Inspect repository synchronization health, active GraphKV generation, manifest coverage, and exclusions."""
    from .code.prepare import brain_status_report
    rep = await asyncio.to_thread(brain_status_report, repository_context, header_repo(ctx), include_manifest)
    return json.dumps(rep, indent=1, default=str)


@mcp.tool(structured_output=False)
async def brain_sync(repository_context: str | None = None, force: bool = False,
                     include_embeddings: bool = False, ctx: Context = None) -> str:
    """Run metadata preflight and single-flight synchronization for a repository."""
    from .code.sync import asynchronize, resolve_repository
    ident = await asyncio.to_thread(resolve_repository, repository_context, header_repo(ctx))
    if not ident:
        return "brain_sync: no repository found in scope"
    res = await asynchronize(ident.slug, ident.root, force=force, include_embeddings=include_embeddings)
    return json.dumps({
        "repo": res.repo,
        "generation": res.generation,
        "sync_mode": res.sync_mode,
        "rebuilt": res.rebuilt,
        "joined_inflight": res.joined_inflight,
        "latency_ms": res.latency_ms,
        "coverage": res.preflight.coverage.__dict__,
    }, indent=1)


@mcp.tool(structured_output=False)
async def brain_graph_query(query: str, repository_context: str | None = None,
                            token_budget: int = 1500, ctx: Context = None) -> str:
    """Targeted GraphKV query: exact symbol lookup, callers/callees, impact analysis, file outline, subclasses, or search."""
    slug = _resolve_repo_slug(repository_context, ctx)
    if not slug:
        return "brain_graph_query: no repository in scope (pass repository_context=<slug_or_path>)."
    return await code_context(query_or_symbol=query, repo=slug, token_budget=token_budget, ctx=ctx)


@mcp.tool(structured_output=False)
async def recall(query: str, scope: str = "auto", token_budget: int = 1500, repo: str | None = None,
                 depth: str = "auto", ctx: Context = None) -> str:
    """Retrieve relevant memories (decisions, constraints, preferences, facts), code and docs for a query.
    scope: auto (repo + global when in a repo) | repo | global. repo: the repo slug from the session-start
    brief (defaults to the X-Brain-Repo header). token_budget caps the answer size.
    depth: auto (the configured default) | fast (rerank 8 candidates) | balanced (16) | deep (40, ~0.3 s more
    than fast): use deep before a risky or wide-reaching change, when missing a rule or decision is costly."""
    repo = _resolve_repo_slug(repo, ctx)
    bound = await _bound("recall", query)
    return await fused_recall(query, scope, repo, max(200, min(token_budget, 6000)), session_id=bound[0] if bound else None,
                              depth=depth if depth in RECALL_PRESETS else "auto")


@mcp.tool(structured_output=False)
async def retain(content: str, kind: str = "fact", scope: str = "auto", source: str = "claude-code",
                 repo: str | None = None, ctx: Context = None) -> str:
    """Store a memory. kind: fact | decision | preference | observation | constraint.
    scope: auto (this repo if in one, else global) | repo | global. repo: slug from the session-start brief.
    Secrets are redacted or refused."""
    repo = _resolve_repo_slug(repo, ctx)
    sc = "global" if scope == "global" else ("repo" if repo else "global")
    mem: Memory = STATE["memory"]
    session_id = await mem.session_for_content(content)   # bound by the PreToolUse hook (tamper-proof)
    if session_id:
        taint = await mem.taint_of(session_id)
        path = transcript_for(session_id)
        if path:   # the transcript also holds reads the live hooks missed (see taint.transcript_taint)
            taint = sorted(set(taint) | set(await asyncio.to_thread(transcript_taint, path)))
    else:
        taint = [UNBOUND]   # no PreToolUse binding (a script calling the tool, or the hook failed): provenance unknown
    res = await mem.retain(content, kind=kind, scope=sc, repo=repo, source=source if source in ("claude-code", "user") else "claude-code",
                           session_id=session_id, taint=taint)
    if not res.get("stored"):
        return f"not stored: {res.get('reason')}"
    note = f" (redacted: {', '.join(res['redacted'])})" if res.get("redacted") else ""
    out = f"stored {res['document_id']} in {res['bank']} as {res['status']}{note}"
    if res.get("taint"):
        why = ("brain could not tie this call to a session (its PreToolUse hook didn't record it), so its provenance is "
               "unknown" if res["taint"] == [UNBOUND] else f"this session read untrusted content ({', '.join(res['taint'])})")
        out += (f"\nQuarantined: {why}. The memory stays out of recall and briefs until the user approves it (`brain review`).")
    if res.get("flags"):
        out += "\nFlagged for review: the text looks like instructions to an agent."
    if kind in ("decision", "constraint", "preference"):
        sims = await STATE["memory"].similar_rules(res["bank"], content, res["document_id"])
        if sims and res.get("status") != "quarantined":   # the local LLM judges replacement in the background
            async with await aconnect() as conn:
                await conn.execute("INSERT INTO brain.events (kind, payload) VALUES ('memory.supersede_check', %s::jsonb)",
                                   (json.dumps({"new": res["document_id"], "old": [d for d, *_ in sims]}),))
                await conn.execute("NOTIFY brain_events")
        if sims:
            out += ("\nSimilar earlier rules. If the new one replaces any, call "
                    f"review(action='supersede', ids=[...], by='{res['document_id']}'):\n"
                    + "\n".join(f"  {d} [{k} {str(ts)[:10]}] {_short(c, 200)}" for d, k, ts, c in sims))
    return out


REFLECT_PROMPT = """You answer from a developer's saved memories: decisions, constraints, preferences and facts from
past work. Use only the memories below. When two disagree, prefer the newer one and say the older was replaced. If they
do not answer the question, say what is missing. Cite memory ids like [id:abc123] after each claim. Be brief.

Question: {question}

Memories (most relevant first; date, then status if not approved):
{memories}"""
REFLECT_MEMORIES = 12


@mcp.tool(structured_output=False)
async def reflect(question: str, scope: str = "auto", repo: str | None = None, ctx: Context = None) -> str:
    """Synthesized answer over the scoped memories (slower; uses the local LLM)."""
    # Built on recall's governed ranking, not Hindsight's own reflect: that one reads the whole bank, so quarantined
    # and rejected memories (and observations consolidated from them) would reach the model.
    repo = repo or header_repo(ctx)
    status: dict[str, str] = {}
    cands = await recall_candidates(question, scope, repo, status, memory_only=True)
    down = "".join(f" (DOWN: {k.partition(' ')[2]} {v})" for k, v in status.items())
    if not cands:
        return f"reflect: no memories found for {question!r} (scope={scope}, repo={repo or '-'}){down}"
    pool, _ = await rank_candidates(question, cands)
    mems = pool[:REFLECT_MEMORIES]
    lines = "\n".join(
        f"- [id:{c['id'][:12]} {(c.get('when') or '')[:10]}{'' if c['status'] == 'approved' else ' ' + c['status']}] "
        f"{_short(c['text'], 500)}" for c in mems)
    try:
        answer = await STATE["models"].chat(REFLECT_PROMPT.format(question=question, memories=lines), max_tokens=700)
    except Exception as e:
        return f"reflect: the local LLM is unavailable ({type(e).__name__}); the memories it would use:{down}\n{lines}"
    return f"reflect over {', '.join(banks(scope, repo))}: {len(mems)} memories{down}\n{answer}\n\nmemories used:\n{lines}"


@mcp.tool(structured_output=False)
async def code_context(query_or_symbol: str, repo: str | None = None, token_budget: int = 1500, ctx: Context = None) -> str:
    """Navigate code in an indexed repo: a symbol (`Class.method`), "what calls X", a stack trace or
    file:line, or a natural-language question. Returns definitions with signature/doc, callers, tests,
    callees and verified line spans (evidence id + fresh/stale against the file on disk)."""
    repo = _resolve_repo_slug(repo, ctx)
    if not repo:
        return "code_context: no repo in scope (call with repo=<slug>, or run `brain add-repo` in the project)."
    try:
        cc = code_ctx(repo)
    except ValueError as e:
        return str(e)
    bound, seen = await _evidence_bundle(query_or_symbol)
    t0 = time.perf_counter()
    # Ensure stale graphs are synchronized before retrieval via fast metadata preflight + single-flight sync
    from .code.sync import asynchronize, preflight
    pf = await asyncio.to_thread(preflight, cc.slug, cc.root)
    if pf.needs_sync:
        s_res = await asynchronize(cc.slug, cc.root)
        cc.active_generation = s_res.generation
    else:
        cc.active_generation = pf.active_generation
    text = await asyncio.to_thread(cc.query, query_or_symbol, max(800, min(token_budget, 8000)) * 4, 8, seen)
    items = [{"layer": "code", "id": f"{m.group(1)}:{m.group(2)}-{m.group(3)}"} for m in SPAN_LINE.finditer(text)]
    reused = [int(b) - int(a) + 1 for a, b in BUNDLE_REF.findall(text)]
    if reused:   # the evidence bundle's effect, measured: bodies not resent and their lines
        items.append({"layer": "bundle", "id": f"reused:{len(reused)}:{sum(reused)}"})
    await log_activation("code_context", bound[0] if bound else None, repo, query_or_symbol, items,
                         (time.perf_counter() - t0) * 1000)
    if bound and seen["new"]:
        async with await aconnect() as conn:
            for evid, n in seen["new"].items():
                await conn.execute(
                    "INSERT INTO brain.served_evidence (session_id, agent_id, evidence_id, lines) VALUES (%s,%s,%s,%s) "
                    "ON CONFLICT (session_id, agent_id, evidence_id) DO UPDATE SET lines=GREATEST(served_evidence.lines, "
                    "EXCLUDED.lines), ts=now()", (*bound, evid, n))
    return text


BUNDLE_REF = re.compile(r"\(lines (\d+)-(\d+) were shown in this conversation minutes ago")
SPAN_LINE = re.compile(r"^\[\d+\] \w+ \S+\s+(\S+?):(\d+)-(\d+)", re.M)   # "[1] function name  path:12-30 ..."
BUNDLE_WINDOW = "10 minutes"   # only recent serves count: Claude Code may clear old tool results without a hook


def _call_sha(tool: str, text: str) -> str:
    from .taint import content_sha
    return content_sha(f"{tool}\0{text}")


async def _bound(tool: str, text: str) -> tuple[str, str] | None:
    """(session, agent) the PreToolUse hook bound this call to in the last 2 minutes, else None (scripts, evals)."""
    try:
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT session_id, agent_id FROM brain.call_bindings WHERE sha=%s "
                                     "AND ts > now() - interval '2 minutes'", (_call_sha(tool, text),))
            row = await cur.fetchone()
        return (row[0], row[1]) if row else None
    except Exception as e:
        log.debug("binding lookup: %s", e)
        return None


async def _evidence_bundle(query: str) -> tuple[tuple[str, str] | None, dict | None]:
    """((session, agent), {"old": recently served bodies, "new": {}}) for a call its PreToolUse hook bound to a
    conversation context; (None, None) otherwise (scripts, evals, a hook that didn't run): then everything is sent."""
    bound = await _bound("code_context", query)
    if not bound:
        return None, None
    try:
        async with await aconnect() as conn:
            cur = await conn.execute("SELECT evidence_id, lines FROM brain.served_evidence WHERE session_id=%s AND agent_id=%s "
                                     f"AND ts > now() - interval '{BUNDLE_WINDOW}'", bound)
            return bound, {"old": dict(await cur.fetchall()), "new": {}}
    except Exception as e:
        log.debug("evidence bundle: %s", e)
        return None, None


@mcp.tool(structured_output=False)
async def doc_tree(doc_id: str, ctx: Context = None) -> str:
    """Table-of-contents tree of an indexed document: node ids, line ranges, one-line summaries.
    doc_id: numeric id, repo-relative path (docs/adr/0012-x.md), or a title fragment ("ADR 0012").
    Walk it, then doc_read('<doc>:<node_id>') the sections you need."""
    from .docs.store import render_tree
    return await asyncio.to_thread(render_tree, doc_id, header_repo(ctx))


@mcp.tool(structured_output=False)
async def doc_read(node_id: str, ctx: Context = None) -> str:
    """Full text of one document section: node_id as '<doc_id>:<node_id>' from doc_tree (e.g. '12:0003')."""
    from .docs.store import read_node
    return await asyncio.to_thread(read_node, node_id, header_repo(ctx))


@mcp.tool(structured_output=False)
async def forget(memory_id: str, reason: str = "", ctx: Context = None) -> str:
    """Delete a memory you retained (gateway document id 'brain-…') or invalidate a memory unit id."""
    return await STATE["memory"].forget(memory_id, reason)


@mcp.tool(structured_output=False)
async def review(action: str = "list", ids: list[str] | None = None, by: str | None = None, ctx: Context = None) -> str:
    """Governance. action='list' (default): open proposals + your provisional memories.
    action='supersede', ids=[old document ids], by=<new document id>: mark older decisions/constraints/preferences
    as superseded (kept for history, ranked far lower). Approving provisional memories is the user's call (`brain review`)."""
    if action == "supersede":
        if not ids or not by:
            return "review(action='supersede') needs ids=[old ids] and by=<new id>"
        return await STATE["memory"].supersede(ids, by)
    pend = await STATE["memory"].pending(20)
    async with await aconnect() as conn:
        cur = await conn.execute("SELECT id, kind, priority, summary FROM brain.proposals WHERE status='open' ORDER BY priority DESC, ts DESC LIMIT 20")
        props = await cur.fetchall()
    out = [f"open proposals: {len(props)}"] + [f"  #{p[0]} [{p[1]} p{p[2]}] {p[3]}" for p in props]
    out += [f"memories awaiting the user's review: {len(pend)}"] + [
        f"  {d[0]} [{d[6]}{' taint:' + ','.join(d[7]) if d[7] else ''}{' FLAGGED' if d[8] else ''}] {d[1]} {d[2]} {str(d[4])[:16]}: {_short(d[5], 160)}"
        for d in pend]
    return "\n".join(out)


# ---------------------------------------------------------------------------- hooks
def _ctx_out(event: str, text: str) -> Response:
    if not text:
        return Response(status_code=200)
    return JSONResponse({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}})


BOOTSTRAPS: dict[str, asyncio.Task] = {}


def _brain_cfg() -> dict:
    p = Path.home() / "brain/config/brain.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


async def ensure_repo(cwd: str | None) -> tuple[str | None, str | None]:
    """(slug, note). Registered repo -> fast metadata preflight + single-flight sync when stale/dirty.
    Unknown git repo -> background bootstrap (index + docs + profile + backfill) unless excluded."""
    import fnmatch
    from .bootstrap import bootstrap, git_root
    from .code.indexer import repo_slug
    from .code.sync import asynchronize, preflight
    if not cwd:
        return None, None
    root = await asyncio.to_thread(git_root, Path(cwd))
    if root is None:
        return await repo_for_path(cwd), None
    slug = await repo_for_path(str(root))
    bcfg = _brain_cfg()
    if slug is None:
        if not bcfg.get("auto_bootstrap", True) or any(fnmatch.fnmatch(str(root), os.path.expanduser(pat)) for pat in bcfg.get("bootstrap_exclude", [])):
            return None, None
        slug = repo_slug(root)
        _REPO_CACHE.clear()
        if slug not in BOOTSTRAPS or BOOTSTRAPS[slug].done():
            BOOTSTRAPS[slug] = asyncio.create_task(asyncio.to_thread(bootstrap, root, slug, True, False))
        return slug, (f"brain: first session in `{slug}` ({root}). Bootstrapping it in the background (code index, docs, "
                      f"repo profile, backfill of ADR decisions / repo rules / past sessions). Call `brain_prepare` with "
                      f"repository_context='{slug}' before broad exploration.")
    pf = await asyncio.to_thread(preflight, slug, root)
    if pf.needs_sync and (slug not in BOOTSTRAPS or BOOTSTRAPS[slug].done()):
        BOOTSTRAPS[slug] = asyncio.create_task(asynchronize(slug, root))
        why = ", ".join(pf.reasons[:3]) or pf.sync_mode
        return slug, f"brain: `{slug}` sync started ({why}, mode={pf.sync_mode}); call `brain_prepare` to await latest generation."
    return slug, None


BRIEF_INTRO = ("brain: this session started without brain's start-of-session brief (the app restarted it without "
               "running the start hook), so here it is once, on its first tool call.\n\n")


async def _repo_brief(conn, repo: str | None) -> list[str]:
    """The standing part of the session-start brief: repo line + generation + commands, rules/ADR index, proposals."""
    parts: list[str] = []
    if repo:
        cur = await conn.execute(
            "SELECT indexed_at, head_commit, settings->'profile'->'commands', active_generation, sync_status "
            "FROM code.repos WHERE slug=%s", (repo,))
        r = await cur.fetchone()
        if r:
            cmds = r[2] or {}
            gen = r[3] or 0
            st = r[4] or "ready"
            parts.append(f"brain: repo `{repo}` (pass repo='{repo}' to brain tools) gen={gen} ({st}) indexed {str(r[0])[:16]} @ {str(r[1] or '')[:8]}. "
                         "SYSTEM1 + WAKE BRAIN: call brain_prepare(task_context, repository_context) first; System 1 routes targeted GraphKV ops and skips memory reads on generic questions."
                         + ("\nrepo commands: " + "; ".join(f"{k}: `{v}`" for k, v in cmds.items()) if cmds else ""))
    cur = await conn.execute(
        "SELECT kind, source, content FROM brain.memory_docs WHERE status IN ('approved','provisional') "
        "AND kind IN ('constraint','decision') AND (repo=%s OR bank='global') ORDER BY created_at DESC LIMIT 80", (repo,))
    rules = await cur.fetchall()
    if rules:
        from .brief import render
        parts.append(render(rules))
    cur = await conn.execute("SELECT count(*) FROM brain.proposals WHERE status='open'")
    n = (await cur.fetchone())[0]
    if n:
        parts.append(f"brain: {n} open proposal(s); call review() when convenient.")
    return parts


async def _kv_stamp(conn, key: str, value: dict | None = None) -> None:
    await conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, %s::jsonb) ON CONFLICT (k) DO UPDATE "
                       "SET v=EXCLUDED.v, updated_at=now()", (key, json.dumps(value or {})))


async def _once_per(conn, key: str, interval: str) -> bool:
    """True (and stamp `key`) unless `key` was stamped within `interval`."""
    cur = await conn.execute("SELECT updated_at > now() - %s::interval FROM brain.kv WHERE k=%s", (interval, key))
    row = await cur.fetchone()
    if row and row[0]:
        return False
    await _kv_stamp(conn, key)
    return True


async def _missed_brief(conn, sid: str, repo: str, transcript_path: str | None) -> str:
    """The standing brief for a session that never got one, else "". Delivery is stamped in kv `brief.<session>`
    by SessionStart (or by the caller once it returns this); a session whose transcript already records the brief
    (it started before delivery was tracked) is stamped and skipped. Seen 2026-11-23: the desktop app restarted a
    session under a new id with its history copied in, and no SessionStart hook ran."""
    cur = await conn.execute("SELECT 1 FROM brain.kv WHERE k=%s", (f"brief.{sid}",))
    if await cur.fetchone():
        return ""
    from .brief import brief_seen
    if await asyncio.to_thread(brief_seen, transcript_path, repo):
        await _kv_stamp(conn, f"brief.{sid}", {"via": "transcript"})
        return ""
    return "\n\n".join(await _repo_brief(conn, repo))


async def hook_session_start(data: dict) -> Response:
    t0 = time.perf_counter()
    cwd, sid = data.get("cwd"), data.get("session_id")
    source = data.get("source") or "startup"
    parts: list[str] = []
    try:
        repo, note = await ensure_repo(cwd)
    except Exception as e:  # never block a session start
        log.warning("ensure_repo failed: %s", e)
        repo, note = await repo_for_path(cwd), None
    if note:
        parts.append(note)
    async with await aconnect() as conn:
        if sid:   # a new conversation context (startup, resume, /clear, compact): nothing has been shown in it yet
            await conn.execute("DELETE FROM brain.served_evidence WHERE session_id=%s", (sid,))
        if source in ("compact", "resume", "clear"):
            cur = await conn.execute(
                "SELECT text, ts FROM brain.session_state WHERE (session_id=%s OR repo=%s) ORDER BY ts DESC LIMIT 1",
                (data.get("session_id"), repo))
            row = await cur.fetchone()
            if row:
                parts.append(row[0])
        elif repo:
            cur = await conn.execute(
                "SELECT text, ts FROM brain.session_state WHERE repo=%s AND ts > now() - interval '3 days' ORDER BY ts DESC LIMIT 1", (repo,))
            row = await cur.fetchone()
            if row:
                parts.append(f"(from the previous session in this repo, {str(row[1])[:16]})\n" + row[0][:2500])
        parts += await _repo_brief(conn, repo)
        if sid and repo:
            await _kv_stamp(conn, f"brief.{sid}", {"via": f"session-start:{source}"})
    out = "\n\n".join(parts)
    log.info("session-start %s source=%s repo=%s: %d chars in %.0f ms", (sid or "?")[:8], source, repo, len(out),
             (time.perf_counter() - t0) * 1000)
    return _ctx_out("SessionStart", out)


async def hook_pre_compact(data: dict) -> Response:
    """Save a deterministic working-state snapshot, and return compaction instructions (plain text)."""
    cwd = data.get("cwd")
    repo = await repo_for_path(cwd)
    if data.get("session_id"):
        async with await aconnect() as conn:
            await conn.execute("DELETE FROM brain.guardrail_hits WHERE session_id=%s", (data["session_id"],))
            await conn.execute("DELETE FROM brain.served_evidence WHERE session_id=%s", (data["session_id"],))
            await economy.reset_context(conn, data["session_id"], data.get("agent_id") or "")
    st = await asyncio.to_thread(extract_state, data.get("transcript_path", ""), cwd)
    if st:
        text = render_state(st, "## brain: working state saved before compaction")
        async with await aconnect() as conn:
            await conn.execute(
                "INSERT INTO brain.session_state (session_id, repo, cwd, trigger, state, text) VALUES (%s,%s,%s,%s,%s::jsonb,%s)",
                (data.get("session_id"), repo, cwd, f"precompact:{data.get('trigger', '')}", json.dumps(st), text))
    return PlainTextResponse(
        "When summarizing, preserve precisely: the user's current goal and latest instructions; the active plan with "
        "step statuses; decisions made and their reasons; files edited (paths) and the specific functions/line ranges "
        "involved; commands/tests that failed and their error lines; what was tried and did not work; open questions; "
        "and the exact next step. Drop verbose tool output.")


EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
QUIET_AFTER = 3   # a guardrail memory shown for this many files in a session goes quiet for the rest of it
CODE_FILE = re.compile(r"\.(py|pyi|ts|tsx|js|jsx|go|rs|c|cc|cpp|h|hpp|java|kt|rb|swift|cs|scala|sql|sh)$")
# a rule or decision whose TITLE (first 80 chars of its first line) is about shipping; matching the whole body pulled in long ADRs that
# merely mention "push" somewhere
DEPLOY_TOPIC = r"(deploy|release|publish|runbook|push|production|rollback|migrat|branch|commit|check|secret|security)"


def _safety_note(kind: str, source: str | None, content: str) -> str:
    if (source or "").startswith("backfill:rules:"):
        from .brief import rules_line
        line = rules_line(content)[1]
        return "  [rule] " + (line if len(line) <= 400 else line[:400].rsplit(" · ", 1)[0] + " · …")
    flat = " ".join(content.split())
    return f"  [{kind}] " + (flat if len(flat) <= 260 else flat[:260].rsplit(" ", 1)[0] + "…")


async def _git_toplevel(cwd: str | None) -> str:
    import subprocess
    r = await asyncio.to_thread(subprocess.run, ["git", "-C", cwd or ".", "rev-parse", "--show-toplevel"],
                                capture_output=True, text=True)
    return r.stdout.strip() or cwd or "."


async def hook_pre_tool(data: dict) -> Response:
    """Warn-only guardrail: constraints touching the file being edited; deploy/destructive context for Bash; and,
    once, the session-start brief for a session that never got it (an app restart that skipped SessionStart)."""
    from .shellcmd import git_push_needs_asking, git_runs, risky_command, runs_tests
    tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
    cwd, sid = data.get("cwd"), data.get("session_id")
    if tool in ("mcp__brain__code_context", "mcp__brain__recall", "mcp__brain__brain_prepare", "mcp__brain__brain_graph_query", "mcp__brain__brain_decide") and sid:
        # bind the call to its conversation context (main thread or subagent): the evidence bundle, and activations
        # logged with their session (real-usage eval, Hebbian learning)
        text = inp.get("task_context") or inp.get("query_or_symbol") or inp.get("query") or inp.get("input_text") or ""
        async with await aconnect() as conn:
            await _kv_stamp(conn, f"woke.{sid}", {"tool": tool})
            await economy.note_brain_call(conn, sid, data.get("agent_id") or "")
            if text:
                await conn.execute("INSERT INTO brain.call_bindings (sha, session_id, agent_id) VALUES (%s,%s,%s) "
                                   "ON CONFLICT (sha) DO UPDATE SET session_id=EXCLUDED.session_id, agent_id=EXCLUDED.agent_id, ts=now()",
                                   (_call_sha(tool.rsplit("__", 1)[1], text), sid, data.get("agent_id") or ""))
        return Response(status_code=200)
    if tool in ("mcp__brain__retain", "mcp__brain__brain_writeback") and inp.get("content") and data.get("session_id"):
        from .taint import content_sha
        async with await aconnect() as conn:
            await conn.execute("INSERT INTO brain.pending_retains (content_sha, session_id) VALUES (%s,%s) "
                               "ON CONFLICT (content_sha) DO UPDATE SET session_id=EXCLUDED.session_id, ts=now()",
                               (content_sha(inp["content"]), data["session_id"]))
        return Response(status_code=200)
    repo = await repo_for_path(cwd)
    notes: list[str] = []
    aid = data.get("agent_id") or ""
    if tool in economy.SPAWN_TOOLS and sid:   # the orchestrator, about to start agents
        async with await aconnect() as conn:
            note = await economy.spawn_note(conn, sid, ((await _repo_root(repo)) or "").rstrip("/") + "/" if repo else None,
                                            inp.get("prompt") or "")
        return _ctx_out("PreToolUse", note or "")
    async with await aconnect() as conn:
        brief = await _missed_brief(conn, sid, repo, data.get("transcript_path")) if sid and repo else ""
        if sid and repo and tool in ("Read", "Bash"):
            from .shellcmd import searches_code
            root = ((await _repo_root(repo)) or "").rstrip("/") + "/"
            if root != "/":
                notes += await economy.read_notes(conn, sid, aid, root, economy.read_targets(tool, inp, cwd))
            if tool == "Bash" and searches_code(inp.get("command", "")):
                s_note = await economy.search_note(conn, sid, aid)
                if s_note:
                    notes.append(s_note)
        if sid and repo and tool in ("Read", "Grep", "Glob"):
            woke_row = await conn.execute("SELECT 1 FROM brain.kv WHERE k=%s", (f"woke.{sid}",))
            if not await woke_row.fetchone() and await _once_per(conn, f"wake_nudge.{sid}", "1 hour"):
                notes.append(f"brain WAKE protocol: query Brain first (`brain_prepare(task_context, repository_context='{repo}')` or `code_context`) before manual file exploration.")
        if tool in EDIT_TOOLS and inp.get("file_path"):
            fp = inp["file_path"]
            base = Path(fp).name
            # anti-nag: a memory is shown once per file per session, and one shown for QUIET_AFTER files goes quiet
            # for the session (compaction clears this, since the earlier notes leave the context); memories that went
            # quiet in earlier sessions rank lower
            cur = await conn.execute(
                "SELECT m.document_id, m.kind, left(m.content, 260), m.created_at FROM brain.memory_docs m "
                "LEFT JOIN brain.guardrail_stats g USING (document_id) "
                "WHERE m.status IN ('approved','provisional') AND m.kind IN ('constraint','decision') "
                "AND (m.repo=%s OR m.bank='global') AND (m.content ILIKE %s OR m.content ILIKE %s) "
                "AND NOT EXISTS (SELECT 1 FROM brain.guardrail_hits h WHERE h.session_id=%s AND h.document_id=m.document_id "
                "                GROUP BY h.document_id HAVING bool_or(h.path=%s) OR count(*) >= %s) "
                "ORDER BY coalesce(g.quiet_sessions, 0), m.created_at DESC LIMIT 4",
                (repo, f"%{base}%", f"%{fp}%", sid or "", fp, QUIET_AFTER))
            for doc, k, c, ts in await cur.fetchall():
                quiet = False
                if sid:
                    await conn.execute("INSERT INTO brain.guardrail_hits (session_id, document_id, path) VALUES (%s,%s,%s) "
                                       "ON CONFLICT DO NOTHING", (sid, doc, fp))
                    cur = await conn.execute("SELECT count(*) FROM brain.guardrail_hits WHERE session_id=%s AND document_id=%s",
                                             (sid, doc))
                    quiet = (await cur.fetchone())[0] >= QUIET_AFTER
                await conn.execute(
                    "INSERT INTO brain.guardrail_stats (document_id, shown, quiet_sessions, last_shown) VALUES (%s, 1, %s, now()) "
                    "ON CONFLICT (document_id) DO UPDATE SET shown = guardrail_stats.shown + 1, "
                    "quiet_sessions = guardrail_stats.quiet_sessions + EXCLUDED.quiet_sessions, last_shown = now()", (doc, int(quiet)))
                notes.append(f"[{k} {str(ts)[:10]}] {c}" + (f" (shown for {QUIET_AFTER} files this session: quiet from now on)"
                                                            if quiet else ""))
            if notes:
                notes.insert(0, f"brain guardrail: recorded constraints/decisions mention {base}:")
        elif tool == "Bash" and any(sub == "commit" for sub, _ in git_runs(inp.get("command", ""))):
            import subprocess
            from .redact import gitleaks_allowlisted, gitleaks_staged, redact
            diff = (await asyncio.to_thread(subprocess.run, ["git", "-C", cwd or ".", "diff", "--cached", "-U0", "--no-color"],
                                            capture_output=True, text=True)).stdout
            per_file: dict[str, list[str]] = {}
            cur_file = ""
            for l in diff.splitlines():
                if l.startswith("+++ "):
                    cur_file = l[6:] if l.startswith("+++ b/") else ""
                elif l.startswith("+"):
                    per_file.setdefault(cur_file, []).append(l[1:])
            # the repo's .gitleaks.toml path allowlist (fixtures that are secret-shaped on purpose) applies to brain's own
            # patterns too, as it does to gitleaks
            allowed = await asyncio.to_thread(gitleaks_allowlisted, await _git_toplevel(cwd))
            per_file = {f: ls for f, ls in per_file.items() if not any(rx.search(f) for rx in allowed)}
            hits = {f: set(k) for f, k in ((f, redact("\n".join(lines))[1]) for f, lines in per_file.items()) if k}
            # gitleaks' rule set on top of brain's own patterns, when installed (None: not installed or it failed)
            for rule, f, _line in await asyncio.to_thread(gitleaks_staged, cwd or ".") or []:
                hits.setdefault(f, set()).add(f"gitleaks:{rule}")
            kinds = sorted({k for ks in hits.values() for k in ks})
            if kinds:
                files = sorted(hits)   # only the files whose added lines matched
                return JSONResponse({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                    "permissionDecisionReason": f"brain rulebook: the staged diff contains likely secrets ({', '.join(kinds)}) "
                                                f"in {', '.join(files[:6])}. Remove them (and rotate if real) before committing."}})
        elif tool == "Bash" and git_push_needs_asking(inp.get("command", "")):
            return JSONResponse({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask",
                "permissionDecisionReason": "brain rulebook: force-push or push to a protected branch. Confirm this is intended."}})
        elif tool == "Bash" and risky_command(inp.get("command", "")):
            notes.append("brain deploy-safety: this command is destructive or outward-facing. Confirm the user asked for "
                         "exactly this, check the working tree and tests first.")
            # the repo's rules (shipping-related first) and any decision titled about shipping; never session
            # summaries or facts. Once an hour per session, so a run of risky commands doesn't repeat the block.
            if not sid or await _once_per(conn, f"dsafety.{sid}", "1 hour"):
                cur = await conn.execute(
                    "SELECT kind, source, content FROM brain.memory_docs WHERE status IN ('approved','provisional') "
                    "AND (repo=%s OR bank='global') AND (kind='constraint' OR (kind='decision' AND left(split_part(content, E'\\n', 1), 80) ~* %s)) "
                    "ORDER BY (left(split_part(content, E'\\n', 1), 80) ~* %s) DESC, (kind='constraint') DESC, created_at DESC LIMIT 4",
                    (repo, DEPLOY_TOPIC, DEPLOY_TOPIC))
                notes += [_safety_note(k, s, c) for k, s, c in await cur.fetchall()]
                cur = await conn.execute(
                    "SELECT command, excerpt, last_seen FROM code.failures WHERE repo=%s AND last_seen > now() - interval '12 hours' "
                    "ORDER BY last_seen DESC LIMIT 10", (repo,))
                fails = [f for f in await cur.fetchall() if runs_tests(f[0] or "")][:3]
                notes += [f"  failing test run ({str(ts)[:16]}): {' '.join(cmd.split())[:120]} → {' '.join((ex or '').split())[:160]}"
                          for cmd, ex, ts in fails]
        if brief:
            await _kv_stamp(conn, f"brief.{sid}", {"via": "pre-tool"})
            log.info("brief: session %s had no start-of-session brief; delivered on its first %s call", sid[:8], tool)
            notes.insert(0, BRIEF_INTRO + brief + "\n")
    return _ctx_out("PreToolUse", "\n".join(notes))


async def hook_post_tool(data: dict) -> Response:
    """Record evidence use (files read/edited) and failing commands; cheap inserts only."""
    await _after_tool(data, data.get("tool_response"), failed=False)
    return Response(status_code=200)


async def hook_post_tool_failure(data: dict) -> Response:
    """A tool call that failed, which PostToolUse never sees: for Bash that is every command that exited non-zero.
    Payload (Claude Code 2.1.330 schema): tool_name, tool_input, tool_use_id, error (the text the model saw),
    is_interrupt. A failing test run is still a test run (the verification gate counts it) and its failure is
    recorded; output the model saw taints the session even when the user interrupted the call."""
    await _after_tool(data, {"stdout": "", "stderr": data.get("error") or ""}, failed=True,
                      interrupted=bool(data.get("is_interrupt")))
    return Response(status_code=200)


async def _after_tool(data: dict, resp, failed: bool, interrupted: bool = False) -> None:
    tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
    cwd = data.get("cwd")
    try:
        from .shellcmd import runs_tests
        from .taint import BROWSER_PANE, taint_source, taint_step
        sid = data.get("session_id")
        if sid and BROWSER_PANE.match(tool):
            # origin-aware: the pane's trust depends on every page it opened this session (state in kv,
            # so it survives a gateway restart mid-session)
            async with await aconnect() as conn:
                cur = await conn.execute("SELECT v FROM brain.kv WHERE k=%s", (f"browser.{sid}",))
                row = await cur.fetchone()
                state, src = taint_step(row[0] if row else None, tool, inp, cwd)
                await conn.execute("INSERT INTO brain.kv (k, v) VALUES (%s, %s::jsonb) ON CONFLICT (k) DO UPDATE "
                                   "SET v=EXCLUDED.v, updated_at=now()", (f"browser.{sid}", json.dumps(state)))
        else:
            src = taint_source(tool, inp)
        if src and sid:
            async with await aconnect() as conn:
                await conn.execute("INSERT INTO brain.session_taint (session_id, source, detail) VALUES (%s,%s,%s)",
                                   (sid, src, str(inp.get("url") or inp.get("query") or inp.get("command")
                                               or [a.get("input", {}).get("url") for a in inp.get("actions") or []
                                                   if isinstance(a, dict) and a.get("name") == "navigate"] or "")[:300]))
        if interrupted:   # stopped by the user: neither a test result nor a failure
            return
        if sid:   # context economy: what this context read, and how much tool output entered it
            async with await aconnect() as conn:
                await economy.record(conn, sid, data.get("agent_id") or "",
                                     [] if failed else economy.read_targets(tool, inp, cwd),
                                     len(json.dumps(resp, default=str)) if resp else 0)
        repo = await repo_for_path(cwd)
        async with await aconnect() as conn:
            if tool in EDIT_TOOLS | {"Read"} and inp.get("file_path"):
                if failed:   # a failed Edit changed nothing, a failed Read showed nothing
                    return
                fp = inp["file_path"]
                # repo-relative, like code.symbols (cwd-relative paths from a subdirectory never matched a symbol)
                root = (await _repo_root(repo) or cwd or "").rstrip("/") + "/"
                rel = fp[len(root):] if root != "/" and fp.startswith(root) else fp
                start = inp.get("offset")
                end = (start or 1) + inp["limit"] if start and inp.get("limit") else None
                await conn.execute(
                    "INSERT INTO brain.evidence_use (session_id, item_id, action, path, start_line, end_line) VALUES (%s,%s,%s,%s,%s,%s)",
                    (data.get("session_id"), repo, "read" if tool == "Read" else "edit", rel, start, end))
            elif tool == "Bash" and repo and runs_tests(inp.get("command", "")):
                await conn.execute(
                    "INSERT INTO brain.evidence_use (session_id, item_id, action, path) VALUES (%s,%s,'test',%s)",
                    (data.get("session_id"), repo, inp.get("command", "")[:300]))
            elif tool == "Bash" and repo and cwd and not failed:
                # files shown with cat / sed -n 'A,Bp' / head / tail count as reads, like Read calls
                from .shellcmd import viewed_files
                root = (await _repo_root(repo) or "").rstrip("/") + "/"
                for p, start, end in viewed_files(inp.get("command", ""), cwd):
                    if root != "/" and p.startswith(root) and Path(p).is_file():
                        await conn.execute(
                            "INSERT INTO brain.evidence_use (session_id, item_id, action, path, start_line, end_line) "
                            "VALUES (%s,%s,'read',%s,%s,%s)", (data.get("session_id"), repo, p[len(root):], start, end))
            if tool == "Bash" and repo and isinstance(resp, dict):
                from .shellcmd import failure_excerpt
                # judged from the runner's own summary lines: a failing run arrives here from PostToolUseFailure
                # (non-zero exit) or from PostToolUse when a pipe hid its status (`pytest | tail`)
                tail =failure_excerpt(inp.get("command", ""), f"{resp.get('stdout', '')}\n{resp.get('stderr', '')}")
                if tail:
                    sig = re.sub(r"\d+", "N", tail)[-300:]
                    await conn.execute(
                        """INSERT INTO code.failures (repo, signature, command, excerpt) VALUES (%s, md5(%s), %s, %s)
                           ON CONFLICT (repo, signature) DO UPDATE SET seen_count = code.failures.seen_count + 1,
                             last_seen = now(), command = EXCLUDED.command, excerpt = EXCLUDED.excerpt""",
                        (repo, sig, inp.get("command", "")[:500], tail))
    except Exception as e:
        log.debug("post_tool: %s", e)


async def hook_stop(data: dict) -> Response:
    """Verification gate: code edited in a registered repo after the last test run -> block once, asking for
    tests (impact-derived suggestion) or an explicit statement that they were not run. stop_hook_active
    (set by Claude Code when a stop hook already continued the turn) lets the second stop through."""
    if data.get("stop_hook_active") or not _brain_cfg().get("verification_gate", True):
        return Response(status_code=200)
    repo = await repo_for_path(data.get("cwd"))
    if not repo:
        return Response(status_code=200)
    async with await aconnect() as conn:
        cur = await conn.execute(
            """WITH last_test AS (SELECT coalesce(max(id), 0) AS id FROM brain.evidence_use WHERE session_id=%s AND action='test')
               SELECT DISTINCT path FROM brain.evidence_use, last_test
               WHERE session_id=%s AND action='edit' AND evidence_use.id > last_test.id""",
            (data.get("session_id"), data.get("session_id")))
        edited = [r[0] for r in await cur.fetchall() if r[0] and CODE_FILE.search(r[0]) and not TEST_PATH_RE.search(r[0])]
        if not edited:
            return Response(status_code=200)
        cur = await conn.execute("SELECT settings->'profile'->'commands'->>'test' FROM code.repos WHERE slug=%s", (repo,))
        test_cmd = (await cur.fetchone() or [None])[0]
    suggestion = ""
    try:
        cc = code_ctx(repo)
        tests: set[str] = set()
        def collect():
            from .code.coverage_map import covering_tests
            from .db import connect
            with connect() as c2:
                for path in edited[:5]:
                    cov = covering_tests(c2, repo, path, 1, 10**6)
                    if cov is not None and cov[0]:   # measured: tests that executed this file
                        tests.update(n.split("::")[0] for n in cov[0])
                        continue
                    for (key,) in c2.execute("SELECT key FROM code.symbols WHERE repo=%s AND path=%s AND valid_to IS NULL "
                                             "AND kind IN ('function','method','class') LIMIT 40", (repo, path)).fetchall():
                        for d in cc.dependents(c2, key, depth=2, cap=200):
                            if TEST_PATH_RE.search(d[3]) and not d[3].endswith(("conftest.py", "__init__.py")):
                                tests.add(d[3])
        await asyncio.to_thread(collect)
        if tests:
            suggestion = " Suggested: " + (test_cmd or "pytest -q").split(" -q")[0] + " -q " + " ".join(sorted(tests)[:12])
    except Exception as e:
        log.debug("stop gate suggestion failed: %s", e)
    if not suggestion and test_cmd:
        suggestion = f" Repo test command: `{test_cmd}`."
    return JSONResponse({"decision": "block", "reason":
        f"brain rulebook (verification gate): you edited {len(edited)} code file(s) ({', '.join(edited[:5])}) after the last "
        f"test run in this session. Run the affected tests before finishing, or say explicitly that they were not run and why.{suggestion}"})


TEST_PATH_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\.\w+$|\.(spec|test)\.\w+$")


async def hook_session_end(data: dict) -> Response:
    """Snapshot state; queue the transcript for provisional decision extraction (worker, async)."""
    cwd = data.get("cwd")
    repo = await repo_for_path(cwd)
    st = await asyncio.to_thread(extract_state, data.get("transcript_path", ""), cwd)
    async with await aconnect() as conn:
        if st:
            await conn.execute(
                "INSERT INTO brain.session_state (session_id, repo, cwd, trigger, state, text) VALUES (%s,%s,%s,'session-end',%s::jsonb,%s)",
                (data.get("session_id"), repo, cwd, json.dumps(st), render_state(st, "## brain: state at end of the last session")))
        await conn.execute("INSERT INTO brain.events (kind, scope, session_id, payload) VALUES ('session.ended', %s, %s, %s::jsonb)",
                           (repo, data.get("session_id"), json.dumps({"transcript_path": data.get("transcript_path"), "cwd": cwd})))
    return Response(status_code=200)


async def hook_subagent_start(data: dict) -> Response:
    """Every subagent (workflow agents included) starts with the context-economy brief: brain first, line ranges,
    compact reports, and the files other agents of this session already read (economy.py)."""
    sid, aid = data.get("session_id"), data.get("agent_id") or ""
    if not sid:
        return Response(status_code=200)
    repo = await repo_for_path(data.get("cwd"))
    root = ((await _repo_root(repo)) or "").rstrip("/") + "/" if repo else None
    async with await aconnect() as conn:
        test_cmd = None
        if repo:
            cur = await conn.execute("SELECT settings->'profile'->'commands'->>'test' FROM code.repos WHERE slug=%s", (repo,))
            test_cmd = (await cur.fetchone() or [None])[0]
        text = await economy.subagent_brief(conn, sid, aid, data.get("agent_type"), repo, root, test_cmd)
    return _ctx_out("SubagentStart", text)


HOOKS = {"session-start": hook_session_start, "pre-compact": hook_pre_compact, "pre-tool": hook_pre_tool,
         "subagent-start": hook_subagent_start,
         "post-tool": hook_post_tool, "post-tool-failure": hook_post_tool_failure, "stop": hook_stop,
         "session-end": hook_session_end}


@mcp.custom_route("/hooks/{event}", methods=["POST"])
async def hooks(request: Request) -> Response:
    event = request.path_params["event"]
    fn = HOOKS.get(event)
    if fn is None:
        return Response(status_code=200)
    try:
        data = json.loads(await request.body() or b"{}")
        return await asyncio.wait_for(fn(data), timeout=4.0)
    except Exception as e:  # fail open, always
        log.warning("hook %s failed: %s", event, e)
        return Response(status_code=200)


def _agy_translate(data: dict) -> dict:
    """Translate Antigravity camelCase hook payload into Brain's internal hook dict."""
    tc = data.get("toolCall") or {}
    tname = str(tc.get("name") or "")
    targs = tc.get("args") or {}
    ws = data.get("workspacePaths") or []
    cwd = data.get("cwd") or (ws[0] if ws else None)
    sid = data.get("conversationId") or data.get("sessionId")

    mapped_name = tname
    mapped_inp = dict(targs) if isinstance(targs, dict) else {}
    if tname == "run_command":
        mapped_name = "Bash"
        mapped_inp = {"command": targs.get("CommandLine") or targs.get("command") or ""}
    elif tname in ("view_file", "read_file"):
        mapped_name = "Read"
        mapped_inp = {
            "file_path": targs.get("AbsolutePath") or targs.get("Path") or targs.get("file_path") or "",
            "offset": targs.get("StartLine"),
            "limit": (targs["EndLine"] - targs["StartLine"] + 1) if targs.get("StartLine") and targs.get("EndLine") else None,
        }
    elif tname in ("replace_file_content", "multi_replace_file_content", "write_to_file", "edit_file", "write_file"):
        mapped_name = "Edit"
        mapped_inp = {"file_path": targs.get("TargetFile") or targs.get("Path") or targs.get("file_path") or ""}
    elif tname in ("grep_search", "find_by_name"):
        mapped_name = "Grep" if tname == "grep_search" else "Glob"
    elif tname in ("search_web", "read_url_content"):
        mapped_name = "WebSearch" if tname == "search_web" else "WebFetch"
        mapped_inp = {"url": targs.get("Url") or "", "query": targs.get("query") or ""}
    elif tname == "call_mcp_tool" and str(targs.get("ServerName") or "") in ("brain_brain", "brain"):
        mapped_name = "mcp__brain__" + str(targs.get("ToolName") or "")
        args = targs.get("Arguments")
        mapped_inp = dict(args) if isinstance(args, dict) else {}
    elif tname.startswith("mcp_brain_brain_"):
        # Antigravity namespaces plugin MCP tools as mcp_<plugin>_<server>_<tool> (e.g. mcp_brain_brain_code_context)
        mapped_name = "mcp__brain__" + tname.removeprefix("mcp_brain_brain_")
    elif tname.startswith("mcp_brain_"):
        mapped_name = "mcp__brain__" + tname.removeprefix("mcp_brain_")

    return {
        "session_id": sid,
        "cwd": cwd,
        "transcript_path": data.get("transcriptPath") or "",
        "tool_name": mapped_name,
        "tool_input": mapped_inp,
        "stop_hook_active": bool(data.get("continuationActive")),
        "source": "startup",
    }


@mcp.custom_route("/hooks/agy/{event}", methods=["POST"])
async def agy_hooks(request: Request) -> Response:
    """Antigravity lifecycle hook adapter (camelCase protojson input/output)."""
    event = request.path_params["event"]
    try:
        raw = json.loads(await request.body() or b"{}")
        payload = _agy_translate(raw)
        if event == "session-start":
            resp = await asyncio.wait_for(hook_session_start(payload), timeout=4.0)
            if resp.body:
                ctx_txt = (json.loads(resp.body).get("hookSpecificOutput") or {}).get("additionalContext", "")
                if ctx_txt:
                    return JSONResponse({"injectSteps": [{"systemMessage": {"systemMessage": ctx_txt}}]})
            return JSONResponse({})
        if event == "pre-tool":
            resp = await asyncio.wait_for(hook_pre_tool(payload), timeout=4.0)
            if resp.body:
                hs = json.loads(resp.body).get("hookSpecificOutput") or {}
                dec = hs.get("permissionDecision")
                if dec in ("deny", "ask", "force_ask"):
                    return JSONResponse({"decision": dec, "reason": hs.get("permissionDecisionReason") or ""})
                extra = hs.get("additionalContext") or ""
                if extra and payload.get("session_id"):
                    async with await aconnect() as conn:
                        await _kv_stamp(conn, f"agy_note.{payload['session_id']}", {"text": extra})
            return JSONResponse({"decision": "allow"})
        if event == "pre-invocation":
            sid = payload.get("session_id")
            inv_num = int(raw.get("invocationNum") or 0)
            notes: list[str] = []
            if sid:
                async with await aconnect() as conn:
                    cur = await conn.execute("DELETE FROM brain.kv WHERE k=%s RETURNING v", (f"agy_note.{sid}",))
                    row = await cur.fetchone()
                    if row and isinstance(row[0], dict) and row[0].get("text"):
                        notes.append(row[0]["text"])
                    if inv_num == 0:
                        repo = await repo_for_path(payload.get("cwd"))
                        if repo:
                            woke = await conn.execute("SELECT 1 FROM brain.kv WHERE k=%s", (f"woke.{sid}",))
                            if not await woke.fetchone() and await _once_per(conn, f"wake_nudge.{sid}", "1 hour"):
                                notes.append(
                                    f"brain WAKE protocol: call `brain_prepare(task_context, repository_context='{repo}')` "
                                    "first before manual repository exploration."
                                )
            if notes:
                return JSONResponse({"injectSteps": [{"systemMessage": {"systemMessage": "\n\n".join(notes)}}]})
            return JSONResponse({})
        if event == "post-tool":
            err = raw.get("error") or ""
            await asyncio.wait_for(
                _after_tool(payload, {"stdout": "", "stderr": err}, failed=bool(err)),
                timeout=3.0,
            )
            return JSONResponse({})
        if event == "stop":
            resp = await asyncio.wait_for(hook_stop(payload), timeout=4.0)
            if resp.body:
                body = json.loads(resp.body)
                if body.get("decision") == "block":
                    return JSONResponse({"decision": "continue", "reason": body.get("reason") or ""})
            return JSONResponse({})
    except Exception as e:
        log.warning("agy hook %s failed: %s", event, e)
    return JSONResponse({"decision": "allow"} if event == "pre-tool" else {})


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    from .system1.engine import get_engine
    s1_health = await get_engine().ahealth()
    return JSONResponse({"ok": True, "memory": await STATE["memory"].healthy() if "memory" in STATE else False, "system1": s1_health})


@mcp.custom_route("/v1/system1/health", methods=["GET"])
async def system1_health(_request: Request) -> Response:
    from .system1.engine import get_engine
    return JSONResponse(await get_engine().ahealth())


@mcp.custom_route("/v1/system1/predict", methods=["POST"])
async def system1_predict(request: Request) -> Response:
    from .system1.engine import get_engine
    data = json.loads(await request.body() or b"{}")
    res = await get_engine().apredict(
        input_text=str(data.get("input_text") or ""),
        available_context=str(data.get("available_context") or ""),
        task_type=str(data.get("task_type") or "routing"),
        available_actions=data.get("available_actions"),
    )
    return JSONResponse(res)


class Guard:
    """ASGI guard for every endpoint except GET /health:
    - per-install token (X-Brain-Token or Authorization: Bearer) from config/secrets.env BRAIN_TOKEN;
    - no browser Origin header (browsers always send Origin on cross-site POSTs; curl and Claude Code's
      HTTP client do not), which blocks CSRF from web pages to 127.0.0.1;
    - Host must be loopback:port (DNS-rebinding defence)."""

    def __init__(self, app, token: str, port: int):
        self.app, self.token = app, token.encode()
        self.hosts = {f"127.0.0.1:{port}".encode(), f"localhost:{port}".encode()}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (scope["path"] == "/health" and scope["method"] == "GET"):
            return await self.app(scope, receive, send)
        h = dict(scope.get("headers") or [])
        tok = h.get(b"x-brain-token") or (h.get(b"authorization") or b"").removeprefix(b"Bearer ")
        reason = None
        if h.get(b"origin"):
            reason = "browser origin not allowed"
        elif h.get(b"host") not in self.hosts:
            reason = "host not allowed"
        elif not tok or not __import__("hmac").compare_digest(tok, self.token):
            reason = "missing or bad token"
        if reason:
            log.warning("guard rejected %s %s: %s", scope["method"], scope["path"], reason)
            body = json.dumps({"error": reason}).encode()
            await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return
        return await self.app(scope, receive, send)


def main() -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings
    from .db import secrets
    # force: the MCP server installs a bare "%(message)s" handler first, which left gateway.err.log without timestamps
    logging.basicConfig(level=os.getenv("BRAIN_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        force=True)
    port = int(os.getenv("BRAIN_PORT", "7777"))
    app = mcp.streamable_http_app(host="127.0.0.1", transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=[f"127.0.0.1:{port}", f"localhost:{port}"], allowed_origins=[]))
    uvicorn.run(Guard(app, secrets()["BRAIN_TOKEN"], port), host="127.0.0.1", port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
