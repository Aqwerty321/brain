"""code_context: exact navigation first, fused search second, verified spans always.

Intents (checked in order):
  trace       stack trace / file:line in the query      -> graphkv_core.traces.stack_trace_targets
  callers     "what calls X", "where is X used", ...      -> SCIP call/reference edges (MDEMG reverse_ref verbs)
  definition  identifier-shaped query or "where is X defined"
  search      everything else: BM25 + symbol-trigram (+ dense when available) fused with RRF

Every returned span is re-read from disk and hashed (GraphKV evidence_id/range_sha256), so a stale
index never silently hands out wrong code.
"""
from __future__ import annotations

from contextvars import ContextVar
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from graphkv_core.proof import attach_candidate_proof
from graphkv_core.traces import stack_trace_targets

from ..db import connect
from .arms import arm_weights, get_arm
from .bm25 import BM25Index
from .gate import sparse_gate
from .embed import dense_search, query_vector
from .ppr import neighbourhood, personalized_pagerank
from .indexer import bm25_path, sha256_text

TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.(py|go|ts|js)$|\.(spec|test)\.(ts|js)$")
# MDEMG retrieval/reverse_ref.go verb families, extended
CALLERS_RE = re.compile(
    r"\b(what|who|which)\s+(calls|uses|invokes|references|depends on|imports|instantiates)\b|"
    r"\b(callers?|usages?|uses|references|call sites?)\s+(of|to|for)\b|\bwhere\s+(is|are)\s+.+?\s+(used|called|referenced|invoked)\b",
    re.I)
OUTLINE_RE = re.compile(r"\b(outline|structure|symbols?|overview|what'?s|contents?)\s+(of|in)\s+[`'\"]?([\w./-]+\.\w{1,5})", re.I)
SUBCLASS_RE = re.compile(r"\b(subclass(es)?|implementations?|implementers?|inherit(s|ing)?\s+from|derived from|children of)\b", re.I)
CHANGED_RE = re.compile(r"\b(what('?s| has| have)?\s+changed|changes?\s+since|changed\s+since|recent(ly)?\s+changed|diff\s+(since|against|vs))\b", re.I)
IMPACT_RE = re.compile(
    r"\b(impact|blast radius|what (would|will|might|could) break|what breaks|breaks? if|affected by|dependents? of|who depends on|"
    r"tests? (for|covering|that (cover|exercise|test|call))|which tests|safe to (change|rename|remove|delete))\b", re.I)
HOTSPOT_RE = re.compile(r"\b(largest|biggest|longest|most[- ](called|used|referenced|depended[- ]on)|hot ?spots?|fan[- ]in)\b", re.I)
SCOPE_RE = re.compile(r"\b(?:in|under|within)\s+[`'\"]?([\w./-]*[./][\w./-]*)")
TEST_PATH_SQL = r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\.\w+$|\.(spec|test)\.\w+$"
DEFINITION_RE = re.compile(r"\b(where\s+(is|are)\s+.+?\s+defined|definition\s+of|defined)\b", re.I)
# backticked, dotted, CamelCase, lowerCamelCase (b2CreateGearJoint, getElementById: most C/JS names), snake_case, CONSTANT
IDENT = re.compile(r"`([^`]+)`|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)|\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|"
                   r"[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*|[a-z0-9]+_[a-z0-9_]+|[A-Z][A-Z0-9_]{3,})\b")
FILE_LINE = re.compile(r"([\w./-]+\.\w{1,5}):(\d+)")


# The session evidence bundle for the current query (set by CodeContext.query): {"old": {evidence_id: lines shown
# recently in this conversation context}, "new": {...}}; None when the call can't be tied to a context.
_SEEN: ContextVar[dict | None] = ContextVar("brain_seen_evidence", default=None)


@dataclass
class Hit:
    key: str
    score: float = 0.0
    why: list[str] = field(default_factory=list)


@lru_cache(maxsize=32)
def _bm25(slug: str, generation: int, mtime: float) -> BM25Index:  # gen+mtime in key -> atomic reload after sync
    p = bm25_path(slug, generation if generation > 0 else None)
    if not p.with_suffix(".npz").exists():
        p = bm25_path(slug)
    return BM25Index.load(p)


def bm25(slug: str, generation: int | None = None) -> BM25Index | None:
    if generation is None:
        with connect() as conn:
            row = conn.execute("SELECT active_generation FROM code.repos WHERE slug=%s", (slug,)).fetchone()
            generation = int(row[0]) if row and row[0] else 0
    p = bm25_path(slug, generation if generation > 0 else None).with_suffix(".npz")
    if not p.exists():
        p = bm25_path(slug).with_suffix(".npz")
    return _bm25(slug, generation or 0, p.stat().st_mtime) if p.exists() else None


def identifiers(query: str) -> list[str]:
    out = []
    for m in IDENT.finditer(query):
        ident = next(g for g in m.groups() if g)
        ident = ident.strip().rstrip("()").split("(")[0]
        if ident and ident not in out:
            out.append(ident)
    return out


_FALLBACK_STOP = frozenset(
    "the this that it anything something what which where who when how if a an is are of for to in on by "
    "code file files function functions class classes method methods symbol symbols".split()
)
_FALLBACK_TARGET = re.compile(
    r"\b(?:change|rename|remove|delete|break|breaks|calls?|uses?|invokes?|references?|depends\s+on|"
    r"cover|exercise|test|tests\s+for|subclasses\s+of|implementations\s+of|derived\s+from|definition\s+of|"
    r"where\s+is|where\s+are)\s+[`'\"]?([A-Za-z_][A-Za-z0-9_.]*)[`'\"]?",
    re.I,
)


def intent_identifiers(query: str) -> list[str]:
    """Structured identifiers first; falls back to the target token after structural intent verbs
    (e.g. 'what breaks if I change preflight') so lowercase single-word symbol names still route cleanly."""
    ids = identifiers(query)
    if ids:
        return ids
    out: list[str] = []
    for m in _FALLBACK_TARGET.finditer(query):
        tok = m.group(1).strip().rstrip("?.,:")
        if len(tok) >= 3 and tok.lower() not in _FALLBACK_STOP and tok not in out:
            out.append(tok)
    return out


def classify(query: str) -> str:
    if CHANGED_RE.search(query):
        return "changed"
    if HOTSPOT_RE.search(query):
        return "hotspots"
    if OUTLINE_RE.search(query):
        return "outline"
    if SUBCLASS_RE.search(query) and intent_identifiers(query):
        return "subclasses"
    if FILE_LINE.search(query) or "Traceback" in query or re.search(r'File "[^"]+", line \d+', query):
        return "trace"
    if IMPACT_RE.search(query) and intent_identifiers(query):
        return "impact"
    if CALLERS_RE.search(query) and intent_identifiers(query):
        return "callers"
    ids = identifiers(query)
    if ids and (DEFINITION_RE.search(query) or len(query.split()) <= 3):
        return "definition"
    if DEFINITION_RE.search(query) and intent_identifiers(query):
        return "definition"
    return "search"


_DEF_START = re.compile(r"\s*(async\s+def|def|class)\s")


def source_signature(lines: list[str], start: int, end: int) -> str | None:
    """The exact def/class header from source (decorators skipped), up to the line ending in ':'."""
    i = start - 1
    while i < min(end, len(lines)) and not _DEF_START.match(lines[i]):
        i += 1
    if i >= min(end, len(lines)):
        return None
    parts = []
    for j in range(i, min(i + 12, end, len(lines))):
        parts.append(lines[j].strip())
        if lines[j].rstrip().endswith(":"):
            break
    sig = re.sub(r"\s+", " ", " ".join(parts)).replace("( ", "(").replace(" )", ")").replace(",)", ")")
    return sig[:300]


def rerank_weight() -> float:
    import os
    return float(os.getenv("BRAIN_CODE_RERANK", "0.7"))


def gate_params() -> tuple[float, int, int]:
    import os
    p, lo, hi = (os.getenv("BRAIN_CODE_GATE", "0.95,15,20")).split(",")
    return float(p), int(lo), int(hi)


def rerank_scores(query: str, docs: list[str]) -> list[float]:
    import httpx
    from ..models import cfg
    c = cfg()
    instr = "Given a question about a codebase, judge whether this code is where the asked-about behaviour is defined or handled"
    with httpx.Client(base_url=c["omlx"], timeout=60) as client:
        r = client.post("/v1/rerank", json={"model": c["reranker"]["model"], "query": query, "return_documents": False,
                                            "documents": [d[: c["reranker"]["max_chars"]] for d in docs], "instruction": instr})
        r.raise_for_status()
        out = [0.0] * len(docs)
        for item in r.json()["results"]:
            out[item["index"]] = item["relevance_score"]
        return out


class CodeContext:
    def __init__(self, slug_or_path: str):
        with connect() as conn:
            row = conn.execute("SELECT slug, root, active_generation FROM code.repos WHERE slug=%s", (slug_or_path,)).fetchone()
            if not row and ("/" in slug_or_path or slug_or_path in (".", "..")):
                from .sync import resolve_repository
                ident = resolve_repository(slug_or_path)
                if ident and ident.registered:
                    row = conn.execute("SELECT slug, root, active_generation FROM code.repos WHERE slug=%s", (ident.slug,)).fetchone()
        if not row:
            raise ValueError(f"unknown repo {slug_or_path!r}; index it with `brain add-repo`")
        self.slug = row[0]
        self.root = Path(row[1])
        self.active_generation = int(row[2] or 0)

    # ------------------------------------------------------------------ lookups
    def find_symbols(self, conn, ident: str, limit: int = 5) -> list[tuple]:
        """Exact qualname / name match first, then trigram on qualname. Production code before tests."""
        last = ident.split(".")[-1]
        rows = conn.execute(
            """SELECT key, kind, qualname, path, start_line, end_line, signature, doc, body_sha256,
                      CASE WHEN qualname = %(q)s OR (module || '.' || qualname) = %(q)s OR path || ':' || qualname = %(q)s THEN 0
                           WHEN qualname ILIKE '%%.' || %(q)s OR qualname ILIKE %(q)s THEN 1
                           WHEN name = %(n)s THEN 2 WHEN lower(name) = lower(%(n)s) THEN 3 ELSE 4 END AS rank
               FROM code.symbols
               WHERE repo=%(r)s AND valid_to IS NULL AND kind <> 'module'
                 AND (lower(name) = lower(%(n)s) OR lower(qualname) = lower(%(q)s))
               ORDER BY rank, (path ~ '(^|/)tests?/') , length(path) LIMIT %(l)s""",
            {"r": self.slug, "q": ident, "n": last, "l": limit}).fetchall()
        if rows:
            return rows
        return conn.execute(
            """SELECT key, kind, qualname, path, start_line, end_line, signature, doc, body_sha256, 5
               FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND kind <> 'module'
                 AND lower(qualname) %% lower(%s)
               ORDER BY similarity(lower(qualname), lower(%s)) DESC LIMIT %s""",
            (self.slug, ident, ident, limit)).fetchall()

    def neighbours(self, conn, key: str, cap: int = 8) -> dict[str, list[tuple]]:
        callers = conn.execute(
            """SELECT coalesce(s.qualname, e.src), coalesce(s.path, substr(e.src, 6)), e.line, e.kind, e.src
               FROM code.edges e LEFT JOIN code.symbols s ON s.repo=e.repo AND s.key=e.src AND s.valid_to IS NULL
               WHERE e.repo=%s AND e.dst=%s AND e.kind IN ('calls','references','implements')
               ORDER BY (coalesce(s.path, substr(e.src, 6)) ~ '(^|/)tests?/'), e.path, e.line""",
            (self.slug, key)).fetchall()
        callees = conn.execute(
            """SELECT s.qualname, s.path, s.start_line, e.kind FROM code.edges e
               JOIN code.symbols s ON s.repo=e.repo AND s.key=e.dst AND s.valid_to IS NULL
               WHERE e.repo=%s AND e.src=%s AND e.kind IN ('calls','implements') ORDER BY e.line LIMIT %s""",
            (self.slug, key, cap)).fetchall()
        imported_in = sorted({c[1] for c in callers if str(c[0]).startswith("file:") and not TEST_PATH.search(c[1] or "")})
        real = [c for c in callers if not str(c[0]).startswith("file:")]
        prod = [c for c in real if not TEST_PATH.search(c[1] or "")]
        tests = [c for c in callers if TEST_PATH.search(c[1] or "")]
        return {"callers": prod, "tests": tests, "callees": callees, "imported_in": imported_in}

    # ------------------------------------------------------------------ evidence
    def evidence(self, path: str, start: int, end: int, symbol: str | None, indexed_sha: str | None) -> dict:
        f = self.root / path
        try:
            lines = f.read_text(errors="replace").splitlines()
        except OSError:
            return {"status": "missing", "lines": []}
        cand = attach_candidate_proof({"path": path, "line": start, "symbol": symbol,
                                       "edit_range": {"start_line": start, "end_line": end, "kind": "symbol"}}, lines)
        body = "\n".join(lines[start - 1 : end])
        status = "fresh" if indexed_sha is None or sha256_text(body) == indexed_sha else "stale"
        if status == "stale" and symbol:
            # cheap relocation: the def/class line moved within the file
            name = symbol.split(".")[-1]
            for i, l in enumerate(lines, start=1):
                if re.match(rf"\s*(async\s+def|def|class)\s+{re.escape(name)}\b", l):
                    status = f"moved→{i}"
                    break
        return {"status": status, "evidence_id": cand["evidence_id"], "range_sha256": cand["range_sha256"], "lines": lines}

    # ------------------------------------------------------------------ ranking (shared by eval)
    def rank(self, query: str, k: int = 50, rerank: bool = True, dense: bool = True) -> tuple[str, list[Hit]]:
        intent = classify(query)
        with connect() as conn:
            if intent == "callers":
                hits: list[Hit] = []
                for ident in intent_identifiers(query)[:2]:
                    rows = self.find_symbols(conn, ident, limit=1)
                    if rows:
                        nb = self.neighbours(conn, rows[0][0], cap=50)
                        hits += [Hit(c[4], 1.0, ["callers"]) for c in nb["callers"]]
                if hits:
                    return intent, hits[:k]
                intent = "search"
            if intent in ("definition", "trace"):
                rows = []
                for ident in intent_identifiers(query)[:3]:
                    rows += self.find_symbols(conn, ident, limit=5)
                if rows:
                    return intent, [Hit(r[0], 1.0, ["symbol"]) for r in rows][:k]
                intent = "search"
            return intent, self._search_hits(conn, query, k, rerank=rerank, dense=dense)

    def _keys_for_qualnames(self, conn, qualnames: list[str]) -> list[str]:
        rows = conn.execute("SELECT qualname, key FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND qualname = ANY(%s)",
                            (self.slug, qualnames)).fetchall()
        m: dict[str, str] = {}
        for q, kk in rows:
            m.setdefault(q, kk)
        return [m[q] for q in qualnames if q in m]

    # ------------------------------------------------------------------ main entry
    def query(self, query: str, budget_chars: int = 6000, k: int = 8, seen: dict | None = None,
              auto_sync: bool = False) -> str:
        if auto_sync:
            from .sync import synchronize
            res = synchronize(self.slug, self.root)
            self.active_generation = res.generation
        else:
            with connect() as conn:
                row = conn.execute("SELECT active_generation FROM code.repos WHERE slug=%s", (self.slug,)).fetchone()
                if row:
                    self.active_generation = int(row[0] or 0)
        handle = _SEEN.set(seen)
        try:
            return self._query(query, budget_chars, k)
        finally:
            _SEEN.reset(handle)

    def _classify_with_system1(self, query: str) -> str:
        intent = classify(query)
        if intent != "search" or os.getenv("BRAIN_SYS1_SEARCH", "0") != "1":   # off: +770 ms, 0 of 8 intents changed (EVAL.md 2026-12-13)
            return intent
        try:
            from ..system1.engine import get_engine
            eng = get_engine()
            if not eng.config.get("enabled", True):
                return intent
            res = eng.predict(query, available_context=f"repo={self.slug}", task_type="routing")
            if res.get("fallback_used") or res.get("requires_escalation"):
                return intent
            s1_int = res.get("intent")
            if s1_int == "GRAPH_QUERY" and intent_identifiers(query):
                if re.search(r"\b(break|impact|depend|affect|test)\b", query, re.I):
                    return "impact"
                if re.search(r"\b(call|use|refer|import|caller|usage)\b", query, re.I):
                    return "callers"
                return "definition"
            if s1_int == "GRAPH_TRAVERSAL" and intent_identifiers(query):
                return "impact"
        except Exception:
            pass
        return intent

    def _query(self, query: str, budget_chars: int, k: int) -> str:
        t0 = time.perf_counter()
        intent = self._classify_with_system1(query)
        out: list[str] = []
        with connect() as conn:
            if intent == "trace":
                body = self._trace(conn, query, k)
            elif intent == "callers":
                body = self._callers(conn, query, k)
            elif intent == "impact":
                body = self._impact(conn, query)
            elif intent == "changed":
                body = self._changed(conn, query)
            elif intent == "outline":
                body = self._outline(conn, query)
            elif intent == "subclasses":
                body = self._subclasses(conn, query)
            elif intent == "hotspots":
                body = self._hotspots(conn, query)
            elif intent == "definition":
                body = self._definition(conn, query, k)
                if not body:
                    intent, body = "search", self._search(conn, query, k)
            else:
                body = self._search(conn, query, k)
        ms = (time.perf_counter() - t0) * 1000
        out.append(f"code_context repo={self.slug} intent={intent} ({ms:.0f} ms)")
        out.extend(body or ["(no results)"])
        text = "\n".join(out)
        if len(text) > budget_chars:
            text = text[:budget_chars].rsplit("\n", 1)[0] + "\n… (truncated to budget; ask for a narrower query or a symbol)"
        return text

    # ------------------------------------------------------------------ intents
    def _fmt_symbol(self, conn, row, n: int, snippet_lines: int, with_neighbours: bool = True) -> list[str]:
        key, kind, qualname, path, start, end, sig, doc, body_sha = row[:9]
        ev = self.evidence(path, start, end, qualname, body_sha)
        sig = source_signature(ev.get("lines") or [], start, end) or sig
        lines = [f"[{n}] {kind} {qualname}  {path}:{start}-{end}  ev:{ev.get('evidence_id', '-')} {ev['status']}"]
        if sig:
            lines.append(f"    {sig}")
        if doc:
            lines.append(f"    \"{doc[:240]}\"")
        if with_neighbours:
            nb = self.neighbours(conn, key)
            if nb["callers"]:
                lines.append(f"    callers ({len(nb['callers'])}): " + " · ".join(
                    f"{c[0]} {c[1]}:{c[2]}" for c in nb["callers"][:6]) + (" …" if len(nb["callers"]) > 6 else ""))
            if nb["imported_in"]:
                lines.append(f"    imported in {len(nb['imported_in'])} files: " + " · ".join(nb["imported_in"][:4])
                             + (" …" if len(nb["imported_in"]) > 4 else ""))
            if nb["tests"]:
                tfiles = sorted({c[1] for c in nb["tests"]})
                lines.append(f"    tests ({len(nb['tests'])} refs in {len(tfiles)} files): " + " · ".join(tfiles[:4]))
            if nb["callees"]:
                lines.append("    calls: " + " · ".join(f"{c[0]}" for c in nb["callees"][:6]))
        src = ev.get("lines") or []
        if snippet_lines and src:
            seg = src[start - 1 : min(end, start - 1 + snippet_lines)]
            evid, seen = ev.get("evidence_id"), _SEEN.get()
            if seen is not None and evid and seg and seen["old"].get(evid, 0) >= len(seg):
                lines.append(f"    (lines {start}-{start + len(seg) - 1} were shown in this conversation minutes ago and are "
                             f"unchanged, ev:{evid}; Read them if they are no longer in context)")
                return lines
            lines.extend(f"    {start + i:>5}| {l}" for i, l in enumerate(seg))
            if end - start + 1 > snippet_lines:
                lines.append(f"    …     ({end - start + 1 - snippet_lines} more lines)")
            if seen is not None and evid:
                seen["new"][evid] = max(len(seg), seen["new"].get(evid, 0))
        return lines

    def _definition(self, conn, query: str, k: int) -> list[str]:
        out: list[str] = []
        n = 0
        for ident in intent_identifiers(query)[:3]:
            for row in self.find_symbols(conn, ident, limit=3):
                n += 1
                out += self._fmt_symbol(conn, row, n, snippet_lines=25 if n == 1 else 0)
                if n >= k:
                    return out
        return out

    def _callers(self, conn, query: str, k: int) -> list[str]:
        out: list[str] = []
        for ident in intent_identifiers(query)[:2]:
            rows = self.find_symbols(conn, ident, limit=1)
            if not rows:
                continue
            row = rows[0]
            out += self._fmt_symbol(conn, row, 1, snippet_lines=0, with_neighbours=False)
            nb = self.neighbours(conn, row[0], cap=50)
            out.append(f"  callers ({len(nb['callers'])} production, {len(nb['tests'])} test refs"
                       + (f", imported in {len(nb['imported_in'])} files" if nb["imported_in"] else "") + "):")
            for c in nb["callers"][: k * 3]:
                out.append(f"    {c[3]:<10} {c[0]}  {c[1]}:{c[2]}")
            if nb["tests"]:
                out.append("  tests: " + " · ".join(sorted({c[1] for c in nb["tests"]})[:8]))
        return out

    def dependents(self, conn, key: str, depth: int = 3, cap: int = 600) -> list[tuple]:
        """Reverse transitive closure over calls/references/implements (who depends on `key`), bounded."""
        return conn.execute(
            """WITH RECURSIVE dep(node, d) AS (
                 SELECT %(k)s::text, 0
                 UNION
                 SELECT e.src, dep.d + 1 FROM code.edges e JOIN dep ON e.dst = dep.node
                 WHERE e.repo = %(r)s AND e.kind IN ('calls','references','implements') AND dep.d < %(depth)s
                   AND e.src NOT LIKE 'file:%%')
               SELECT s.key, s.qualname, s.kind, s.path, s.start_line, min(dep.d) AS d
               FROM dep JOIN code.symbols s ON s.repo = %(r)s AND s.key = dep.node AND s.valid_to IS NULL
               WHERE dep.d > 0 GROUP BY s.key, s.qualname, s.kind, s.path, s.start_line
               ORDER BY d, s.path, s.start_line LIMIT %(cap)s""",
            {"k": key, "r": self.slug, "depth": depth, "cap": cap}).fetchall()

    def _impact(self, conn, query: str) -> list[str]:
        out: list[str] = []
        for ident in intent_identifiers(query)[:1]:
            rows = self.find_symbols(conn, ident, limit=1)
            if not rows:
                out.append(f"(no symbol matches {ident!r})")
                continue
            row = rows[0]
            out += self._fmt_symbol(conn, row, 1, snippet_lines=0, with_neighbours=False)
            deps = self.dependents(conn, row[0])
            prod = [d for d in deps if not TEST_PATH.search(d[3])]
            tests = [d for d in deps if TEST_PATH.search(d[3]) and d[2] in ("function", "method") and d[1].split(".")[-1].startswith("test")]
            direct = [d for d in prod if d[5] == 1]
            files = sorted({d[3] for d in prod})
            out.append(f"  direct dependents ({len(direct)}): " + " · ".join(f"{d[1]} {d[3]}:{d[4]}" for d in direct[:10])
                       + (" …" if len(direct) > 10 else ""))
            out.append(f"  transitive (≤3 hops): {len(prod)} symbols in {len(files)} files: " + ", ".join(files[:12]) + (" …" if len(files) > 12 else ""))
            cc = conn.execute(
                "SELECT substr(dst, 6), weight, count FROM code.edges WHERE repo=%s AND kind='cochanged' AND src=%s ORDER BY weight DESC LIMIT 6",
                (self.slug, f"file:{row[3]}")).fetchall()
            if cc:
                out.append("  usually changes together with (git): " + ", ".join(f"{p} ({n}×)" for p, _w, n in cc))
            from .coverage_map import covering_tests
            cov = covering_tests(conn, self.slug, row[3], row[4], row[5], self.root)
            if cov is not None:   # measured: the tests that actually executed its lines
                nodes, note = cov
                tfiles = sorted({n.split("::")[0] for n in nodes})
                out.append(f"  tests that execute it ({len(nodes)} in {len(tfiles)} files; {note}):")
                out += [f"    {n}" for n in nodes[:12]] + (["    …"] if len(nodes) > 12 else [])
                if nodes:
                    out.append("  run: pytest -q " + " ".join((nodes if len(nodes) <= 15 else tfiles)[:30]))
                if tests:
                    out.append(f"  (the call graph names {len(tests)} tests that reference it)")
            elif tests:
                node_ids = sorted({f"{t[3]}::{t[1].replace('.', '::')}" for t in tests})
                tfiles = sorted({t[3] for t in tests})
                out.append(f"  tests exercising it ({len(node_ids)} in {len(tfiles)} files):")
                out += [f"    {n}" for n in node_ids[:12]] + (["    …"] if len(node_ids) > 12 else [])
                cmd_targets = node_ids if len(node_ids) <= 15 else tfiles
                out.append("  run: pytest -q " + " ".join(cmd_targets[:30]))
            else:
                out.append("  tests exercising it: none found via the call graph. Consider adding one before changing it.")
        return out

    def _git(self, *args: str) -> str:
        import subprocess
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True).stdout

    def _base_rev(self, query: str) -> tuple[str | None, str]:
        m = re.search(r"\b([0-9a-f]{7,40})\b", query)
        if m and self._git("rev-parse", "--verify", "--quiet", m.group(1) + "^{commit}").strip():
            return m.group(1), m.group(1)
        m = re.search(r"\b(HEAD~\d+|HEAD\^+|main|master|origin/\S+)\b", query)
        if m:
            return m.group(1), m.group(1)
        when = None
        if re.search(r"\byesterday\b", query, re.I):
            when = "1 day ago"
        elif re.search(r"\blast week\b", query, re.I):
            when = "1 week ago"
        else:
            m = re.search(r"(\d+)\s*(hour|day|week)s?\s*ago", query, re.I) or re.search(r"\b(\d{4}-\d{2}-\d{2})\b", query)
            if m:
                when = m.group(0)
        if when:
            rev = self._git("rev-list", "-1", f"--before={when}", "HEAD").strip()
            return (rev or None), when
        return "HEAD", "the last commit (uncommitted changes)"

    def _changed(self, conn, query: str) -> list[str]:
        if not self._git("rev-parse", "--is-inside-work-tree").strip():
            return ["(this repo has no git history here)"]
        base, label = self._base_rev(query)
        if not base:
            return [f"(no commit before {label})"]
        diff = self._git("diff", "-U0", "--no-color", base, "--")
        hunks: dict[str, list[tuple[int, int]]] = {}
        cur = None
        for line in diff.splitlines():
            if line.startswith("+++ "):
                cur = line[6:] if line.startswith("+++ b/") else None
            elif line.startswith("@@") and cur:
                m = re.search(r"\+(\d+)(?:,(\d+))?", line)
                start, n = int(m.group(1)), int(m.group(2) or 1)
                hunks.setdefault(cur, []).append((start, start + max(n, 1) - 1))
        untracked = [p for p in self._git("ls-files", "--others", "--exclude-standard").splitlines() if p]
        out = [f"changed since {label} ({base[:12]}): {len(hunks)} files modified, {len(untracked)} untracked"]
        for path, ranges in sorted(hunks.items()):
            syms = []
            for a, b in ranges:
                rows = conn.execute(
                    """SELECT qualname, start_line, end_line FROM code.symbols WHERE repo=%s AND valid_to IS NULL AND path=%s
                         AND kind IN ('function','method','class') AND start_line <= %s AND end_line >= %s ORDER BY start_line""",
                    (self.slug, path, b, a)).fetchall()
                covered = [r for r in rows if a <= r[1] and r[2] <= b]
                if covered:  # hunk spans whole symbols: list the outermost ones
                    picked = [r for r in covered if not any(o is not r and o[1] <= r[1] and r[2] <= o[2] for o in covered)]
                else:        # narrow hunk inside a symbol: the innermost container
                    cont = [r for r in rows if r[1] <= a and b <= r[2]]
                    picked = [min(cont, key=lambda r: r[2] - r[1])] if cont else []
                for q, _s, _e in picked:
                    if q not in syms:
                        syms.append(q)
            lines_changed = sum(b - a + 1 for a, b in ranges)
            out.append(f"  {path}  (~{lines_changed} lines in {len(ranges)} hunks)" + (": " + ", ".join(syms[:10]) if syms else ""))
        if untracked:
            out.append("  untracked: " + ", ".join(untracked[:12]) + (" …" if len(untracked) > 12 else ""))
        return out

    def _outline(self, conn, query: str) -> list[str]:
        """Every class/function/method of a file with exact signature and line range (no file read needed)."""
        path = OUTLINE_RE.search(query).group(3).lstrip("./")
        rows = conn.execute(
            """SELECT key, kind, qualname, start_line, end_line, parent_key FROM code.symbols
               WHERE repo=%s AND valid_to IS NULL AND (path=%s OR path LIKE %s) AND kind IN ('class','function','method')
               ORDER BY path, start_line""", (self.slug, path, f"%/{path}")).fetchall()
        if not rows:
            return [f"(no indexed symbols in {path})"]
        real_path = conn.execute("SELECT path FROM code.symbols WHERE repo=%s AND key=%s", (self.slug, rows[0][0])).fetchone()[0]
        try:
            lines = (self.root / real_path).read_text(errors="replace").splitlines()
        except OSError:
            lines = []
        depth = {}
        out = [f"outline of {real_path} ({len(lines)} lines, {len(rows)} symbols):"]
        for key, kind, q, s_, e_, parent in rows:
            depth[key] = depth.get(parent, -1) + 1 if parent in depth else 0
            sig = source_signature(lines, s_, e_) or q
            out.append(f"{'  ' * depth[key]}{s_:>5}-{e_:<5} {sig}")
        return out

    def _hotspots(self, conn, query: str) -> list[str]:
        """Largest and most-called functions/methods (or classes), optionally under a path: where to look first in an
        unfamiliar area, and what a change would ripple through. Tests are left out of "largest"."""
        m = SCOPE_RE.search(query)
        scope = m.group(1).strip("`'\"").lstrip("./").rstrip("/") if m else ""
        like = f"%{scope}%" if scope else "%"
        kinds = ["class"] if re.search(r"\bclass(es)?\b", query, re.I) else ["function", "method"]
        size = bool(re.search(r"largest|biggest|longest|hot ?spot", query, re.I))
        calls = bool(re.search(r"called|used|referenced|depended|fan[- ]in|hot ?spot", query, re.I))
        out = [f"hotspots{' under ' + scope if scope else ''} ({' / '.join(kinds)}):"]
        if size:
            rows = conn.execute(
                "SELECT kind, qualname, path, start_line, end_line FROM code.symbols WHERE repo=%s AND valid_to IS NULL "
                "AND kind = ANY(%s) AND path LIKE %s AND path !~ %s ORDER BY end_line - start_line DESC, path LIMIT 10",
                (self.slug, kinds, like, TEST_PATH_SQL)).fetchall()
            out.append("  largest (lines):")
            out += [f"    {e - s + 1:>5}  {k} {q}  {p}:{s}-{e}" for k, q, p, s, e in rows] or ["    (none)"]
        if calls:
            rows = conn.execute(
                "SELECT s.kind, s.qualname, s.path, s.start_line, s.end_line, count(DISTINCT e.src) AS n FROM code.edges e "
                "JOIN code.symbols s ON s.repo = e.repo AND s.key = e.dst AND s.valid_to IS NULL "
                "WHERE e.repo=%s AND e.kind IN ('calls','references') AND s.kind = ANY(%s) AND s.path LIKE %s "
                "GROUP BY 1, 2, 3, 4, 5 ORDER BY n DESC, 3 LIMIT 10", (self.slug, kinds, like)).fetchall()
            out.append("  most called (distinct calling files/symbols):")
            out += [f"    {n:>5}  {k} {q}  {p}:{s}-{e}" for k, q, p, s, e, n in rows] or ["    (none)"]
        return out

    def _subclasses(self, conn, query: str) -> list[str]:
        out: list[str] = []
        for ident in intent_identifiers(query)[:1]:
            rows = self.find_symbols(conn, ident, limit=1)
            if not rows:
                return [f"(no symbol matches {ident!r})"]
            base = rows[0]
            subs = conn.execute(
                """WITH RECURSIVE sub(node, d) AS (
                     SELECT %(k)s::text, 0
                     UNION SELECT e.src, sub.d + 1 FROM code.edges e JOIN sub ON e.dst = sub.node
                     WHERE e.repo=%(r)s AND e.kind='implements' AND sub.d < 6)
                   SELECT s.qualname, s.path, s.start_line, min(sub.d) FROM sub JOIN code.symbols s
                     ON s.repo=%(r)s AND s.key=sub.node AND s.valid_to IS NULL
                   WHERE sub.d > 0 GROUP BY 1,2,3 ORDER BY 4, 2, 3""", {"k": base[0], "r": self.slug}).fetchall()
            out.append(f"{base[1]} {base[2]}  {base[3]}:{base[4]}-{base[5]}: {len(subs)} subclasses/implementations")
            out += [f"  {'  ' * (d - 1)}{q}  {p}:{ln}" for q, p, ln, d in subs]
        return out

    def _trace(self, conn, query: str, k: int) -> list[str]:
        out: list[str] = []
        targets = stack_trace_targets(self.root, query, k)
        if not targets:
            for path, line in FILE_LINE.findall(query)[:k]:
                targets.append({"path": path, "line": int(line)})
        for i, t in enumerate(targets[:k], start=1):
            row = conn.execute(
                """SELECT key, kind, qualname, path, start_line, end_line, signature, doc, body_sha256 FROM code.symbols
                   WHERE repo=%s AND valid_to IS NULL AND path=%s AND start_line <= %s AND end_line >= %s
                     AND kind IN ('function','method','class') ORDER BY end_line - start_line LIMIT 1""",
                (self.slug, t["path"], t["line"], t["line"])).fetchone()
            if row:
                out += self._fmt_symbol(conn, row, i, snippet_lines=20)
            else:
                out.append(f"[{i}] {t['path']}:{t['line']} (no indexed symbol encloses this line)")
        return out

    def _search(self, conn, query: str, k: int) -> list[str]:
        ranked = self._search_hits(conn, query, k)
        return self._format_hits(conn, ranked)

    def _search_hits(self, conn, query: str, k: int, rerank: bool = True, dense: bool = True) -> list[Hit]:
        hits: dict[str, Hit] = {}

        arm_top: dict[str, str] = {}

        def add(rank_list: list[str], weight: float, why: str):
            if rank_list:
                arm_top.setdefault(why, rank_list[0])
            for r, key in enumerate(rank_list):
                h = hits.setdefault(key, Hit(key))
                h.score += weight / (60 + r + 1)
                if why not in h.why and r < 20:
                    h.why.append(why)

        weights = arm_weights()

        def chunk_keys(chunk_ids: list[int]) -> list[str]:
            if not chunk_ids:
                return []
            by_id = dict(conn.execute("SELECT id, symbol_key FROM code.chunks WHERE id = ANY(%s)", (chunk_ids,)).fetchall())
            seen, keys = set(), []
            for cid in chunk_ids:
                key = by_id.get(cid)
                if key and key not in seen:
                    seen.add(key)
                    keys.append(key)
            return keys

        if weights.get("bm25"):
            idx = bm25(self.slug, self.active_generation)
            if idx is not None:
                add(chunk_keys([int(cid) for cid, _ in idx.search(query, 100)]), weights["bm25"], "bm25")
        if weights.get("dense") and dense:
            try:
                qv = query_vector(query)
                add(chunk_keys(dense_search(conn, self.slug, qv, 100)), weights["dense"], "dense")
            except Exception as e:  # no vectors yet / oMLX down -> lexical only
                conn.rollback()
                self._dense_error = str(e)
        for name in ("bm25s", "chargram"):
            if weights.get(name):
                arm = get_arm(name, self.slug)
                add(chunk_keys([int(cid) for cid, _ in arm.search(query, 100)]), weights[name], name)
        if weights.get("symbol"):
            for ident in identifiers(query)[:3]:
                add([r[0] for r in self.find_symbols(conn, ident, limit=10)], weights["symbol"], "symbol")
        if weights.get("ppr") and hits:
            seeds = {h.key: h.score for h in sorted(hits.values(), key=lambda h: -h.score)[:30]}
            pr = personalized_pagerank(neighbourhood(conn, self.slug, list(seeds)), seeds)
            add([kk for kk in pr if not kk.startswith("mem:")][:100], weights["ppr"], "ppr")
        ranked = sorted(hits.values(), key=lambda h: -h.score)
        w = rerank_weight() if rerank else 0.0
        if w > 0 and len(ranked) > 1:
            import os as _os
            agree = sum(1 for top in arm_top.values() if top == ranked[0].key)
            if _os.getenv("BRAIN_CODE_RERANK_ADAPTIVE", "1") == "1" and agree >= 2:
                ranked[0].why.append(f"consensus x{agree}")  # independent arms agree on #1: skip the reranker
            else:
                ranked = self._rerank(conn, query, ranked[:50], w) + ranked[50:]
        return ranked[:k]

    def _rerank(self, conn, query: str, pool: list[Hit], w: float) -> list[Hit]:
        """MDEMG sparse gate -> Qwen3-Reranker on the active set -> blend of min-max-normalised fused
        score and rerank score (MDEMG blended raw RRF ~0.01 with 0..1 rerank: fixed by normalising).
        Dropped candidates follow, damped x0.95 (MDEMG rerank.go tail rule)."""
        active, dropped = sparse_gate([(h.key, h.score) for h in pool], *gate_params())
        keys = [k for k, _ in active]
        texts = dict(conn.execute(
            """SELECT DISTINCT ON (symbol_key) symbol_key, text FROM code.chunks
               WHERE repo=%s AND valid_to IS NULL AND symbol_key = ANY(%s) ORDER BY symbol_key, start_line""",
            (self.slug, keys)).fetchall())
        try:
            rr = rerank_scores(query, [texts.get(k, k) for k in keys])
        except Exception as e:  # reranker down -> fused order
            self._rerank_error = str(e)
            return pool
        fused = [sc for _, sc in active]
        lo, hi = min(fused), max(fused)
        by_key = {h.key: h for h in pool}
        scored = []
        for (k, f), r in zip(active, rr):
            nf = (f - lo) / (hi - lo) if hi > lo else 1.0
            h = by_key[k]
            h.score = (1 - w) * nf + w * r
            h.why.append(f"rerank {r:.2f}")
            scored.append(h)
        scored.sort(key=lambda h: -h.score)
        floor = min((h.score for h in scored), default=0.0)
        tail = [by_key[k] for k, _ in dropped]
        for i, h in enumerate(tail):
            h.score = floor * 0.95 - i * 1e-6
        return scored + tail

    def _format_hits(self, conn, ranked: list[Hit]) -> list[str]:
        out: list[str] = []
        for n, h in enumerate(ranked, start=1):
            if h.key.startswith("file:"):
                path = h.key[5:]
                out.append(f"[{n}] file {path}  (why: {','.join(h.why)})")
                continue
            row = conn.execute(
                "SELECT key, kind, qualname, path, start_line, end_line, signature, doc, body_sha256 FROM code.symbols "
                "WHERE repo=%s AND key=%s AND valid_to IS NULL", (self.slug, h.key)).fetchone()
            if row:
                block = self._fmt_symbol(conn, row, n, snippet_lines=12 if n <= 2 else 0, with_neighbours=n <= 3)
                block[0] += f"  (why: {','.join(h.why)})"
                out += block
        return out
