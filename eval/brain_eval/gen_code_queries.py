"""Generate the code eval set (query -> ground-truth symbol keys) from a SCIP graph.

types:
  locate        LLM writes a natural question for one function/method/class WITHOUT its identifiers
  handled       LLM writes a "where is ... handled/checked/validated" question for code with error handling
  callers       templated "what calls X" -> GT = production caller symbols (from SCIP call edges)
  symbol        templated "where is `Qualified.name` defined" (realistic identifier lookups)
Deterministic sampling (seeded); the generator model is recorded per row.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from graphkv_core.scip_reader import read_graph

from brain.code.chunker import qualified_name
from .omlx import chat_json

SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}
LOCATE_PROMPT = """You are writing evaluation questions for a code search engine over the "{project}" repository.
Below is one piece of code from {path}. Write ONE natural question a developer working on this repo might ask
when they need to find exactly this code. Rules:
- Describe behaviour/purpose, do NOT use any identifier from the code (no function, class, variable or file names).
- One sentence, under 25 words. No preamble.

```
{code}
```"""
HANDLED_PROMPT = """You are writing evaluation questions for a code search engine over the "{project}" repository.
Below is code from {path} that checks or handles an error/edge case. Write ONE question of the form
"Where is <situation> handled/checked/rejected?" that this code answers. Rules:
- Describe the situation in plain words; do NOT use identifiers from the code (no function/class/variable/file names).
- One sentence, under 25 words.

```
{code}
```"""
HANDLING_RE = re.compile(r"\b(raise|except|assert)\b|if .*(is None|not |< 0|<= 0|> len)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3.5-9b-4bit")
    ap.add_argument("--prefix", default="strata/", help="production code path prefix")
    ap.add_argument("--n-locate", type=int, default=75)
    ap.add_argument("--n-handled", type=int, default=40)
    ap.add_argument("--n-callers", type=int, default=35)
    ap.add_argument("--n-symbol", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    g = read_graph(a.index, project=a.project)
    src = Path(a.src)
    lines: dict[str, list[str]] = {}

    def code_of(s, cap=50):
        ls = lines.setdefault(s.path, (src / s.path).read_text(errors="replace").splitlines())
        return "\n".join(ls[s.start_line - 1 : min(s.end_line, s.start_line - 1 + cap)])

    prod = [s for s in g.symbols.values()
            if s.path.startswith(a.prefix) and s.kind in ("function", "method", "class")
            and s.end_line - s.start_line >= 4 and not s.name.startswith("__")]
    rng.shuffle(prod)
    per_file: dict[str, int] = defaultdict(int)

    def take(pool, n, pred=lambda s: True, per_file_cap=2):
        out = []
        for s in pool:
            if len(out) >= n:
                break
            if per_file[s.path] >= per_file_cap or not pred(s):
                continue
            per_file[s.path] += 1
            out.append(s)
        return out

    rows, used = [], set()

    def gen(kind, s, prompt):
        code = code_of(s)
        idents = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", s.name + " " + qualified_name(g, s.key))}
        for attempt in range(3):
            msg = prompt.format(project=a.project, path=s.path, code=code)
            out, meta = chat_json(a.model, [{"role": "user", "content": msg}], SCHEMA, max_tokens=120, temperature=0.3 + 0.2 * attempt)
            q = (out or {}).get("question", "").strip()
            if q and not any(i in q.lower() for i in idents):
                rows.append({"id": f"{kind}-{len(rows):03d}", "type": kind, "query": q, "relevant": [s.key],
                             "meta": {"path": s.path, "symbol": qualified_name(g, s.key), "generator": a.model}})
                used.add(s.key)
                print(kind, "|", q, "|", qualified_name(g, s.key), flush=True)
                return
        print("SKIP (identifier leak / invalid)", kind, s.key, flush=True)

    for s in take(prod, a.n_handled, lambda s: bool(HANDLING_RE.search(code_of(s)))):
        gen("handled", s, HANDLED_PROMPT)
    for s in take([s for s in prod if s.key not in used], a.n_locate):
        gen("locate", s, LOCATE_PROMPT)

    # callers: production callers only (exclude tests/benchmarks), >= 2 distinct callers
    callers: dict[str, set[str]] = defaultdict(set)
    for e in g.edges:
        if e.kind == "calls" and e.path.startswith(a.prefix) and e.src in g.symbols:
            callers[e.dst].add(e.src)
    cands = [k for k, c in callers.items() if 2 <= len(c) <= 10 and k in g.symbols and g.symbols[k].path.startswith(a.prefix)
             and not g.symbols[k].name.startswith("_")]
    rng.shuffle(cands)
    for k in cands[: a.n_callers]:
        qn = qualified_name(g, k)
        rows.append({"id": f"callers-{len(rows):03d}", "type": "callers", "query": f"What calls `{qn}`?",
                     "relevant": sorted(callers[k]), "meta": {"path": g.symbols[k].path, "symbol": qn, "generator": "template"}})
    # symbol lookups
    sym_pool = [s for s in prod if s.key not in used and not s.name.startswith("_")]
    for s in sym_pool[: a.n_symbol]:
        qn = qualified_name(g, s.key)
        rows.append({"id": f"symbol-{len(rows):03d}", "type": "symbol", "query": f"Where is `{qn}` defined?",
                     "relevant": [s.key], "meta": {"path": s.path, "symbol": qn, "generator": "template"}})
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
