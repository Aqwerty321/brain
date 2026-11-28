"""LongMemEval knowledge-update accuracy through brain's real memory layer (Hindsight extraction with the locked LLM,
then brain's reranker): when a later session updates a fact, does recall put the NEW value first?

Data: longmemeval_oracle.json (already downloaded for the embedder bake-off), question_type "knowledge-update" (78);
a seeded sample of N. Each question gets its own scratch Hindsight bank (deleted afterwards) holding only that
question's evidence sessions, oldest first, each stamped with its session date. Scoring: the gold (updated) answer is
found among the top-k recalled facts (keyword overlap, as in the extraction bake-off).
  hindsight   Hindsight's own order
  rerank      brain's cross-encoder order (what `recall` does)
  recency     rerank, then the newer of two near-equal facts first (score x (1 + beta * date rank)): the candidate
              "selected vs superseded" rule for facts, adopted only if it helps here and doesn't hurt the recall sets

  python -m brain_eval.lme_ku --n 10 [--beta 0.15]   (user turns only, <= 8k chars per session: see ingest)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import httpx

from brain.models import Models

from .bakeoff import LME, RESULTS
from .llm_bakeoff import HS, answer_hit

SESSION_CHARS = 8000
QUESTION_TIMEOUT_S = 900   # Hindsight extracts per chunk with the local LLM: a question that takes longer is scored as is


def _ts(date: str) -> str:
    d, _, rest = date.partition(" (")
    return d.replace("/", "-") + "T" + (rest.split(") ")[-1] if ") " in rest else "12:00") + ":00Z"


def drop_bank(c: httpx.Client, bank: str) -> None:
    """Cancel the bank's unfinished operations, then delete it: deleting a bank leaves its queued extraction work in
    Hindsight's queue, and a bank recreated under the same name picks it back up."""
    for _ in range(5):
        ops = c.get(f"/v1/default/banks/{bank}/operations", params={"limit": 200}).json().get("operations", [])
        live = [o["operation_id"] for o in ops if o["status"] in ("pending", "processing")]
        if not live:
            break
        for op in live:
            c.delete(f"/v1/default/banks/{bank}/operations/{op}")
    c.delete(f"/v1/default/banks/{bank}")


def ingest(c: httpx.Client, bank: str, q: dict) -> int:
    c.put(f"/v1/default/banks/{bank}", json={"name": bank}).raise_for_status()
    ops = []
    for date, sess in sorted(zip(q["haystack_dates"], q["haystack_sessions"], strict=True), key=lambda x: x[0]):   # oldest first
        # the user's turns state the facts (and the update); the assistant's long replies are mostly bulk that makes
        # Hindsight extract dozens of chunks per session. Distractor user turns stay.
        text = "\n".join(f"user: {t['content']}" for t in sess if t["role"] == "user")[:SESSION_CHARS]
        item = {"content": text, "context": "conversation", "timestamp": _ts(date)}
        r = c.post(f"/v1/default/banks/{bank}/memories", json={"items": [item], "async": True})
        r.raise_for_status()
        ops.append(r.json().get("operation_id"))
    done, t0 = set(), time.time()
    while len(done) < len(ops) and time.time() - t0 < QUESTION_TIMEOUT_S:
        for op in ops:
            if op not in done and c.get(f"/v1/default/banks/{bank}/operations/{op}").json().get("status") in (
                    "completed", "failed", "cancelled", "not_found"):
                done.add(op)
        time.sleep(3)
    return len(done)


def order(results: list[dict], scores: list[float], beta: float) -> list[dict]:
    dated = sorted({r.get("mentioned_at") or r.get("occurred_start") or "" for r in results})
    rank = {d: (i / max(1, len(dated) - 1)) for i, d in enumerate(dated)}
    keyed = [(s * (1 + beta * rank.get(r.get("mentioned_at") or r.get("occurred_start") or "", 0)), i) for i, (r, s) in
             enumerate(zip(results, scores, strict=True))]
    return [results[i] for _, i in sorted(keyed, key=lambda x: -x[0])]


async def main_async(a) -> dict:
    from brain.jobs import pressure_ok, wait_for_normal
    data = [q for q in json.loads(LME.read_text()) if q["question_type"] == "knowledge-update"]
    sample = random.Random(a.seed).sample(data, min(a.n, len(data)))
    models = Models()
    c = httpx.Client(base_url=HS, timeout=600)   # Hindsight may be consolidating the previous question
    per, errors = [], []
    out_path = RESULTS / f"lme_ku_{time.strftime('%Y%m%d-%H%M%S')}.json"
    RESULTS.mkdir(exist_ok=True)
    try:
        run = time.strftime("%H%M%S")
        for q in sample:
            if not pressure_ok() and not wait_for_normal(1800):
                errors.append({"question": q["question"], "error": "memory pressure stayed critical: skipped"})
                continue
            bank = f"lme-ku-{run}-{q['question_id'][:8]}"   # unique per run: no stale queued work can attach
            try:
                row = await one_question(c, models, bank, q, a.beta)
            except Exception as e:   # one question's failure (a timeout) must not lose the others
                errors.append({"question": q["question"], "error": repr(e)[:300]})
                continue
            finally:
                drop_bank(c, bank)   # scratch eval bank
            per.append(row)
            print(json.dumps({k: row[k] for k in ("question", "hindsight", "rerank", "recency")}), flush=True)
            out_path.write_text(json.dumps({"partial": True, "per_question": per, "errors": errors}, indent=1))
    finally:
        await models.close()
    n = len(per) or 1
    summary = {name: {f"hit@{k}": round(sum(r[name][k] for r in per) / n, 3) for k in (1, 3)}
               for name in ("hindsight", "rerank", "recency")}
    out = {"name": f"lme_ku n={len(per)} of {len(sample)} seed={a.seed} beta={a.beta}", "summary": summary, "per_question": per,
           "errors": errors}
    out_path.write_text(json.dumps(out, indent=1))
    if per and a.record:
        from brain.evals import record
        s = summary
        record([{"suite": "lme-ku", "set": f"LongMemEval knowledge-update, {len(per)} q (oracle, user turns)",
                 "result": " · ".join(f"{k} hit@1 {s[k]['hit@1']:.2f} hit@3 {s[k]['hit@3']:.2f}"
                                      for k in ("hindsight", "rerank", "recency")),
                 "latency": "-"}])
    return out


async def one_question(c: httpx.Client, models: Models, bank: str, q: dict, beta: float) -> dict:
    ingest(c, bank, q)
    res = c.post(f"/v1/default/banks/{bank}/memories/recall", json={"query": q["question"], "max_tokens": 2000}).json()
    results = res.get("results", [])[:16]
    texts = [r["text"] for r in results]
    scores = await models.rerank(q["question"], [t[:800] for t in texts]) if texts else []
    reranked = [r for _, r in sorted(zip(scores, results, strict=True), key=lambda x: -x[0])]
    recency = order(results, scores, beta)
    row = {"question": q["question"], "answer": str(q["answer"]), "facts": len(results)}
    for name, lst in (("hindsight", results), ("rerank", reranked), ("recency", recency)):
        tops = [r["text"] for r in lst]
        row[name] = {k: answer_hit(str(q["answer"]), tops[:k]) for k in (1, 3)}
    row["top3_rerank"] = [r["text"][:160] for r in reranked[:3]]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--record", action="store_true", help="append the result to EVAL.md's self-eval table")
    a = ap.parse_args()
    out = asyncio.run(main_async(a))
    print(json.dumps({"name": out["name"], "summary": out["summary"]}))


if __name__ == "__main__":
    main()
