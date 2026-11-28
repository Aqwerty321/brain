"""LongMemEval knowledge-update accuracy through brain's real memory layer (Hindsight extraction with the locked LLM,
then brain's reranker): when a later session updates a fact, does recall put the NEW value first?

Data: longmemeval_s_cleaned.json (already downloaded for the embedder bake-off), question_type "knowledge-update" (78);
a seeded sample of N. The S set gives each question about 50 sessions, most of them unrelated: realistic noise, and the
reason a question takes 10-15 minutes of local extraction. Each question gets its own scratch Hindsight bank (deleted
afterwards) holding its sessions' user turns (<= 8k chars each, see ingest), oldest first, stamped with the session date.

Scoring: the local LLM judges every recalled fact once: does it state the gold (updated) answer? Keyword overlap, used
before, could not tell "every two weeks" from the answer "every week", or "5-6 hours" from "10-12 hours". LongMemEval
itself grades with an LLM judge. hit@k: a fact judged yes is in the top k of
  hindsight   Hindsight's own order
  rerank      brain's cross-encoder order (what `recall` does)
  recency     rerank, then the newer of two near-equal facts first: recall's own rule (server.recency_factors, score
              x (1 + beta * (date rank - 0.5))), adopted only if it helps here and doesn't hurt the recall sets
The result file keeps every candidate (text, date, rerank score, judgment), so other betas re-score offline.

  python -m brain_eval.lme_ku --n 8 [--beta 0.15] [--record]
  python -m brain_eval.lme_ku --rescore results/lme_ku_<stamp>.json --betas 0,0.05,0.15,0.3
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
from .llm_bakeoff import HS

SESSION_CHARS = 8000
QUESTION_TIMEOUT_S = 900   # Hindsight extracts per chunk with the local LLM: a question that takes longer is scored as is


def _ts(date: str) -> str:
    d, _, rest = date.partition(" (")
    return d.replace("/", "-") + "T" + (rest.split(") ")[-1] if ") " in rest else "12:00") + ":00Z"


def live_ops(c: httpx.Client, bank: str) -> list[str]:
    out = []
    for status in ("pending", "processing"):
        r = c.get(f"/v1/default/banks/{bank}/operations", params={"status": status, "limit": 100})   # 100 is the cap
        r.raise_for_status()
        out += [o["operation_id"] for o in r.json().get("operations", [])]
    return out


def drop_bank(c: httpx.Client, bank: str, wait_s: float = 300) -> None:
    """Cancel the bank's unfinished operations, wait until none is still running, then delete the bank. Work left
    queued or running writes memory units into a bank that no longer exists (the first version asked for limit=200,
    which Hindsight answers with a 422 that read as "nothing queued", so it never cancelled anything)."""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        live = live_ops(c, bank)
        if not live:
            break
        for op in live:   # a processing one is cancelled cooperatively: it stops at its next step
            c.delete(f"/v1/default/banks/{bank}/operations/{op}")
        time.sleep(5)
    c.delete(f"/v1/default/banks/{bank}")


def sweep(c: httpx.Client, banks: list[str]) -> None:
    """Re-create and delete each scratch bank once more: a cancelled step that still wrote units after the delete
    leaves them under a bank id with no bank, which only a delete of a (re-created) bank removes."""
    for bank in banks:
        c.put(f"/v1/default/banks/{bank}", json={"name": bank}).raise_for_status()
        drop_bank(c, bank, wait_s=60)


def ingest(c: httpx.Client, bank: str, q: dict) -> int:
    c.put(f"/v1/default/banks/{bank}", json={"name": bank}).raise_for_status()
    ops = []
    for date, sess in sorted(zip(q["haystack_dates"], q["haystack_sessions"], strict=True), key=lambda x: x[0]):   # oldest first
        # the user's turns state the facts (and the update); the assistant's long replies are mostly bulk that makes
        # Hindsight extract dozens of chunks per session. Distractor user turns stay.
        text = "\n".join(f"user: {t['content']}" for t in sess if t["role"] == "user")[:SESSION_CHARS]
        if not text.strip():
            continue   # an assistant-only session: Hindsight rejects empty content (422)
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


def fact_date(r: dict) -> str:
    return r.get("mentioned_at") or r.get("occurred_start") or r.get("date") or ""


def order(cands: list[dict], scores: list[float], beta: float) -> list[int]:
    """Indices of `cands` best first: rerank score x the recency factor recall applies to memories
    (server.recency_factors: 1 + beta * (date rank - 0.5)). beta 0 is plain rerank order."""
    from brain.server import recency_factors
    factors = recency_factors([fact_date(r) or None for r in cands], beta)
    keyed = [(s * f, i) for i, (s, f) in enumerate(zip(scores, factors, strict=True))]
    return [i for _, i in sorted(keyed, key=lambda x: -x[0])]


JUDGE = """A memory store holds facts extracted from a user's past conversations. Some facts were later updated.

Question: {question}
Correct, up-to-date answer: {answer}
Retrieved fact: {fact}

Does the retrieved fact state the correct, up-to-date answer: the same value, not an older or a different one?
Reply with only yes or no."""


def judge(question: str, answer: str, fact: str) -> bool:
    """The local LLM (the locked extraction model, thinking off) decides whether one fact states the gold answer."""
    from brain.models import cfg
    llm = cfg()["extraction_llm"]
    body = {"model": llm["model"], "temperature": 0, "max_tokens": 5,
            "messages": [{"role": "user", "content": JUDGE.format(question=question, answer=answer, fact=fact[:1200])}],
            **llm.get("extra_body", {})}
    r = httpx.post(f"{cfg()['omlx']}/v1/chat/completions", json=body, timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip().lower().startswith("yes")


def hits(cands: list[dict], ranking: list[int]) -> dict[int, bool]:
    return {k: any(cands[i]["yes"] for i in ranking[:k]) for k in (1, 3)}


def score(per: list[dict], beta: float) -> dict:
    """hit@1 / hit@3 per ordering over the stored, judged candidates of each question (no Hindsight, no LLM)."""
    rows = []
    for row in per:
        cands = row["candidates"]
        s = [c["score"] for c in cands]
        rows.append({"hindsight": hits(cands, list(range(len(cands)))), "rerank": hits(cands, order(cands, s, 0.0)),
                     "recency": hits(cands, order(cands, s, beta))})
    n = len(rows) or 1
    return {name: {f"hit@{k}": round(sum(r[name][k] for r in rows) / n, 3) for k in (1, 3)}
            for name in ("hindsight", "rerank", "recency")}


def rescore(path: str, betas: list[float]) -> None:
    per = json.loads(open(path).read())["per_question"]
    for b in betas:
        print(json.dumps({"beta": b, "n": len(per), **score(per, b)}))


async def main_async(a) -> dict:
    from brain.jobs import pressure_ok, wait_for_normal
    data = [q for q in json.loads(LME.read_text()) if q["question_type"] == "knowledge-update"]
    sample = random.Random(a.seed).sample(data, min(a.n, len(data)))
    models = Models()
    c = httpx.Client(base_url=HS, timeout=600)   # Hindsight may be consolidating the previous question
    per, errors = [], []
    out_path = RESULTS / f"lme_ku_{time.strftime('%Y%m%d-%H%M%S')}.json"
    RESULTS.mkdir(exist_ok=True)
    used: list[str] = []
    try:
        run = time.strftime("%H%M%S")
        for q in sample:
            if not pressure_ok() and not wait_for_normal(1800):
                errors.append({"question": q["question"], "error": "memory pressure stayed critical: skipped"})
                continue
            bank = f"lme-ku-{run}-{q['question_id'][:8]}"   # unique per run: no stale queued work can attach
            used.append(bank)
            try:
                row = await one_question(c, models, bank, q)
            except Exception as e:   # one question's failure (a timeout) must not lose the others
                errors.append({"question": q["question"], "error": repr(e)[:300]})
                continue
            finally:
                drop_bank(c, bank)   # scratch eval bank
            per.append(row)
            print(json.dumps({"question": row["question"], "answer": row["answer"], "facts": len(row["candidates"]),
                              "judged_yes": sum(x["yes"] for x in row["candidates"]), **score([row], a.beta)}), flush=True)
            out_path.write_text(json.dumps({"partial": True, "per_question": per, "errors": errors}, indent=1))
    finally:
        await models.close()
        try:
            sweep(c, used)
        except Exception as e:
            errors.append({"question": "(sweep of the scratch banks)", "error": repr(e)[:300]})
    summary = score(per, a.beta)
    out = {"name": f"lme_ku n={len(per)} of {len(sample)} seed={a.seed} beta={a.beta}", "summary": summary, "per_question": per,
           "errors": errors}
    out_path.write_text(json.dumps(out, indent=1))
    if per and a.record:
        from brain.evals import record
        s = summary
        record([{"suite": "lme-ku", "set": f"LongMemEval-S knowledge-update, {len(per)} q (~50 sessions each, user turns; "
                                           f"LLM-judged; recency beta {a.beta})",
                 "result": " · ".join(f"{k} hit@1 {s[k]['hit@1']:.2f} hit@3 {s[k]['hit@3']:.2f}"
                                      for k in ("hindsight", "rerank", "recency")),
                 "latency": "-"}])
    return out


async def one_question(c: httpx.Client, models: Models, bank: str, q: dict) -> dict:
    ingest(c, bank, q)
    res = c.post(f"/v1/default/banks/{bank}/memories/recall", json={"query": q["question"], "max_tokens": 2000}).json()
    results = res.get("results", [])[:16]
    texts = [r["text"] for r in results]
    scores = await models.rerank(q["question"], [t[:800] for t in texts]) if texts else []
    cands = [{"text": r["text"], "date": fact_date(r), "score": round(s, 5), "yes": judge(q["question"], str(q["answer"]), r["text"])}
             for r, s in zip(results, scores, strict=True)]   # Hindsight's order, judged once each
    return {"question": q["question"], "answer": str(q["answer"]), "candidates": cands}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--record", action="store_true", help="append the result to EVAL.md's self-eval table")
    ap.add_argument("--rescore", help="a result file: score its stored candidates at --betas instead of running")
    ap.add_argument("--betas", default="0,0.05,0.1,0.15,0.3")
    ap.add_argument("--sweep", nargs="+", metavar="BANK", help="re-create and delete leftover scratch banks (lme-ku-* only)")
    a = ap.parse_args()
    if a.rescore:
        rescore(a.rescore, [float(b) for b in a.betas.split(",")])
        return
    if a.sweep:
        if bad := [b for b in a.sweep if not b.startswith("lme-ku-")]:
            raise SystemExit(f"refusing to sweep banks that are not lme-ku scratch banks: {bad}")
        sweep(httpx.Client(base_url=HS, timeout=600), a.sweep)
        return
    out = asyncio.run(main_async(a))
    print(json.dumps({"name": out["name"], "summary": out["summary"]}))


if __name__ == "__main__":
    main()
