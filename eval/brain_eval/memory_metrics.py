"""Harder memory metrics from cached LongMemEval embeddings (no re-embedding of the corpus):
  global      each question retrieves from ALL user turns of the subset (cross-history distractors),
              session-level recall@10 / nDCG@10 / MRR
  ku_recency  knowledge-update questions: among the answer sessions retrieved in the global top-50,
              is the NEWEST (by haystack date) ranked above the older ones? (stale-vs-current proxy;
              pure similarity has no notion of time, so this is the baseline any temporal fix must beat)
Usage: python -m brain_eval.memory_metrics qwen3-embed-0.6b-8bit [more models]  (needs oMLX for 60 query embeds)"""
from __future__ import annotations

import sys
from datetime import datetime

import numpy as np

from . import omlx
from .bakeoff import MEMORY_INSTRUCTION, RESULTS, lme_rounds, lme_subset, score_rows


def _date(s: str) -> datetime:
    return datetime.strptime(s.split(" (")[0], "%Y/%m/%d")


def main() -> None:
    sub = lme_subset()
    texts, sids = lme_rounds(sub)
    sid_arr = np.array(sids)
    date_of = {}
    for q in sub:
        for sid, d in zip(q["haystack_session_ids"], q["haystack_dates"]):
            date_of[sid] = _date(d)
    for model in sys.argv[1:]:
        doc = np.load(RESULTS / f"emb_lme_{model}.npy")
        qv = omlx.embed_queries(model, [q["question"] for q in sub], instruction=MEMORY_INSTRUCTION)
        for d in sorted({doc.shape[1], 1024}, reverse=True):
            if d > doc.shape[1]:
                continue
            D = doc[:, :d] / np.linalg.norm(doc[:, :d], axis=1, keepdims=True)
            Q = qv[:, :d] / np.linalg.norm(qv[:, :d], axis=1, keepdims=True)
            sims = Q @ D.T
            ranked, ku_ok, ku_n = [], 0, 0
            for qi, q in enumerate(sub):
                order = np.argsort(-sims[qi])[:600]
                seen, sess = set(), []
                for i in order:
                    s = sids[i]
                    if s not in seen:
                        seen.add(s)
                        sess.append(s)
                ranked.append(sess)
                if q["question_type"] == "knowledge-update" and len(q["answer_session_ids"]) >= 2:
                    got = [s for s in sess[:50] if s in set(q["answer_session_ids"])]
                    if len(got) >= 2:
                        ku_n += 1
                        newest = max(got, key=lambda s: date_of.get(s, datetime.min))
                        ku_ok += got[0] == newest
            rows = [{"type": q["question_type"], "relevant": q["answer_session_ids"]} for q in sub]
            m = score_rows(rows, ranked)
            print(f"{model}:{d} global r@10 {m['all']['recall@10']:.3f} nDCG {m['all']['ndcg@10']:.3f} MRR {m['all']['mrr']:.3f} | "
                  f"KU r@10 {m['knowledge-update']['recall@10']:.3f} | KU newest-ranked-first {ku_ok}/{ku_n}", flush=True)


if __name__ == "__main__":
    main()
