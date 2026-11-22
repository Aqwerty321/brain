import math
from brain_eval.metrics import dedup, hit_at_k, mrr, ndcg_at_k, percentile, recall_at_k


def test_metrics_basic():
    ranked = ["a", "b", "a", "c", "d"]
    assert dedup(ranked) == ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"c", "z"}, 3) == 0.5
    assert hit_at_k(ranked, {"d"}, 3) == 0.0 and hit_at_k(ranked, {"d"}, 4) == 1.0
    assert mrr(ranked, {"c"}) == 1 / 3
    assert ndcg_at_k(["x", "a"], {"a"}, 10) == 1 / math.log2(3)
    assert ndcg_at_k(["a", "x"], {"a"}, 10) == 1.0
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5
