"""Golden cases from MDEMG internal/retrieval/gate_test.go (pinned 6aec4736)."""
import pytest

from brain.code.gate import percentile_linear, sparse_gate


def cands(*scores):
    return [(f"n{i}", s) for i, s in enumerate(scores)]


@pytest.mark.parametrize("q,want", [(0.0, 1), (0.25, 2), (0.5, 3), (0.75, 4), (1.0, 5)])
def test_percentile_linear_known_values(q, want):
    assert percentile_linear([1, 2, 3, 4, 5], q) == pytest.approx(want)


def test_percentile_cutoff_with_floor():
    active, dropped = sparse_gate(cands(10, 9, 8, 7, 6, 5, 4, 3, 2, 1), 0.95, 3, 20)
    assert len(active) == 3 and len(dropped) == 7 and {k for k, _ in active} == {"n0", "n1", "n2"}


def test_max_active_ceiling():
    active, dropped = sparse_gate(cands(*([5.0] * 30)), 0.95, 3, 10)
    assert len(active) == 10 and len(dropped) == 20


def test_no_floor_when_percentile_admits_enough():
    active, _ = sparse_gate(cands(10, 9, 8, 7, 6, 5, 4, 3, 2, 1), 0.50, 3, 20)
    assert len(active) == 5


def test_heavy_tail_realistic():
    scores = [12, 10, 9, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4, 3.8, 3.5, 3.2, 3, 2.8, 2.5, 2.3, 2.1, 2.0,
              1.8, 1.7, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]
    assert len(sparse_gate(cands(*scores), 0.98, 3, 20)[0]) == 3
    assert len(sparse_gate(cands(*scores), 0.95, 3, 20)[0]) == 3
    assert 10 <= len(sparse_gate(cands(*scores), 0.70, 3, 20)[0]) <= 16
