"""Golden vectors copied from MDEMG internal/learning/service_test.go (pinned 6aec4736)."""
import pytest

from brain.learning import decayed_weight, hebbian_weight_update, path_prefix_similarity, phase_multiplier


@pytest.mark.parametrize("w,ai,aj,expected", [
    (0.5, 0.8, 0.6, 0.4657271175),   # basic update with default params
    (0.0, 0.5, 0.5, 0.0049999583),   # zero current weight
    (0.3, 1.0, 1.0, 0.3067917919),   # high activation strengthens weight
    (0.5, 0.0, 0.0, 0.4581758447),   # zero activation causes decay only
])
def test_hebbian_matches_mdemg(w, ai, aj, expected):
    assert hebbian_weight_update(w, ai, aj, eta=0.02, mu=0.01, wmin=0.0, wmax=1.0) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("n,expected", [(0, 2.0), (100, 1.0), (9999, 1.0), (10000, 0.5), (49999, 0.5), (50000, 0.25), (100000, 0.25)])
def test_phase_multiplier_matches_mdemg(n, expected):
    assert phase_multiplier(n) == expected


def test_path_prefix_similarity():
    assert path_prefix_similarity("strata/rigs/a.py", "strata/rigs/b.py") == 0.8
    assert path_prefix_similarity("strata/rigs/a.py", "strata/sim/b.py") == 0.5
    assert path_prefix_similarity("strata/a.py", "tests/b.py") == 0.0
    assert path_prefix_similarity("", "x") == 0.0


def test_decay_slower_with_evidence():
    assert decayed_weight(0.5, 0) == 0.5
    assert decayed_weight(0.5, 10, evidence=1) < decayed_weight(0.5, 10, evidence=9)
    assert decayed_weight(0.5, 10, evidence=1) == pytest.approx(0.5 * 0.95 ** 10)
