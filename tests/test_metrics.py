"""Metrics against scikit-learn and against brute-force enumeration."""
import itertools

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from accept_audit import metrics as M


def _data(seed, n=300, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    s = rng.normal(size=n) + 0.6 * y
    if ties:
        s = np.round(s, 1)
    return y, s


@pytest.mark.parametrize("seed", range(5))
def test_ap_auroc_match_sklearn(seed):
    y, s = _data(seed)
    r = M.Ranked.make(s, y)
    assert np.isclose(M.ap(r)[0], average_precision_score(y, s), atol=1e-12)
    assert np.isclose(M.auroc(r)[0], roc_auc_score(y, s), atol=1e-12)
    w = np.random.default_rng(seed + 100).integers(0, 4, size=len(y)).astype(float)
    assert np.isclose(M.ap(r, w)[0], average_precision_score(y, s, sample_weight=w), atol=1e-12)
    assert np.isclose(M.auroc(r, w)[0], roc_auc_score(y, s, sample_weight=w), atol=1e-12)


def test_integer_weights_equal_duplication():
    y, s = _data(7, n=120)
    w = np.random.default_rng(1).integers(0, 3, size=len(y))
    yd, sd = np.repeat(y, w), np.repeat(s, w)
    r, rd = M.Ranked.make(s, y), M.Ranked.make(sd, yd)
    assert np.isclose(M.ap(r, w.astype(float))[0], M.ap(rd)[0])
    for a in (0.01, 0.05, 0.1, 0.33):
        b1, b2 = M.budget(r, a, w.astype(float)), M.budget(rd, a)
        for k in b1:
            assert np.isclose(b1[k][0], b2[k][0], equal_nan=True)


def test_missing_scores_ranked_last():
    y = np.array([1, 0, 1, 0, 0, 1])
    s = np.array([0.9, np.nan, 0.8, 0.1, np.nan, np.nan])
    r = M.Ranked.make(s, y)
    s2 = np.where(np.isnan(s), -1e9, s)
    assert np.isclose(M.ap(r)[0], average_precision_score(y, s2))


def test_budget_expected_value_under_random_tie_breaking():
    # tiny example: enumerate all orderings consistent with the scores
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    s = np.array([3, 3, 2, 2, 2, 2, 1, 1], dtype=float)
    r = M.Ranked.make(s, y)
    for k in range(1, 8):
        alpha = k / len(y)
        groups = [np.flatnonzero(s == v) for v in (3, 2, 1)]
        tot, cnt = 0.0, 0
        for perm in itertools.product(*[itertools.permutations(g) for g in groups]):
            order = np.concatenate([np.array(p) for p in perm])
            tot += y[order[:k]].sum()
            cnt += 1
        exp_tp = tot / cnt
        b = M.budget(r, alpha)
        assert np.isclose(b["precision"][0], exp_tp / k)
        assert np.isclose(b["capture"][0], exp_tp / y.sum())
        assert np.isclose(b["residual"][0], (y.sum() - exp_tp) / (len(y) - k))


def test_budget_identity_between_metrics():
    y, s = _data(3, n=500, ties=False)
    r = M.Ranked.make(s, y)
    n, m = len(y), y.sum()
    for a in (0.005, 0.01, 0.02, 0.05, 0.10):
        b = M.budget(r, a)
        k = int(np.ceil(a * n))
        tp = b["precision"][0] * k
        assert np.isclose(b["capture"][0], tp / m)
        assert np.isclose(b["residual"][0], (m - tp) / (n - k))


def test_bootstrap_weights_and_holm():
    mult = M.cluster_multiplicities(43, 1000, 1)
    assert mult.shape == (1000, 43) and np.all(mult.sum(axis=1) == 43)
    gi = np.random.default_rng(0).integers(0, 43, size=200)
    W = M.group_weights(mult, gi)
    assert W.shape == (1000, 200) and np.all(W[:, 0] == mult[:, gi[0]])
    assert np.allclose(M.holm([0.01, 0.04]), [0.02, 0.04])
    assert np.allclose(M.holm([0.04, 0.01]), [0.04, 0.02])
    assert np.allclose(M.holm([0.03, 0.02]), [0.04, 0.04])
    assert np.isnan(M.holm([np.nan, 0.03])[0]) and np.isclose(M.holm([np.nan, 0.03])[1], 0.03)


def test_bootstrap_p_value_and_ci():
    rng = np.random.default_rng(0)
    reps = rng.normal(0.5, 0.25, size=5000)
    lo, hi = M.percentile_ci(reps)
    assert lo < 0.5 < hi and lo > -0.1
    p = M.boot_p_two_sided(reps)
    assert 0.02 < p < 0.08  # z = 2 -> p ~ 0.046
    assert M.boot_p_two_sided(rng.normal(0, 1, size=5000)) > 0.5
