# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Ranking metrics with ties and weights, and patient-cluster bootstrap inference (PROTOCOL §8–9).

Conventions
-----------
* A score ranks anchors for audit: LARGER score = reviewed earlier.  Missing scores (NaN) are
  replaced by -inf, i.e. reviewed last and tied with each other.
* AUPRC is average precision, AP = sum_j (R_j - R_{j-1}) P_j over the distinct score values in
  decreasing order (identical to ``sklearn.metrics.average_precision_score``).
* Budget metrics at fraction alpha use k = ceil(alpha * n) reviewed anchors; if the k-th position
  falls inside a group of tied scores, the group contributes its expected number of errors under
  uniformly random tie-breaking.
* All metrics accept non-negative weights.  A cluster-bootstrap replicate is represented by integer
  weights (multiplicity of each anchor's patient group), which is equivalent to physically
  duplicating anchors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def clean_score(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64).copy()
    s[np.isnan(s)] = -np.inf
    return s


@dataclass
class Ranked:
    """A score prepared for repeated weighted evaluation."""

    order: np.ndarray       # indices sorting the score in decreasing order
    group_end: np.ndarray   # positions (in sorted order) that close a group of tied scores
    y_sorted: np.ndarray    # labels in sorted order (float)

    @staticmethod
    def make(score: np.ndarray, y: np.ndarray) -> "Ranked":
        s = clean_score(score)
        order = np.argsort(-s, kind="mergesort")
        ss = s[order]
        ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
        return Ranked(order=order, group_end=ends, y_sorted=np.asarray(y, dtype=np.float64)[order])


def _as2d(w: Optional[np.ndarray], n: int) -> np.ndarray:
    if w is None:
        return np.ones((1, n))
    w = np.asarray(w, dtype=np.float64)
    return w[None, :] if w.ndim == 1 else w


def ap(r: Ranked, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Average precision for each weight vector (rows of ``w``); NaN if no positive weight on y=1."""
    W = _as2d(w, len(r.order))[:, r.order]
    tp = np.cumsum(W * r.y_sorted[None, :], axis=1)[:, r.group_end]
    cnt = np.cumsum(W, axis=1)[:, r.group_end]
    tot = tp[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(cnt > 0, tp / cnt, 0.0)
        rec = tp / tot[:, None]
        out = (np.diff(np.concatenate([np.zeros((len(W), 1)), rec], axis=1), axis=1) * prec).sum(axis=1)
    out[~(tot > 0)] = np.nan
    return out


def auroc(r: Ranked, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Weighted AUROC with the usual 1/2 credit for ties; NaN if a class has zero weight."""
    W = _as2d(w, len(r.order))[:, r.order]
    cp = np.cumsum(W * r.y_sorted[None, :], axis=1)[:, r.group_end]
    cn = np.cumsum(W * (1.0 - r.y_sorted[None, :]), axis=1)[:, r.group_end]
    P, N = cp[:, -1], cn[:, -1]
    gp = np.diff(np.concatenate([np.zeros((len(W), 1)), cp], axis=1), axis=1)   # positive weight per tie group
    gn = np.diff(np.concatenate([np.zeros((len(W), 1)), cn], axis=1), axis=1)
    below = N[:, None] - cn                                                    # negatives ranked strictly lower
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (gp * (below + 0.5 * gn)).sum(axis=1) / (P * N)
    out[~((P > 0) & (N > 0))] = np.nan
    return out


def budget(r: Ranked, alpha: float, w: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """precision / capture / residual risk when the top ceil(alpha * n) anchors are reviewed."""
    W = _as2d(w, len(r.order))[:, r.order]
    tp = np.cumsum(W * r.y_sorted[None, :], axis=1)[:, r.group_end]
    cnt = np.cumsum(W, axis=1)[:, r.group_end]
    n, m = cnt[:, -1], tp[:, -1]
    k = np.ceil(alpha * n - 1e-9)
    k = np.minimum(np.maximum(k, 0.0), n)
    j = (cnt >= k[:, None] - 1e-9).argmax(axis=1)                # tie group that contains position k
    rows = np.arange(len(W))
    cnt_prev = np.where(j > 0, cnt[rows, np.maximum(j - 1, 0)], 0.0)
    tp_prev = np.where(j > 0, tp[rows, np.maximum(j - 1, 0)], 0.0)
    g_cnt = cnt[rows, j] - cnt_prev
    g_tp = tp[rows, j] - tp_prev
    with np.errstate(divide="ignore", invalid="ignore"):
        tpk = tp_prev + np.where(g_cnt > 0, (k - cnt_prev) * g_tp / g_cnt, 0.0)
        out = {
            "precision": np.where(k > 0, tpk / k, np.nan),
            "capture": np.where(m > 0, tpk / m, np.nan),
            "residual": np.where(n - k > 0, (m - tpk) / (n - k), np.nan),
        }
    return out


# ------------------------------------------------------------------------------------------
# cluster bootstrap
# ------------------------------------------------------------------------------------------
def cluster_multiplicities(n_groups: int, b: int, seed: int) -> np.ndarray:
    """(b, n_groups) multiplicities: each replicate draws n_groups groups with replacement."""
    rng = np.random.default_rng(int(seed))
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=int(b)).astype(np.float64)


def percentile_ci(reps: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    r = reps[np.isfinite(reps)]
    if len(r) < 10:
        return float("nan"), float("nan")
    lo, hi = np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def boot_p_two_sided(reps: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: theta = 0 obtained by inverting the percentile interval."""
    r = reps[np.isfinite(reps)]
    if len(r) < 10:
        return float("nan")
    b = len(r)
    lo = (np.sum(r <= 0.0) + 1.0) / (b + 1.0)
    hi = (np.sum(r >= 0.0) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * min(lo, hi)))


def bca_ci(theta: float, reps: np.ndarray, jack: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    """Bias-corrected and accelerated interval; ``jack`` = leave-one-cluster-out estimates."""
    from scipy.stats import norm

    r = reps[np.isfinite(reps)]
    jk = jack[np.isfinite(jack)]
    if len(r) < 10 or len(jk) < 3 or not np.isfinite(theta):
        return float("nan"), float("nan")
    prop = (np.sum(r < theta) + 0.5 * np.sum(r == theta)) / len(r)
    prop = min(max(prop, 1.0 / (len(r) + 1)), 1.0 - 1.0 / (len(r) + 1))
    z0 = norm.ppf(prop)
    d = jk.mean() - jk
    den = 6.0 * (np.sum(d ** 2) ** 1.5)
    a = float(np.sum(d ** 3) / den) if den > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(q)
        adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(float(np.percentile(r, 100 * adj)))
    return out[0], out[1]


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (NaN stays NaN and is not counted)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    m = len(idx)
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out.tolist()


def group_weights(mult: np.ndarray, group_idx: np.ndarray, base_w: Optional[np.ndarray] = None) -> np.ndarray:
    """Anchor weights (b, n) from group multiplicities (b, n_groups)."""
    W = mult[:, group_idx]
    if base_w is not None:
        W = W * np.asarray(base_w, dtype=np.float64)[None, :]
    return W


def jackknife_weights(n_groups: int, group_idx: np.ndarray) -> np.ndarray:
    """(n_groups, n) weights: row g leaves out patient group g."""
    return (group_idx[None, :] != np.arange(n_groups)[:, None]).astype(np.float64)


def ece_binary(y: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the class-1 probability, equal-width bins (released definition,
    src/find_up_real.py L1394, with the last bin closed on the right)."""
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (p1 >= bins[i]) & ((p1 < bins[i + 1]) if i < n_bins - 1 else (p1 <= bins[i + 1]))
        if m.any():
            e += abs(float(y[m].mean()) - float(p1[m].mean())) * float(m.mean())
    return float(e)
