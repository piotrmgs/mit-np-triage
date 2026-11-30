# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Baseline audit scores that need no local sampling (PROTOCOL §7).

All quantities are evaluated at the anchor in the standardised feature space R^4 with the
Euclidean metric, on the float64 calibrated logit g (``model_fn.ScoreFn``).  Columns hold the raw
quantity; the direction in which a quantity is used as an audit score is defined in
``scores.py`` (PROTOCOL Table 2), never here.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.special import expit

from . import config as C
from . import np_fast
from .model_fn import ScoreFn


# ------------------------------------------------------------------------------------------
# geometry of the calibrated logit
# ------------------------------------------------------------------------------------------
def _quad_root(c: np.ndarray, gn: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Smallest positive root t of  (kappa/2) t^2 + gn t - c = 0  (c >= 0, gn > 0).

    kappa -> 0 gives c/gn; no real root (kappa < 0, disc < 0) gives +inf.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = c / gn
        disc = 1.0 + 2.0 * kappa * c / (gn * gn)
        t = (gn / kappa) * (np.sqrt(np.maximum(disc, 0.0)) - 1.0)
        small = np.abs(kappa) * c <= 1e-12 * gn * gn
        t = np.where(small, d1, t)
        t = np.where(disc < 0.0, np.inf, t)
        t = np.where(gn > 0.0, t, np.inf)
    return t


def ray_distance(fn: ScoreFn, X: np.ndarray, g: np.ndarray, grad: np.ndarray, *, tmax: float = C.RAY_TMAX,
                 step: float = C.RAY_STEP, n_bisect: int = C.RAY_BISECT, batch: int = 2000) -> np.ndarray:
    """Distance to the first sign change of g along the steepest-descent ray of |g|.

    e = -sign(g) grad g / ||grad g||; coarse scan t = step, 2 step, ..., tmax, then bisection.
    +inf if no sign change up to ``tmax`` (censored) or if the gradient vanishes.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    s = np.sign(g)
    gn = np.linalg.norm(grad, axis=1)
    out = np.full(n, np.inf)
    out[s == 0] = 0.0
    ok = (s != 0) & (gn > 0) & np.isfinite(gn)
    e = np.zeros_like(X)
    e[ok] = -(s[ok] / gn[ok])[:, None] * grad[ok]
    ts = step * np.arange(1, int(round(tmax / step)) + 1)
    idx = np.flatnonzero(ok)
    for a in range(0, len(idx), batch):
        ii = idx[a:a + batch]
        P = X[ii][:, None, :] + ts[None, :, None] * e[ii][:, None, :]
        G = fn.g_np(P.reshape(-1, 4)).reshape(len(ii), len(ts))
        flip = (np.sign(G) != s[ii][:, None])
        has = flip.any(axis=1)
        k = flip.argmax(axis=1)
        j = ii[has]
        if len(j) == 0:
            continue
        hi = ts[k[has]]
        lo = hi - step
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            gm = fn.g_np(X[j] + mid[:, None] * e[j])
            fl = np.sign(gm) != s[j]
            hi = np.where(fl, mid, hi)
            lo = np.where(fl, lo, mid)
        out[j] = hi
    return out


def geometry_scores(fn: ScoreFn, X: np.ndarray) -> pd.DataFrame:
    X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
    g, G, H = fn.grad_hess_np(X)
    absg = np.abs(g)
    s = np.sign(g)
    gn = np.linalg.norm(G, axis=1)
    ev = np.linalg.eigvalsh(H)                                   # ascending
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.where(gn > 0, absg / gn, np.inf)
        gHg = np.einsum("ni,nij,nj->n", G, H, G) / (gn * gn)
    # Hessian of l(x) = -sign(g) g(x), which increases towards the decision boundary
    nu = np.where(s >= 0, -ev[:, 0], ev[:, -1])                  # lambda_max(-s H)
    kappa_e = -s * gHg                                           # curvature of l along its gradient
    return pd.DataFrame({
        "g": g,
        "conf": expit(-absg),                                    # 1 - p_max, no clipping
        "grad_norm": gn,
        "d1": d1,
        "hess_fro": np.sqrt((H * H).sum(axis=(1, 2))),
        "hess_spec": np.abs(ev).max(axis=1),
        "hess_trace_abs": np.abs(np.trace(H, axis1=1, axis2=2)),
        "curv_grad": np.abs(gHg),
        "d2_lb": _quad_root(absg, gn, nu),
        "d2_grad": _quad_root(absg, gn, kappa_e),
        "d_ray": ray_distance(fn, X, g, G),
        "absz1": np.hypot(X[:, 0], X[:, 2]),
        "xnorm": np.linalg.norm(X, axis=1),
    })


# ------------------------------------------------------------------------------------------
# linearised Laplace (GGN) logit variance — parameter-space Hessian
# ------------------------------------------------------------------------------------------
class Laplace:
    """Generalised Gauss–Newton Laplace approximation around the trained weights.

    Precision  Lambda = sum_n p_n (1 - p_n) J_n J_n^T + prior_prec I  over the training beats of the
    split (J_n = d g(x_n) / d theta, p_n = sigmoid(g(x_n)); Platt parameters held fixed), with
    prior_prec = n_train * weight_decay (the Gaussian prior implied by the L2 penalty of the released
    training loop for a summed log-likelihood).  Predictive logit variance v(x) = J(x) Lambda^-1 J(x)^T.
    """

    def __init__(self, fn: ScoreFn, X_train: np.ndarray, weight_decay: float = C.LAPLACE_WEIGHT_DECAY, batch: int = 4096):
        import scipy.linalg as sla

        self.fn = fn
        X_train = np.asarray(X_train, dtype=np.float64).reshape(-1, 4)
        P = fn.n_params
        Lam = np.zeros((P, P))
        for a in range(0, len(X_train), batch):
            xb = X_train[a:a + batch]
            J = fn.param_jac_np(xb)
            p = expit(fn.g_np(xb))
            Lam += (J * (p * (1.0 - p))[:, None]).T @ J
        self.prior_prec = float(len(X_train) * weight_decay)
        Lam[np.diag_indices(P)] += self.prior_prec
        self.chol = sla.cho_factor(Lam, lower=True)

    def logit_var(self, X: np.ndarray, batch: int = 4096) -> np.ndarray:
        import scipy.linalg as sla

        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        out = np.empty(len(X))
        for a in range(0, len(X), batch):
            J = self.fn.param_jac_np(X[a:a + batch])
            S = sla.cho_solve(self.chol, J.T)
            out[a:a + batch] = np.einsum("np,pn->n", J, S)
        return out


# ------------------------------------------------------------------------------------------
# model-free atypicality (fitted on the training records of the split only)
# ------------------------------------------------------------------------------------------
class Atypicality:
    def __init__(self, X_train: np.ndarray, y_train: np.ndarray, k: int = C.KNN_K):
        from sklearn.neighbors import NearestNeighbors

        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train).astype(int)
        self.mu = {c: X_train[y_train == c].mean(axis=0) for c in (0, 1)}
        R = np.concatenate([X_train[y_train == c] - self.mu[c] for c in (0, 1)])
        self.prec = np.linalg.pinv(R.T @ R / len(R))             # tied covariance, Moore–Penrose inverse
        self.k = int(k)
        self.nn_all = NearestNeighbors(n_neighbors=self.k).fit(X_train)
        self.nn_cls = {c: NearestNeighbors(n_neighbors=1).fit(X_train[y_train == c]) for c in (0, 1)}

    def scores(self, X: np.ndarray, pred: np.ndarray) -> Dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(pred).astype(int)
        md = np.stack([np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", X - self.mu[c], self.prec, X - self.mu[c]), 0.0))
                       for c in (0, 1)], axis=1)
        knn = self.nn_all.kneighbors(X)[0][:, -1]
        dc = np.stack([self.nn_cls[c].kneighbors(X)[0][:, 0] for c in (0, 1)], axis=1)
        d_pred = dc[np.arange(len(X)), pred]
        d_other = dc[np.arange(len(X)), 1 - pred]
        with np.errstate(divide="ignore", invalid="ignore"):
            distrust = np.where(d_other > 0, d_pred / d_other, np.inf)
            distrust = np.where((d_pred == 0) & (d_other == 0), 1.0, distrust)
        return {"maha": md.min(axis=1), "knn": knn, "distrust": distrust}


def cheap_scores(fn: ScoreFn, X: np.ndarray, pred: np.ndarray, lap: Laplace, aty: Atypicality, *,
                 with_np: bool = True) -> pd.DataFrame:
    """All sampling-free scores for the rows of X (one split)."""
    df = geometry_scores(fn, X)
    v = lap.logit_var(X)
    df["lap_var"] = v
    df["lap_conf"] = expit(-np.abs(df["g"].values) / np.sqrt(1.0 + np.pi * v / 8.0))
    for k, a in aty.scores(X, pred).items():
        df[k] = a
    if with_np:
        for k, a in np_fast.rdom_taylor(fn.jets_np(X)).items():
            df[k] = a
        for k, a in np_fast.rdom_quad(fn, X).items():
            df[k] = a
    return df
