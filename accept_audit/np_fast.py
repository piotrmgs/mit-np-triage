# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Noise-free NP-onset variants (PROTOCOL §6.4, secondary analyses).

Both variants use the same definition of the score as the corrected local score,
r = sqrt(max_b |a2^(b)| / max_b |a4^(b)|), where y = a1 x + a2 x^2 + a3 x^3 + a4 x^4 are the two
branches through the anchor of {P_nl = 0} and P_nl collects the degree-2..4 terms of a holomorphic
polynomial P(z1, z2).  They differ from the released estimator only in how P is obtained:

* ``quad``  : P is the N -> infinity limit of the released weighted ridge least-squares fit
              (same basis, same weights, same ridge-to-sample ratio), computed with a tensor
              Gauss–Legendre rule on the cube instead of 600 random points.  No Monte-Carlo noise.
* ``taylor``: P is the holomorphic part of the fourth-order Taylor polynomial of g at the anchor,
              c_ij = (1 / i! j!) d^{i+j} g / dz1^i dz2^j (Wirtinger derivatives, exact autograd).
              No sampling, no radius, no ridge, no sampling-domain artefacts.

The branch coefficients are obtained in closed form (regular implicit-function expansion at the
node), which agrees with the released symbolic routine (``tests/test_np_fast.py``).
"""
from __future__ import annotations

from math import factorial
from typing import Dict, Tuple

import numpy as np

from . import config as C

# monomial order of the released design matrix: for i in 0..d: for j in 0..d-i
MONOS = [(i, j) for i in range(C.NP_DEGREE + 1) for j in range(C.NP_DEGREE + 1 - i)]
MONO_INDEX = {m: k for k, m in enumerate(MONOS)}


def branches_closed_form(c: Dict[Tuple[int, int], complex]):
    """Branch coefficients (a1..a4) of {sum_{2<=i+j<=4} c_ij x^i y^j = 0} through the origin.

    With y = x w:  q(w) + x c3(w) + x^2 r(w) = 0, where q, c3, r are the degree-2, -3, -4 forms
    evaluated at (1, w).  For a simple root u of q:
        a1 = u
        a2 = -c3(u) / q'(u)
        a3 = -[ q''(u) a2^2 / 2 + c3'(u) a2 + r(u) ] / q'(u)
        a4 = -[ q''(u) a2 a3 + c3'(u) a3 + c3''(u) a2^2 / 2 + r'(u) a2 ] / q'(u)
    Returns an array (n_branches, 4) of complex numbers (possibly empty).
    """
    g = lambda i, j: complex(c.get((i, j), 0.0))  # noqa: E731
    q = np.array([g(0, 2), g(1, 1), g(2, 0)], dtype=complex)                      # w^2, w, 1
    c3 = np.array([g(0, 3), g(1, 2), g(2, 1), g(3, 0)], dtype=complex)            # w^3..1
    r4 = np.array([g(0, 4), g(1, 3), g(2, 2), g(3, 1), g(4, 0)], dtype=complex)   # w^4..1
    if not np.all(np.isfinite(q)) or abs(q[0]) == 0.0:
        return np.zeros((0, 4), dtype=complex)
    roots = np.roots(q)
    dq, ddq = np.polyder(q), np.polyder(q, 2)
    dc3, ddc3 = np.polyder(c3), np.polyder(c3, 2)
    dr4 = np.polyder(r4)
    out = []
    for u in roots:
        qp = np.polyval(dq, u)
        if not np.isfinite(qp) or abs(qp) == 0.0:
            continue
        a2 = -np.polyval(c3, u) / qp
        a3 = -(0.5 * np.polyval(ddq, u) * a2 ** 2 + np.polyval(dc3, u) * a2 + np.polyval(r4, u)) / qp
        a4 = -(np.polyval(ddq, u) * a2 * a3 + np.polyval(dc3, u) * a3 + 0.5 * np.polyval(ddc3, u) * a2 ** 2
               + np.polyval(dr4, u) * a2) / qp
        out.append([u, a2, a3, a4])
    return np.asarray(out, dtype=complex).reshape(-1, 4)


def rdom_from_branches(br: np.ndarray) -> Tuple[float, float, float]:
    """(max|a2|, max|a4|, r) with the released rule: NaN unless both maxima are positive and finite."""
    if br.size == 0 or not np.all(np.isfinite(br)):
        return float("nan"), float("nan"), float("nan")
    c2, c4 = float(np.abs(br[:, 1]).max()), float(np.abs(br[:, 3]).max())
    if c2 > 0.0 and c4 > 0.0:
        return c2, c4, float(np.sqrt(c2 / max(c4, 1e-12)))
    return c2, c4, float("nan")


# ------------------------------------------------------------------------------------------
# Taylor variant
# ------------------------------------------------------------------------------------------
_W1 = 0.5 * np.array([1.0, 0.0, -1.0j, 0.0])   # d/dz1 = (d/dx1 - i d/dy1)/2 on (x1, x2, y1, y2)
_W2 = 0.5 * np.array([0.0, 1.0, 0.0, -1.0j])


def wirtinger_coeffs(d2: np.ndarray, d3: np.ndarray, d4: np.ndarray) -> Dict[Tuple[int, int], complex]:
    """Holomorphic Taylor coefficients c_ij, 2 <= i+j <= 4, from the real derivative tensors."""
    out: Dict[Tuple[int, int], complex] = {}
    for T in (d2, d3, d4):
        n = T.ndim
        for i in range(n + 1):
            j = n - i
            v = T.astype(complex)
            for _ in range(i):
                v = np.tensordot(v, _W1, axes=([0], [0]))
            for _ in range(j):
                v = np.tensordot(v, _W2, axes=([0], [0]))
            out[(i, j)] = complex(v) / (factorial(i) * factorial(j))
    return out


def rdom_taylor(jets) -> Dict[str, np.ndarray]:
    """Vectorised over anchors: ``jets`` = (d1, d2, d3, d4) from ``ScoreFn.jets_np``."""
    _, d2, d3, d4 = jets
    n = len(d2)
    res = {k: np.full(n, np.nan) for k in ("c2_taylor", "c4_taylor", "rdom_taylor")}
    for a in range(n):
        if not (np.all(np.isfinite(d2[a])) and np.all(np.isfinite(d3[a])) and np.all(np.isfinite(d4[a]))):
            continue
        c = wirtinger_coeffs(d2[a], d3[a], d4[a])
        res["c2_taylor"][a], res["c4_taylor"][a], res["rdom_taylor"][a] = rdom_from_branches(branches_closed_form(c))
    return res


# ------------------------------------------------------------------------------------------
# Quadrature (N -> infinity) variant of the released fit
# ------------------------------------------------------------------------------------------
def _gl_cube(delta: float, m: int = C.NP_QUAD_NODES):
    t, w = np.polynomial.legendre.leggauss(m)
    grids = np.meshgrid(t, t, t, t, indexing="ij")
    X = delta * np.stack([g.reshape(-1) for g in grids], axis=1)            # (m^4, 4) offsets
    W = np.einsum("i,j,k,l->ijkl", w, w, w, w).reshape(-1) / 16.0             # sums to 1 (uniform law)
    return X, W


def design(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    return np.stack([z1 ** i * z2 ** j for (i, j) in MONOS], axis=1)


def fit_population(fn, xstar: np.ndarray, delta: float = C.NP_DELTA, ridge: float = C.NP_RIDGE,
                   n_ref: int = C.NP_SAMPLES, m: int = C.NP_QUAD_NODES) -> Dict[Tuple[int, int], complex]:
    """N -> infinity limit of ``fit_polynomial_complex`` as used by the released pipeline.

    Released problem (N = n_ref points x_n uniform on the cube, w_n = max(min_h(|a_h|+b), 0) + 1e-9):
        min_c  sum_n w_n |A_n c - F_n|^2 + ridge ||c||^2 .
    Dividing by N and letting N -> infinity:  E[w |A c - F|^2] + (ridge / n_ref) ||c||^2 ,
    with the expectation evaluated by Gauss–Legendre quadrature.
    """
    xstar = np.asarray(xstar, dtype=np.float64).reshape(4)
    off, wq = _gl_cube(delta, m)
    X = xstar[None, :] + off
    F = fn.g_np(X) - float(fn.g_np(xstar[None, :])[0])
    wk = np.clip(np.maximum(fn.first_layer_margin_np(X), 0.0) + 1e-9, 1e-8, np.inf)
    z1 = off[:, 0] + 1j * off[:, 2]
    z2 = off[:, 1] + 1j * off[:, 3]
    A = design(z1, z2)
    sw = np.sqrt(wq * wk)
    Ar = np.vstack([sw[:, None] * A, np.sqrt(ridge / float(n_ref)) * np.eye(A.shape[1])])
    br = np.concatenate([sw * F.astype(complex), np.zeros(A.shape[1], dtype=complex)])
    coef, *_ = np.linalg.lstsq(Ar, br, rcond=None)
    return {mono: complex(coef[k]) for k, mono in enumerate(MONOS)}


def rdom_quad(fn, X: np.ndarray, delta: float = C.NP_DELTA) -> Dict[str, np.ndarray]:
    X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
    res = {k: np.full(len(X), np.nan) for k in ("c2_quad", "c4_quad", "rdom_quad")}
    for a in range(len(X)):
        c = fit_population(fn, X[a], delta=delta)
        nl = {k: v for k, v in c.items() if 2 <= k[0] + k[1] <= 4}
        res["c2_quad"][a], res["c4_quad"][a], res["rdom_quad"][a] = rdom_from_branches(branches_closed_form(nl))
    return res
