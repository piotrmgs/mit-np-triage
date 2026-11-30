# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Float64 functional form of the released classifier and its derivatives (PROTOCOL §4.3, §7).

``ScoreFn.g`` is the calibrated logit g(x) = A * (|c_1(x)| - |c_0(x)|) + B of the released
``SimpleComplexNet`` (two complex-linear layers, modReLU with fixed bias, modulus logits), written
as a pure function so that exact input derivatives up to fourth order and parameter Jacobians can
be taken with ``torch.func``.  It reproduces ``src.find_up_synthetic`` operation by operation.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from . import config as C

DT = torch.float64


def _forward_d(x: torch.Tensor, W1r, W1i, b1r, b1i, W2r, W2i, b2r, b2i, bias: float) -> torch.Tensor:
    """Raw logit difference d(x) = |c_1| - |c_0| for x[..., 4] = (Re z1, Re z2, Im z1, Im z2)."""
    xr, xi = x[..., :2], x[..., 2:]
    hr = xr @ W1r.T - xi @ W1i.T + b1r
    hi = xi @ W1r.T + xr @ W1i.T + b1i
    mag = torch.sqrt(torch.clamp(hr * hr + hi * hi, min=1e-9))
    shifted = mag + bias
    mask = (shifted > 0).to(x.dtype)
    sc = shifted / mag
    ar, ai = sc * hr * mask, sc * hi * mask
    orr = ar @ W2r.T - ai @ W2i.T + b2r
    oi = ai @ W2r.T + ar @ W2i.T + b2i
    mod = torch.sqrt(orr * orr + oi * oi + 1e-9)
    return mod[..., 1] - mod[..., 0]


PARAM_KEYS = ("fc1.weight_real", "fc1.weight_imag", "fc1.bias_real", "fc1.bias_imag",
              "fc2.weight_real", "fc2.weight_imag", "fc2.bias_real", "fc2.bias_imag")


class ScoreFn:
    """Calibrated logit of a trained model, evaluated in float64."""

    def __init__(self, state_dict: Dict[str, torch.Tensor], A: float, B: float, bias: float = C.MODRELU_BIAS):
        self.params = tuple(state_dict[k].detach().to(DT).clone() for k in PARAM_KEYS)
        # The released modrelu() converts the bias to a float32 tensor; use that exact value.
        self.A, self.B, self.bias = float(A), float(B), float(np.float32(bias))
        self.shapes = [tuple(p.shape) for p in self.params]
        self.sizes = [int(p.numel()) for p in self.params]
        self.n_params = int(sum(self.sizes))

    # ---- values -------------------------------------------------------------------------
    def d(self, x: torch.Tensor) -> torch.Tensor:
        return _forward_d(x, *self.params, self.bias)

    def g(self, x: torch.Tensor) -> torch.Tensor:
        return self.A * self.d(x) + self.B

    def g_np(self, X: np.ndarray, batch: int = 65536) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(X), batch):
                out[s:s + batch] = self.g(torch.from_numpy(X[s:s + batch])).numpy()
        return out

    def first_layer_margin_np(self, X: np.ndarray) -> np.ndarray:
        """min_h(|a_h(x)| + bias): the quantity used as least-squares weight by the released fit."""
        X = torch.from_numpy(np.asarray(X, dtype=np.float64).reshape(-1, 4))
        W1r, W1i, b1r, b1i = self.params[:4]
        with torch.no_grad():
            xr, xi = X[:, :2], X[:, 2:]
            hr = xr @ W1r.T - xi @ W1i.T + b1r
            hi = xi @ W1r.T + xr @ W1i.T + b1i
            mag = torch.sqrt(torch.clamp(hr * hr + hi * hi, min=1e-12))
            return (mag + self.bias).min(dim=1).values.numpy()

    def kink_distances_np(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Distance of each row of X to the nearest non-smooth set of g (PROTOCOL Amendment 2, A2.3).

        g is smooth except where a first-layer pre-activation vanishes: the activation is
        a -> a (1 + bias / max(|a|, 3.2e-5)), singular at a = 0.  For hidden unit h the set
        {a_h(x) = 0} is a complex line, i.e. a real 2-plane {M_h x = -c_h} in R^4 with
        M_h = [[p1, p2, -q1, -q2], [q1, q2, p1, p2]] for weights w_h = p + i q.

        Returns (d2, dinf), the minimum over the hidden units of
          d2   = |a_h(x)| / ||w_h||_2          (Euclidean distance; rows of M_h are orthogonal), and
          dinf = max_j |lam_j . b| / ||M_h^T lam_j||_1,  lam_j orthogonal to column j of M_h,
                 b = (Re a_h(x), Im a_h(x))   (exact sup-norm distance: LP duality, the dual optimum
                 is attained at a vertex of {lam : ||M_h^T lam||_1 <= 1}).
        The cube of half-width Delta around x contains a non-smooth point iff dinf <= Delta.
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        W1r, W1i, b1r, b1i = (p.numpy() for p in self.params[:4])
        xr, xi = X[:, :2], X[:, 2:]
        hr = xr @ W1r.T - xi @ W1i.T + b1r                       # (n, H)
        hi = xi @ W1r.T + xr @ W1i.T + b1i
        wn = np.sqrt((W1r ** 2 + W1i ** 2).sum(axis=1))          # (H,)
        with np.errstate(divide="ignore", invalid="ignore"):
            d2 = (np.hypot(hr, hi) / wn[None, :]).min(axis=1)
            M1 = np.concatenate([W1r, -W1i], axis=1)             # (H, 4) row "Re a"
            M2 = np.concatenate([W1i, W1r], axis=1)              # (H, 4) row "Im a"
            best = np.zeros_like(hr)
            for j in range(4):
                l1, l2 = -M2[:, j], M1[:, j]                     # lam_j, orthogonal to column j
                den = np.abs(l1[:, None] * M1 + l2[:, None] * M2).sum(axis=1)      # (H,)
                num = np.abs(l1[None, :] * hr + l2[None, :] * hi)                 # (n, H)
                cand = np.where(den[None, :] > 0, num / den[None, :], 0.0)
                best = np.maximum(best, cand)
            dinf = best.min(axis=1)
        return d2, dinf

    # ---- input derivatives ----------------------------------------------------------------
    def grad_hess_np(self, X: np.ndarray, batch: int = 8192) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(g, grad g, Hessian g) at each row of X; Hessian is symmetrised."""
        from torch.func import grad, hessian, vmap

        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        gs, Gs, Hs = [], [], []
        f = lambda x: self.g(x)  # noqa: E731
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(X[s:s + batch])
            with torch.no_grad():
                gs.append(self.g(xb).numpy())
            Gs.append(vmap(grad(f))(xb).detach().numpy())
            H = vmap(hessian(f))(xb).detach().numpy()
            Hs.append(0.5 * (H + np.swapaxes(H, 1, 2)))
        return np.concatenate(gs), np.concatenate(Gs), np.concatenate(Hs)

    def jets_np(self, X: np.ndarray, batch: int = 512):
        """Derivative tensors of orders 1..4 of g with respect to the four real inputs."""
        from torch.func import jacfwd, jacrev, vmap

        f = lambda x: self.g(x)  # noqa: E731
        d1 = jacrev(f)
        d2 = jacfwd(d1)
        d3 = jacfwd(d2)
        d4 = jacfwd(d3)
        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        out = [[], [], [], []]
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(X[s:s + batch])
            for i, fn in enumerate((d1, d2, d3, d4)):
                out[i].append(vmap(fn)(xb).detach().numpy())
        return tuple(np.concatenate(o) for o in out)

    # ---- parameter Jacobian (for the Laplace baseline) --------------------------------------
    def _unflatten(self, theta: torch.Tensor):
        ps, o = [], 0
        for sh, n in zip(self.shapes, self.sizes):
            ps.append(theta[o:o + n].reshape(sh))
            o += n
        return ps

    def theta(self) -> torch.Tensor:
        return torch.cat([p.reshape(-1) for p in self.params])

    def param_jac_np(self, X: np.ndarray, batch: int = 4096) -> np.ndarray:
        """d g(x) / d theta for each row of X (n, n_params); A and B are held fixed."""
        from torch.func import grad, vmap

        th = self.theta()

        def g_of_theta(theta, x):
            return self.A * _forward_d(x, *self._unflatten(theta), self.bias) + self.B

        X = np.asarray(X, dtype=np.float64).reshape(-1, 4)
        out = np.empty((len(X), self.n_params), dtype=np.float64)
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(X[s:s + batch])
            out[s:s + batch] = vmap(grad(g_of_theta), in_dims=(None, 0))(th, xb).detach().numpy()
        return out


def load_model32(state_dict: Dict[str, torch.Tensor]):
    """The released float32 ``SimpleComplexNet`` with the protocol architecture."""
    from src.find_up_synthetic import SimpleComplexNet

    m = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS)
    m.load_state_dict(state_dict)
    m.eval()
    return m
