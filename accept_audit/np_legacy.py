# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Per-anchor NP-onset with the RELEASED numerics (PROTOCOL §6.1–6.3).

One call reproduces, for a single anchor, the body of the anchor loop of
``post_processing_real/post_processing_real.py`` (kink diagnostics, surrogate fit with the
quality-driven refit loop, Newton–Puiseux expansion, coefficient extraction), calling the released
functions unchanged.  The only additions are:

* the global Python / NumPy / Torch generators are seeded per anchor, so that a result does not
  depend on the order or grouping in which anchors are processed (amendment A-1 in PROTOCOL.md);
* the branch series returned by the single call to ``puiseux_expansions`` are read twice:
  - ``legacy``: exactly as released, i.e. after the substitution x -> x + z1*, y -> y + z2*
    (``puiseux_uncertain_point(..., base_point=xstar)``); this is the score of the submission;
  - ``local``: without that substitution (``base_point=None``); this is the score the manuscript
    describes ("local branch coordinates").
  ``puiseux_expansions`` is deterministic, so this is identical to calling the released wrapper
  twice (checked by ``tests/test_np_equivalence.py``).
"""
from __future__ import annotations

import json
import random
import time
from typing import Any, Dict, List

import numpy as np
import sympy
import torch

from . import config as C

_X, _Y = sympy.symbols("x y")


def _legacy_extract(strings: List[str]) -> Dict[str, float]:
    """Coefficient extraction of the released script (pp_real L4912-L4938), verbatim logic."""
    max_abs_c2, max_abs_c4 = 0.0, 0.0
    for s in strings:
        e = sympy.expand(sympy.sympify(str(s), locals={"x": _X, "y": _Y, "I": sympy.I}))
        c2 = e.coeff(_X, 2)
        c4 = e.coeff(_X, 4)
        if c2 != 0:
            max_abs_c2 = max(max_abs_c2, float(abs(complex(c2.evalf()))))
        if c4 != 0:
            max_abs_c4 = max(max_abs_c4, float(abs(complex(c4.evalf()))))
    if (max_abs_c2 > 0.0) and (max_abs_c4 > 0.0):
        r_dom = float(np.sqrt(max_abs_c2 / max(max_abs_c4, 1e-12)))
    else:
        r_dom = float("nan")
    return {"c2": float(max_abs_c2), "c4": float(max_abs_c4), "rdom": r_dom}


def _series_strings(exps, base_point=None) -> List[str]:
    """Stringified branch series exactly as ``src.local_analysis.puiseux_uncertain_point`` followed by
    ``src.post_processing.interpret_puiseux_expansions`` produce them."""
    out = []
    if base_point is not None:
        z1_star = base_point[0] + 1j * base_point[2]
        z2_star = base_point[1] + 1j * base_point[3]
        for e in exps:
            e_sym = e if isinstance(e, sympy.Expr) else sympy.sympify(e)
            out.append(str(sympy.expand(e_sym.subs({_X: _X + z1_star, _Y: _Y + z2_star}))))
    else:
        for e in exps:
            out.append(str(e if isinstance(e, sympy.Expr) else sympy.sympify(e)))
    # interpret_puiseux_expansions re-stringifies: str(sympy.sympify(item))
    return [str(sympy.sympify(s)) for s in out]


def _branch_table(local_strings: List[str]) -> List[Dict[str, Any]]:
    """Per-branch coefficients a_k of x^k (k = 0..5) of the LOCAL series, and the exponent set."""
    rows = []
    for s in local_strings:
        e = sympy.expand(sympy.sympify(s, locals={"x": _X, "y": _Y, "I": sympy.I}))
        exps = sorted({float(t.as_powers_dict().get(_X, 0)) for t in sympy.Add.make_args(e)}) if e != 0 else []
        row = {"exps": exps}
        for k in range(1, 5):
            c = e.coeff(_X, k)
            z = complex(sympy.N(c)) if c != 0 else 0j
            row[f"a{k}"] = [z.real, z.imag]
        rows.append(row)
    return rows


def np_onset_anchor(model32, cal, xstar: np.ndarray, *, seed: int, delta: float = C.NP_DELTA) -> Dict[str, Any]:
    """NP-onset of one anchor.  ``model32``: released float32 model; ``cal``: released Calibrator."""
    from post_processing_real.post_processing_real import enforce_puiseux_ready_poly
    from src.local_analysis import (estimate_nonholomorphic_fraction, evaluate_poly_approx_quality,
                                    local_poly_approx_complex)
    from src.post_processing import kink_score
    from src.puiseux import puiseux_expansions

    t0 = time.perf_counter()
    xstar = np.asarray(xstar, dtype=np.float32).reshape(4)
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch.manual_seed(int(seed))
    out: Dict[str, Any] = {"seed": int(seed), "delta": float(delta), "error": ""}

    # --- diagnostics that precede the fit in the released loop (pp_real L4126-L4146) -------
    try:
        out["kink_score"] = float(kink_score(model32, xstar, radius=0.01, samples=24, device="cpu"))
    except Exception as e:  # released code only logs a warning
        out["kink_score"] = float("nan")
        out["error"] += f"kink_score:{e};"
    try:
        kd = estimate_nonholomorphic_fraction(model32, xstar, delta=delta, n_samples=C.NP_KINK_SAMPLES,
                                              kink_eps=1e-6, device="cpu")
        out["frac_kink"] = float(kd["frac_kink"])
    except Exception as e:
        out["frac_kink"] = float("nan")
        out["error"] += f"frac_kink:{e};"

    # --- (A) surrogate fit with the released refit loop (pp_real L4184-L4295) ---------------
    degree_used, n_samples_used, kink_eps_used = C.NP_DEGREE, C.NP_SAMPLES, C.NP_EXCLUDE_KINK_EPS
    refit_attempts, fit_ok = 0, False
    metrics: Dict[str, Any] = {}
    fit_diag: Dict[str, Any] = {}
    F = None
    while True:
        try:
            F, fit_diag = local_poly_approx_complex(
                model32, xstar, delta=delta, degree=degree_used, n_samples=n_samples_used, device="cpu",
                calibrator=cal, remove_linear=True, exclude_kink_eps=kink_eps_used,
                weight_by_distance=True, return_diag=True,
            )
        except Exception as e:
            F, fit_diag, fit_ok = None, {"fit_error": str(e)}, False
            metrics = {"RMSE": float("nan"), "MAE": float("nan"), "corr_pearson": float("nan"), "sign_agreement": float("nan")}
            out["error"] += f"fit:{e};"
            break
        try:
            F, pdiag = enforce_puiseux_ready_poly(F, _X, _Y, tol=1e-10)
            fit_diag.update(pdiag)
        except Exception as e:
            fit_diag["puiseux_enforce_error"] = str(e)
        try:
            metrics = evaluate_poly_approx_quality(
                model=model32, poly_expr=F, xstar=xstar, delta=delta, n_samples=C.NP_QUALITY_SAMPLES,
                device="cpu", calibrator=cal, fit_diag=fit_diag, include_linear_and_const=True,
            )
        except Exception as e:
            metrics = {"RMSE": float("nan"), "MAE": float("nan"), "corr_pearson": float("nan"), "sign_agreement": float("nan")}
            out["error"] += f"quality:{e};"
        corr, sign = float(metrics.get("corr_pearson", float("nan"))), float(metrics.get("sign_agreement", float("nan")))
        fit_ok = bool(np.isfinite(corr) and np.isfinite(sign) and corr >= C.NP_MIN_CORR and sign >= C.NP_MIN_SIGN)
        if fit_ok or refit_attempts >= C.NP_MAX_REFIT:
            break
        refit_attempts += 1
        n_samples_used = int(max(n_samples_used + 1, round(n_samples_used * C.NP_REFIT_SAMPLES_MULT)))
        kink_eps_used = float(kink_eps_used * C.NP_REFIT_KINK_MULT)

    out.update({
        "fit_ok": int(fit_ok), "refit_attempts": int(refit_attempts), "n_samples_used": int(n_samples_used),
        "degree_used": int(fit_diag.get("degree_used", -1)), "cond": float(fit_diag.get("cond", float("nan"))),
        "n_kept": int(fit_diag.get("n_kept", -1)), "n_total": int(fit_diag.get("n_total", -1)),
        "score0": float(fit_diag.get("score0", float("nan"))),
        "lin_cx_re": float(fit_diag.get("lin_cx_re", float("nan"))), "lin_cx_im": float(fit_diag.get("lin_cx_im", float("nan"))),
        "lin_cy_re": float(fit_diag.get("lin_cy_re", float("nan"))), "lin_cy_im": float(fit_diag.get("lin_cy_im", float("nan"))),
        "fit_rmse": float(metrics.get("RMSE", float("nan"))), "fit_mae": float(metrics.get("MAE", float("nan"))),
        "fit_corr": float(metrics.get("corr_pearson", float("nan"))), "fit_sign": float(metrics.get("sign_agreement", float("nan"))),
    })

    # surrogate coefficients c_ij (2 <= i+j <= 4) for the record
    coefs = {}
    if F is not None:
        try:
            P = sympy.Poly(F, _X, _Y)
            for (i, j), c in P.terms():
                z = complex(sympy.N(c))
                coefs[f"{i}{j}"] = [z.real, z.imag]
        except Exception as e:
            out["error"] += f"coefs:{e};"
    out["coefs_json"] = json.dumps(coefs, sort_keys=True)

    # --- (B) Newton–Puiseux (pp_real L4329-L4343): skipped when fit_ok is False -------------
    legacy = {"c2": float("nan"), "c4": float("nan"), "rdom": float("nan")}
    local = dict(legacy)
    branches: List[Dict[str, Any]] = []
    n_branches = 0
    if fit_ok and F is not None:
        try:
            exps = puiseux_expansions(F, _X, _Y, C.NP_PREC)
            s_legacy = _series_strings(exps, base_point=xstar)
            s_local = _series_strings(exps, base_point=None)
            n_branches = len(exps)
            legacy = _legacy_extract(s_legacy)
            local = _legacy_extract(s_local)
            branches = _branch_table(s_local)
        except Exception as e:
            out["error"] += f"puiseux:{e};"
    out.update({
        "n_branches": int(n_branches),
        "c2_legacy": legacy["c2"], "c4_legacy": legacy["c4"], "rdom_legacy": legacy["rdom"],
        "c2_local": local["c2"], "c4_local": local["c4"], "rdom_local": local["rdom"],
        "branches_json": json.dumps(branches),
        "time_s": float(time.perf_counter() - t0),
    })
    return out


def make_calibrator(A: float, B: float):
    """Released Calibrator object for Platt scaling with explicit parameters."""
    from post_processing_real.post_processing_real import Calibrator

    return Calibrator(method="PLATT", A=float(A), B=float(B))
