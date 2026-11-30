# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Registry of audit scores and their pre-declared directions (PROTOCOL §7, Table 2).

Every score is turned into "larger = reviewed earlier" BEFORE any outcome is looked at:

* ``fixed``    : the sign is declared here, with its source (theory, the submitted manuscript, the
                 base paper).  It is never changed.
* ``oriented`` : no a-priori sign.  For the test records of split k the sign is +1 unless the
                 score, with its default sign, has AUROC < 0.5 for the error indicator on the
                 validation audit samples of all splits whose validation fold is not fold k
                 (validation-role records and models only; at least ORIENT_MIN_CLASS errors and
                 correct predictions required, otherwise +1).  Test labels are never used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M


@dataclass(frozen=True)
class Score:
    key: str            # name used in result tables
    column: str         # column of the merged anchor table
    sign: int           # default sign applied to the column (+1: larger = riskier)
    rule: str           # "fixed" or "oriented"
    family: str         # confidence | np | atypicality | geometry | hessian | laplace | ablation
    label: str          # LaTeX label
    source: str         # where the direction comes from
    expensive: bool = False  # needs the sampled NP fit (only available on audit samples)


REGISTRY: List[Score] = [
    # ---- reference ------------------------------------------------------------------------
    Score("conf", "conf", +1, "fixed", "confidence", r"$1-p_{\max}$", "low confidence = risky (definition)"),
    # ---- co-primary NP scores (direction of the submitted Method section) ------------------
    Score("rdom_local", "rdom_local", +1, "fixed", "np", r"$r_{\mathrm{dom}}$ local (P1)", "submitted manuscript: rank by decreasing $r_{\\mathrm{dom}}$", True),
    Score("rdom_legacy", "rdom_legacy", +1, "fixed", "np", r"$r_{\mathrm{dom}}$ as released (P2)", "submitted manuscript", True),
    # ---- secondary NP variants -------------------------------------------------------------
    Score("rdom_local_rev", "rdom_local", -1, "fixed", "np", r"$1/r_{\mathrm{dom}}$ local", "base paper: small onset radius = fragile", True),
    Score("rdom_quad", "rdom_quad", +1, "fixed", "np", r"$r_{\mathrm{dom}}$, $N\!\to\!\infty$ fit", "as P1"),
    Score("rdom_taylor", "rdom_taylor", +1, "fixed", "np", r"$r_{\mathrm{dom}}$, exact jet", "as P1"),
    Score("rdom_local_or", "rdom_local", +1, "oriented", "np", r"$r_{\mathrm{dom}}$ local, oriented", "validation", True),
    Score("rdom_legacy_or", "rdom_legacy", +1, "oriented", "np", r"$r_{\mathrm{dom}}$ released, oriented", "validation", True),
    Score("rdom_quad_or", "rdom_quad", +1, "oriented", "np", r"$r_{\mathrm{dom}}$ $N\!\to\!\infty$, oriented", "validation"),
    Score("rdom_taylor_or", "rdom_taylor", +1, "oriented", "np", r"$r_{\mathrm{dom}}$ exact jet, oriented", "validation"),
    # ---- model-free atypicality ------------------------------------------------------------
    Score("sqrt6_absz1", "sqrt6_absz1", +1, "fixed", "atypicality", r"$\sqrt{6}\,|z_1^\star|$", "far from the training mean = risky"),
    Score("xnorm", "xnorm", +1, "fixed", "atypicality", r"$\lVert x^\star\rVert_2$", "far from the training mean = risky"),
    Score("maha", "maha", +1, "fixed", "atypicality", "Mahalanobis", "Lee et al. 2018"),
    Score("knn", "knn", +1, "fixed", "atypicality", r"$k$-NN distance", "Sun et al. 2022"),
    Score("distrust", "distrust", +1, "fixed", "atypicality", r"$d_{\mathrm{pred}}/d_{\mathrm{other}}$", "Jiang et al. 2018 (low trust = risky)"),
    # ---- decision geometry (distance to the boundary: small = risky) -----------------------
    Score("d1", "d1", -1, "fixed", "geometry", r"$|g|/\lVert\nabla g\rVert$", "small margin = risky (Moosavi-Dezfooli et al. 2016)"),
    Score("d2_lb", "d2_lb", -1, "fixed", "geometry", r"2nd-order distance ($\lambda_{\max}$)", "Moosavi-Dezfooli et al. 2019, Thm 1"),
    Score("d2_grad", "d2_grad", -1, "fixed", "geometry", r"2nd-order distance (along $\nabla g$)", "small margin = risky"),
    Score("d_ray", "d_ray", -1, "fixed", "geometry", "ray distance", "small margin = risky"),
    # ---- curvature / gradient magnitude (no a-priori sign) ---------------------------------
    Score("grad_norm", "grad_norm", +1, "oriented", "hessian", r"$\lVert\nabla g\rVert$", "validation"),
    Score("hess_fro", "hess_fro", +1, "oriented", "hessian", r"$\lVert H\rVert_F$", "validation"),
    Score("hess_spec", "hess_spec", +1, "oriented", "hessian", r"$\lVert H\rVert_2$", "validation"),
    Score("hess_trace_abs", "hess_trace_abs", +1, "oriented", "hessian", r"$|\mathrm{tr}\,H|$", "validation"),
    Score("curv_grad", "curv_grad", +1, "oriented", "hessian", r"$|u^{\top}Hu|$", "validation"),
    # added by PROTOCOL Amendment 2 (before unblinding): scale-free curvature-to-gradient ratio
    Score("kappa", "kappa", +1, "fixed", "hessian", r"$\lVert H\rVert_2/\lVert\nabla g\rVert$",
          "small second-order onset radius $2\\lVert\\nabla g\\rVert/\\lVert H\\rVert_2$ = risky"),
    # ---- parameter-space Hessian (Laplace) -------------------------------------------------
    Score("lap_var", "lap_var", +1, "fixed", "laplace", "Laplace logit variance", "large epistemic variance = risky"),
    Score("lap_conf", "lap_conf", +1, "fixed", "laplace", r"Laplace-moderated $1-p_{\max}$", "MacKay 1992"),
    # ---- ablation scores of the submitted manuscript ---------------------------------------
    Score("c4_abs", "c4_local", +1, "oriented", "ablation", r"$|c_4|$", "validation", True),
    Score("fit_rmse", "fit_rmse", +1, "oriented", "ablation", "surrogate RMSE", "validation", True),
]
BY_KEY: Dict[str, Score] = {s.key: s for s in REGISTRY}
PRIMARY = ("rdom_local", "rdom_legacy")
KEY_SCORES = ("conf", "rdom_local", "rdom_legacy", "sqrt6_absz1", "maha", "d1", "hess_fro", "lap_var", "rdom_quad", "rdom_taylor")
# Display subsets of the manuscript's budget table and figures, fixed before unblinding (Amendment 2, A2.1).
# Budget metrics of every score are in scores.csv; these lists only select what is printed.
BUDGET_TABLE_SCORES = ("conf", "rdom_local", "rdom_legacy", "sqrt6_absz1", "maha", "d1", "d2_lb", "lap_var")
CURVE_SCORES = ("conf", "rdom_local", "rdom_legacy")


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that are functions of stored raw columns (in place; returns df)."""
    if "absz1" in df.columns:
        df["sqrt6_absz1"] = np.sqrt(6.0) * df["absz1"]
    if "hess_spec" in df.columns and "grad_norm" in df.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["kappa"] = df["hess_spec"].values / df["grad_norm"].values     # 0/0 -> NaN (missing)
    return df


def base_values(df: pd.DataFrame, s: Score) -> np.ndarray:
    """Column with the default sign applied; missing values stay NaN (ranked last downstream)."""
    v = pd.to_numeric(df[s.column], errors="coerce").values.astype(np.float64) if s.column in df.columns else np.full(len(df), np.nan)
    return s.sign * v


def orientation_signs(val: pd.DataFrame, s: Score, k_folds: int = C.K_FOLDS, min_class: int = C.ORIENT_MIN_CLASS) -> Dict[int, dict]:
    """Sign for the test records of each split, from validation audit samples only."""
    out: Dict[int, dict] = {}
    if len(val) == 0:
        return {k: {"sign": 1, "auroc_val": float("nan"), "n_err": 0, "n_ok": 0} for k in range(k_folds)}
    y = val["is_error"].values.astype(int)
    v = base_values(val, s)
    vsplit = val["split"].values.astype(int)
    for k in range(k_folds):
        pool = ((vsplit + 1) % k_folds) != k          # exclude the split whose validation fold is test fold k
        yy, vv = y[pool], v[pool]
        n_err, n_ok = int(yy.sum()), int((1 - yy).sum())
        sign, au = 1, float("nan")
        if n_err >= min_class and n_ok >= min_class:
            au = float(M.auroc(M.Ranked.make(vv, yy))[0])
            if np.isfinite(au) and au < 0.5:
                sign = -1
        out[k] = {"sign": int(sign), "auroc_val": au, "n_err": n_err, "n_ok": n_ok}
    return out


def score_matrix(test: pd.DataFrame, val: pd.DataFrame, keys=None) -> Dict[str, dict]:
    """Audit scores (larger = earlier) for the rows of ``test``; returns values and orientation info."""
    out: Dict[str, dict] = {}
    tsplit = test["split"].values.astype(int)
    for s in REGISTRY:
        if keys is not None and s.key not in keys:
            continue
        if s.column not in test.columns:
            continue
        v = base_values(test, s)
        info = {"rule": s.rule, "default_sign": s.sign}
        if s.rule == "oriented":
            signs = orientation_signs(val, s) if (val is not None and s.column in val.columns) else {k: {"sign": 1} for k in range(C.K_FOLDS)}
            sg = np.array([signs[int(k)]["sign"] for k in tsplit], dtype=float)
            v = sg * v
            info["signs"] = signs
            info["frac_folds_flipped"] = float(np.mean([signs[k]["sign"] < 0 for k in signs]))
        out[s.key] = {"values": v, "info": info, "missing": float(np.mean(np.isnan(base_values(test, s))))}
    return out
