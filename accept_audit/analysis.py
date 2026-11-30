# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Outcome analysis (PROTOCOL §8–11).  This is the only module that reads error labels of test
records together with audit scores.  It refuses to analyse a run whose scoring is incomplete."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from . import config as C
from . import metrics as M
from . import pipeline as P
from . import scores as SC
from .cohorts import tau_tag
from .util import atomic_to_csv, get_logger, read_json, write_json

GROUPS: List[str] = sorted(set(C.PATIENT_GROUP.values()))
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}


def init_groups(root: str) -> None:
    """Patient groups of the design = groups of the records listed in the data manifest of the run root
    (for the protocol profile these are the 42 groups of PROTOCOL §2)."""
    global GROUPS, GROUP_INDEX
    recs = read_json(os.path.join(P.p_data(root), "data_manifest.json"))["records"]
    GROUPS = sorted({C.PATIENT_GROUP.get(str(r), str(r)) for r in recs})
    GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}


def group_idx(records) -> np.ndarray:
    return np.array([GROUP_INDEX[C.PATIENT_GROUP.get(str(r), str(r))] for r in records], dtype=int)


# ------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------
def load_run(root: str, run: str) -> dict:
    anchors = pd.read_csv(os.path.join(P.p_run(root, run), "anchors.csv"), dtype={"record": str})
    te, va = P.load_preds(root, run)
    key = ["role", "split", "record", "beat_idx"]
    cols = key + ["label", "is_error", "pred", "g", "d_raw", "x0", "x1", "x2", "x3"]
    df = anchors.merge(pd.concat([te[cols], va[cols]], ignore_index=True), on=key, how="left", validate="one_to_one")
    cheap = pd.read_csv(os.path.join(P.p_run(root, run), "cheap.csv")).rename(columns={"g": "g_cheap"})
    df = df.merge(cheap, on="anchor_id", how="left", validate="one_to_one")
    if not np.allclose(df["g"].values, df["g_cheap"].values, rtol=1e-9, atol=1e-9):
        raise RuntimeError(f"{run}: calibrated logits of the prediction and score tables disagree")
    npdf = P.load_np(root, run)
    main = npdf[npdf["variant"] == "main"].drop(columns=["variant", "job_id"])
    df = df.merge(main, on="anchor_id", how="left", validate="one_to_one")
    ex = P.extras_path(root, run)
    if os.path.isfile(ex):
        df = df.merge(pd.read_csv(ex), on="anchor_id", how="left", validate="one_to_one")
    SC.add_derived(df)
    df["gidx"] = group_idx(df["record"])
    return {"all": df, "test": df[df["role"] == "test"].reset_index(drop=True),
            "val": df[df["role"] == "val"].reset_index(drop=True), "np": npdf, "pred_test": te, "pred_val": va}


# ------------------------------------------------------------------------------------------
# bootstrap evaluation of a cohort
# ------------------------------------------------------------------------------------------
def boot_eval(score_vals: Dict[str, np.ndarray], y: np.ndarray, gidx: np.ndarray, mult: np.ndarray, *,
              ref: str = "conf", budgets=C.BUDGETS, base_w: Optional[np.ndarray] = None, chunk: int = 250,
              budget_keys=None) -> Dict[str, dict]:
    """Point estimates and cluster-bootstrap replicates for every score of a cohort.

    Returns, per score: ap, auroc, budget metrics (point values) and the replicate arrays
    ``ap_reps``, ``auroc_reps``, ``<metric>@<alpha>_reps`` (length B).
    """
    y = np.asarray(y).astype(float)
    ranked = {k: M.Ranked.make(v, y) for k, v in score_vals.items()}
    out: Dict[str, dict] = {}
    w0 = None if base_w is None else np.asarray(base_w, dtype=float)
    for k, r in ranked.items():
        d = {"ap": float(M.ap(r, w0)[0]), "auroc": float(M.auroc(r, w0)[0])}
        if budget_keys is None or k in budget_keys:
            for a in budgets:
                b = M.budget(r, a, w0)
                for name, val in b.items():
                    d[f"{name}@{a}"] = float(val[0])
        d["ap_reps"], d["auroc_reps"] = [], []
        out[k] = d
    B = len(mult)
    for s in range(0, B, chunk):
        W = M.group_weights(mult[s:s + chunk], gidx, base_w)
        for k, r in ranked.items():
            out[k]["ap_reps"].append(M.ap(r, W))
            out[k]["auroc_reps"].append(M.auroc(r, W))
            if budget_keys is None or k in budget_keys:
                for a in budgets:
                    b = M.budget(r, a, W)
                    for name, val in b.items():
                        out[k].setdefault(f"{name}@{a}_reps", []).append(val)
    for k in out:
        for name in list(out[k].keys()):
            if name.endswith("_reps"):
                out[k][name] = np.concatenate(out[k][name])
    return out


def summarise(ev: Dict[str, dict], ref: str = "conf", alpha: float = C.ALPHA, budgets=C.BUDGETS) -> pd.DataFrame:
    """One row per score: estimates, percentile CIs and paired differences to the reference."""
    rows = []
    for k, d in ev.items():
        row = {"score": k, "ap": d["ap"], "auroc": d["auroc"]}
        row["ap_lo"], row["ap_hi"] = M.percentile_ci(d["ap_reps"], alpha)
        row["auroc_lo"], row["auroc_hi"] = M.percentile_ci(d["auroc_reps"], alpha)
        dr = d["ap_reps"] - ev[ref]["ap_reps"]
        row["d_ap"] = d["ap"] - ev[ref]["ap"]
        row["d_ap_lo"], row["d_ap_hi"] = M.percentile_ci(dr, alpha)
        row["d_ap_p"] = M.boot_p_two_sided(dr) if k != ref else float("nan")
        da = d["auroc_reps"] - ev[ref]["auroc_reps"]
        row["d_auroc"] = d["auroc"] - ev[ref]["auroc"]
        row["d_auroc_lo"], row["d_auroc_hi"] = M.percentile_ci(da, alpha)
        row["n_boot_valid"] = int(np.isfinite(dr).sum())
        for a in budgets:
            for name in ("precision", "capture", "residual"):
                key = f"{name}@{a}"
                if key in d:
                    row[key] = d[key]
                    row[key + "_lo"], row[key + "_hi"] = M.percentile_ci(d[key + "_reps"], alpha)
                    if key in ev[ref]:
                        dd = d[key + "_reps"] - ev[ref][key + "_reps"]
                        row["d_" + key] = d[key] - ev[ref][key]
                        row["d_" + key + "_lo"], row["d_" + key + "_hi"] = M.percentile_ci(dd, alpha)
        rows.append(row)
    return pd.DataFrame(rows)


def cohort_eval(test: pd.DataFrame, val: pd.DataFrame, tag: str, mult: np.ndarray, *, keys=None,
                weighted: bool = False, complete_case: Optional[List[str]] = None, budget_keys=None):
    """Evaluate all registry scores on the test anchors of cohort ``tag``."""
    sub = test[test[tag] == 1].reset_index(drop=True)
    if complete_case:
        ok = np.ones(len(sub), dtype=bool)
        for c in complete_case:
            ok &= np.isfinite(pd.to_numeric(sub[c], errors="coerce").values)
        sub = sub[ok].reset_index(drop=True)
    y = sub["is_error"].values.astype(int)
    sm = SC.score_matrix(sub, val, keys)
    vals = {k: v["values"] for k, v in sm.items()}
    base_w = None
    if weighted:
        n_r = sub.groupby("record")["record"].transform("size").values.astype(float)
        base_w = sub[f"N_{tag}"].values.astype(float) / n_r
    ev = boot_eval(vals, y, sub["gidx"].values, mult, base_w=base_w, budget_keys=budget_keys)
    tab = summarise(ev)
    tab.insert(1, "cohort", tag)
    tab["missing_frac"] = [sm[k]["missing"] for k in tab["score"]]
    tab["rule"] = [sm[k]["info"]["rule"] for k in tab["score"]]
    tab["frac_folds_flipped"] = [sm[k]["info"].get("frac_folds_flipped", np.nan) for k in tab["score"]]
    tab["n"] = len(sub)
    tab["n_err"] = int(y.sum())
    info = {"n": int(len(sub)), "n_err": int(y.sum()), "prevalence": float(y.mean()) if len(y) else float("nan"),
            "n_records": int(sub["record"].nunique()), "n_groups": int(sub["gidx"].nunique()),
            "orientation": {k: v["info"].get("signs") for k, v in sm.items() if v["info"]["rule"] == "oriented"}}
    return tab, ev, info, sub


# ------------------------------------------------------------------------------------------
# primary analysis
# ------------------------------------------------------------------------------------------
def primary_table(tab: pd.DataFrame, ev: Dict[str, dict], sub: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Co-primary comparisons P1, P2 with Holm, BCa and leave-one-group-out influence."""
    y = sub["is_error"].values.astype(int)
    gi = sub["gidx"].values
    jw = M.jackknife_weights(len(GROUPS), gi)
    present = np.isin(np.arange(len(GROUPS)), gi)
    sm = SC.score_matrix(sub, val, keys=("conf",) + SC.PRIMARY)
    r_ref = M.Ranked.make(sm["conf"]["values"], y)
    ap_ref_j = M.ap(r_ref, jw)
    out = {"comparisons": {}}
    ps = []
    for k in SC.PRIMARY:
        row = tab[tab["score"] == k].iloc[0]
        reps = ev[k]["ap_reps"] - ev["conf"]["ap_reps"]
        jack_all = M.ap(M.Ranked.make(sm[k]["values"], y), jw) - ap_ref_j   # all groups of the design
        jack = jack_all[present]                                             # groups with anchors in the cohort
        bl, bh = M.bca_ci(float(row["d_ap"]), reps, jack_all)
        bon_lo, bon_hi = M.percentile_ci(reps, C.ALPHA / len(SC.PRIMARY))
        gnames = np.array(GROUPS)[present]
        out["comparisons"][k] = {
            "ap_score": float(row["ap"]), "ap_conf": float(tab[tab["score"] == "conf"].iloc[0]["ap"]),
            "delta": float(row["d_ap"]), "ci95": [float(row["d_ap_lo"]), float(row["d_ap_hi"])],
            "ci95_bca": [bl, bh], "ci_bonferroni": [bon_lo, bon_hi], "p_boot": float(row["d_ap_p"]),
            "missing_frac": float(row["missing_frac"]), "n_boot_valid": int(row["n_boot_valid"]),
            "jackknife_min": float(np.nanmin(jack)), "jackknife_max": float(np.nanmax(jack)),
            "jackknife_min_group": str(gnames[int(np.nanargmin(jack))]), "jackknife_max_group": str(gnames[int(np.nanargmax(jack))]),
            "original_delta_inside_ci": bool(row["d_ap_lo"] <= C.ORIGINAL_DELTA_AUPRC <= row["d_ap_hi"]),
        }
        ps.append(float(row["d_ap_p"]))
    adj = M.holm(ps)
    for k, pa in zip(SC.PRIMARY, adj):
        c = out["comparisons"][k]
        c["p_holm"] = float(pa)
        c["confirmed"] = bool(np.isfinite(pa) and pa < C.ALPHA and c["delta"] > 0)
    return out


# ------------------------------------------------------------------------------------------
# diagnostics that do not involve outcomes
# ------------------------------------------------------------------------------------------
def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    return float(spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def _spearman_boot(a, b, gi, n_boot=2000, seed=C.BOOT_SEED):
    """Patient-cluster bootstrap percentile interval for a Spearman correlation."""
    a, b, gi = np.asarray(a, float), np.asarray(b, float), np.asarray(gi)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, gi = a[ok], b[ok], gi[ok]
    if len(a) < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ug = np.unique(gi)
    members = {g: np.flatnonzero(gi == g) for g in ug}
    reps = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(a[idx])) > 1 and len(np.unique(b[idx])) > 1:
            reps.append(spearmanr(a[idx], b[idx]).statistic)
    return M.percentile_ci(np.asarray(reps))


def paired_ap(ev: Dict[str, dict], a: str, b: str, alpha: float = C.ALPHA) -> dict:
    """AUPRC(a) - AUPRC(b) on one cohort with its paired cluster-bootstrap interval (PROTOCOL §10.1)."""
    reps = ev[a]["ap_reps"] - ev[b]["ap_reps"]
    lo, hi = M.percentile_ci(reps, alpha)
    return {"delta": float(ev[a]["ap"] - ev[b]["ap"]), "ci95": [lo, hi], "p_boot": M.boot_p_two_sided(reps),
            "n_boot_valid": int(np.isfinite(reps).sum())}


def retest_analysis(run: dict) -> dict:
    """Test–retest (independent perturbation draw) and Delta-sensitivity on the RT subset."""
    npd = run["np"]
    t = run["test"]
    rt_ids = t.loc[t.get("RT", 0) == 1, ["anchor_id", "gidx"]] if "RT" in t.columns else pd.DataFrame(columns=["anchor_id", "gidx"])
    out = {"n_anchors": int(len(rt_ids))}
    if len(rt_ids) == 0:
        return out
    wide = {}
    for var in ("main", "retest", "delta15"):
        v = npd[npd["variant"] == var].set_index("anchor_id")
        wide[var] = v.reindex(rt_ids["anchor_id"].values)
    gi = rt_ids["gidx"].values
    for col in ("rdom_local", "rdom_legacy"):
        a, b = wide["main"][col].values, wide["retest"][col].values
        rho, n = _spearman(a, b)
        lo, hi = _spearman_boot(a, b, gi)
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        out[col] = {"spearman": rho, "spearman_ci95": [lo, hi], "n_pairs": n,
                    "median_abs_log10_ratio": float(np.median(np.abs(np.log10(b[ok] / a[ok])))) if ok.any() else float("nan")}
        c = wide["delta15"][col].values
        rho2, n2 = _spearman(a, c)
        out[col]["delta_sens_spearman"] = rho2
        out[col]["delta_sens_n_pairs"] = n2
    return out


def mechanism_analysis(test: pd.DataFrame, tag: str) -> dict:
    """Agreement of the released score with sqrt(6)|z1*| (PROTOCOL §10.1)."""
    sub = test[test[tag] == 1]
    r, z = sub["rdom_legacy"].values.astype(float), sub["sqrt6_absz1"].values.astype(float)
    ok = np.isfinite(r) & np.isfinite(z) & (r > 0) & (z > 0)
    ratio = r[ok] / z[ok]
    rho, n = _spearman(r, z)
    out = {"cohort": tag, "n": int(len(sub)), "n_finite": int(ok.sum()), "spearman": rho,
           "median_abs_log10_ratio": float(np.median(np.abs(np.log10(ratio)))) if ok.any() else float("nan"),
           "frac_within_1pct": float(np.mean(np.abs(ratio - 1) < 0.01)) if ok.any() else float("nan"),
           "frac_within_5pct": float(np.mean(np.abs(ratio - 1) < 0.05)) if ok.any() else float("nan"),
           "ratio_quantiles": {q: float(np.quantile(ratio, float(q))) for q in ("0.01", "0.25", "0.5", "0.75", "0.99")} if ok.any() else {}}
    # identity c2_shift = a2 + 3 a3 z + 6 a4 z^2 recomputed from the stored local branches
    errs = []
    for bj, x0, x2, c2 in zip(sub["branches_json"].fillna("[]"), sub["x0"], sub["x2"], sub["c2_legacy"]):
        try:
            br = json.loads(bj)
        except Exception:
            continue
        if not br or not np.isfinite(c2) or c2 <= 0:
            continue
        zc = complex(np.float32(x0), np.float32(x2))
        c2s = max(abs(complex(*b["a2"]) + 3 * complex(*b["a3"]) * zc + 6 * complex(*b["a4"]) * zc ** 2) for b in br)
        errs.append(abs(c2s - c2) / c2)
    out["shift_identity_max_rel_err"] = float(np.max(errs)) if errs else float("nan")
    out["shift_identity_n"] = int(len(errs))
    share = (sub["x2"].values ** 2) / np.maximum(sub["x0"].values ** 2 + sub["x2"].values ** 2, 1e-300)
    out["median_share_of_Im_z1_in_absz1_sq"] = float(np.median(share)) if len(share) else float("nan")
    return out


def extras_analysis(run: dict) -> dict:
    """Label-free descriptives of PROTOCOL Amendment 2, A2.3 (no error label is read here)."""
    t, npd = run["test"], run["np"]
    qs = ("0.05", "0.25", "0.5", "0.75", "0.95")

    def quant(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        return {"n": int(len(v)), **({p: float(np.quantile(v, float(p))) for p in qs} if len(v) else {})}

    out: dict = {"delta_ratio_prediction": float((C.NP_DELTA_SENS / C.NP_DELTA) ** 2)}
    ptag = tau_tag(C.TAU_PRIMARY)
    a95 = t[t[ptag] == 1]
    # (1) Delta-ratio of the noise-free N -> infinity score, and of the sampled score on the retest subset
    with np.errstate(divide="ignore", invalid="ignore"):
        out["quad_ratio_d15_d05"] = {ptag: quant(a95["rdom_quad_d15"].values / a95["rdom_quad"].values)}
        if "RT" in t.columns and (t["RT"] == 1).any():
            rt = t[t["RT"] == 1]
            out["quad_ratio_d15_d05"]["RT"] = quant(rt["rdom_quad_d15"].values / rt["rdom_quad"].values)
            main = npd[npd["variant"] == "main"].set_index("anchor_id").reindex(rt["anchor_id"].values)
            d15 = npd[npd["variant"] == "delta15"].set_index("anchor_id").reindex(rt["anchor_id"].values)
            out["sampled_ratio_d15_d05"] = {k: quant(d15[k].values / main[k].values) for k in ("rdom_local", "rdom_legacy")}
    # (2) rank relations between the NP variants and the curvature-to-gradient ratio (A95 anchors)
    gi = a95["gidx"].values
    out["spearman_" + ptag] = {}
    for a, b in (("rdom_quad", "kappa"), ("rdom_local", "rdom_quad"), ("rdom_quad", "rdom_taylor"), ("rdom_local", "kappa"),
                 ("rdom_taylor", "kappa")):
        rho, n = _spearman(a95[a].values, a95[b].values)
        lo, hi = _spearman_boot(a95[a].values, a95[b].values, gi)
        out["spearman_" + ptag][f"{a}|{b}"] = {"spearman": rho, "ci95": [lo, hi], "n": n}
    # (3) proximity of the anchors to the non-smooth set {a_h = 0} of the network
    out["kink"] = {}
    for tag in [tau_tag(x) for x in C.TAUS] + ["D95"]:
        if tag not in t.columns:
            continue
        sub = t[t[tag] == 1]
        if len(sub) == 0:
            continue
        dinf, d2 = sub["kink_dinf"].values.astype(float), sub["kink_d2"].values.astype(float)
        out["kink"][tag] = {"n": int(len(sub)), "dinf_q": quant(dinf), "d2_q": quant(d2),
                            **{f"share_cube_{d}_contains_kink": float(np.mean(dinf <= d)) for d in (C.NP_DELTA, C.NP_DELTA_SENS)},
                            **{f"share_d2_below_{d}": float(np.mean(d2 < d)) for d in (C.NP_DELTA, C.NP_DELTA_SENS)}}
    return out


def np_diagnostics(df: pd.DataFrame, delta: float = C.NP_DELTA) -> dict:
    """Label-free description of the released fit / NP step over the main-variant anchors."""
    out = {"n": int(len(df))}
    if len(df) == 0 or "fit_ok" not in df.columns:
        return out
    out["fit_ok_frac"] = float(np.nanmean(df["fit_ok"]))
    out["refit_frac"] = float(np.nanmean(df["refit_attempts"] > 0))
    out["n_error_rows"] = int((df["error"].fillna("").astype(str) != "").sum())
    out["rdom_local_missing"] = float(np.mean(~np.isfinite(df["rdom_local"])))
    out["rdom_legacy_missing"] = float(np.mean(~np.isfinite(df["rdom_legacy"])))
    out["n_branches_counts"] = {str(int(k)): int(v) for k, v in df["n_branches"].value_counts().items()}
    out["frac_kink_max"] = float(np.nanmax(df["frac_kink"]))
    out["n_kept_lt_total"] = int((df["n_kept"] < df["n_total"]).sum())
    out["degree_used_counts"] = {str(int(k)): int(v) for k, v in df["degree_used"].value_counts().items()}
    q = lambda s: {p: float(np.nanquantile(s, float(p))) for p in ("0.05", "0.25", "0.5", "0.75", "0.95")}  # noqa: E731
    out["cond_q"] = q(df["cond"])
    out["fit_corr_q"] = q(df["fit_corr"])
    out["fit_rmse_q"] = q(df["fit_rmse"])
    out["spearman_rmse_gradnorm"] = _spearman(df["fit_rmse"], df["grad_norm"])[0]
    out["rmse_over_halfgrad_median"] = float(np.nanmedian(df["fit_rmse"] / (df["grad_norm"] * delta / (2 * np.sqrt(3)))))
    lin = np.sqrt(df["lin_cx_re"] ** 2 + df["lin_cx_im"] ** 2 + df["lin_cy_re"] ** 2 + df["lin_cy_im"] ** 2)
    out["two_lin_over_gradnorm_q"] = q(2 * lin / df["grad_norm"])
    mags = {"a1": [], "a2": [], "a3": [], "a4": []}
    exps_ok = 0
    for bj in df["branches_json"].fillna("[]"):
        try:
            br = json.loads(bj)
        except Exception:
            br = []
        if br:
            exps_ok += int(all(b["exps"] == [1.0, 2.0, 3.0, 4.0] for b in br))
            for k in mags:
                mags[k].append(max(abs(complex(*b[k])) for b in br))
    out["frac_exponents_1234"] = float(exps_ok / max(len(mags["a1"]), 1))
    out["branch_coef_abs_q"] = {k: q(np.asarray(v)) if v else {} for k, v in mags.items()}
    out["rdom_local_q"] = q(df["rdom_local"])
    out["rdom_legacy_q"] = q(df["rdom_legacy"])
    out["time_s_median"] = float(np.nanmedian(df["time_s"]))
    return out


# ------------------------------------------------------------------------------------------
# classifier and cohort description
# ------------------------------------------------------------------------------------------
def classifier_metrics(te: pd.DataFrame, mult: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    def one(d: pd.DataFrame) -> dict:
        y, pr = d["label"].values.astype(int), d["pred"].values.astype(int)
        p1, p1raw = expit(d["g"].values), expit(d["d_raw"].values)
        tp, tn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 0) & (y == 0)).sum())
        fp, fn = int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        both = len(np.unique(y)) == 2
        eps = 1e-12
        nll = lambda p: float(-(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))).mean())  # noqa: E731
        return {"n": int(len(y)), "n_V": int(y.sum()), "accuracy": float((pr == y).mean()),
                "balanced_accuracy": float(0.5 * (sens + spec)), "sensitivity_V": float(sens), "specificity": float(spec),
                "ppv_V": float(tp / max(tp + fp, 1)),
                "auroc": float(roc_auc_score(y, p1)) if both else float("nan"),
                "auprc_V": float(average_precision_score(y, p1)) if both else float("nan"),
                "ece_raw": M.ece_binary(y, p1raw, C.ECE_BINS), "ece_platt": M.ece_binary(y, p1, C.ECE_BINS),
                "brier_raw": float(((p1raw - y) ** 2).mean()), "brier_platt": float(((p1 - y) ** 2).mean()),
                "nll_raw": nll(p1raw), "nll_platt": nll(p1)}

    out = {"pooled": one(te), "per_split": {str(int(k)): one(d) for k, d in te.groupby("split")}}
    # patient-cluster bootstrap for the pooled error rate
    gi = group_idx(te["record"])
    err = np.bincount(gi, weights=te["is_error"].values.astype(float), minlength=len(GROUPS))
    cnt = np.bincount(gi, minlength=len(GROUPS)).astype(float)
    b = min(len(mult), 2000)
    reps = (mult[:b] @ err) / (mult[:b] @ cnt)
    out["pooled"]["error_rate"] = float(err.sum() / cnt.sum())
    out["pooled"]["error_rate_ci95"] = list(M.percentile_ci(reps))
    return out


def cohort_summary(te: pd.DataFrame, test: pd.DataFrame, mult: np.ndarray) -> pd.DataFrame:
    rows = []
    gi_all = group_idx(te["record"])
    b = min(len(mult), 2000)
    defs = [(tau_tag(t), te["pmax"].values >= t, t) for t in C.TAUS] + [("D95", te["pmax"].values < C.TAU_PRIMARY, None)]
    for tag, mask, tau in defs:
        pop = te[mask]
        e = np.bincount(gi_all[mask], weights=pop["is_error"].values.astype(float), minlength=len(GROUPS))
        c = np.bincount(gi_all[mask], minlength=len(GROUPS)).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            reps = (mult[:b] @ e) / (mult[:b] @ c)
        lo, hi = M.percentile_ci(reps)
        row = {"cohort": tag, "tau": tau, "pop_n": int(mask.sum()), "pop_frac_of_beats": float(mask.mean()),
               "pop_n_err": int(pop["is_error"].sum()), "pop_error_rate": float(pop["is_error"].mean()) if len(pop) else float("nan"),
               "pop_error_rate_lo": lo, "pop_error_rate_hi": hi, "pop_n_records": int(pop["record"].nunique()),
               "pop_n_groups": int((c > 0).sum()), "pop_groups_with_errors": int((e > 0).sum())}
        if tag in test.columns:
            s = test[test[tag] == 1]
            per = s.groupby("record")["is_error"].sum()
            perg = s.groupby("gidx")["is_error"].sum()
            row.update({"sample_n": int(len(s)), "sample_n_err": int(s["is_error"].sum()),
                        "sample_prevalence": float(s["is_error"].mean()) if len(s) else float("nan"),
                        "sample_n_records": int(s["record"].nunique()), "sample_records_with_errors": int((per > 0).sum()),
                        "sample_max_record_share_of_errors": float(per.max() / max(per.sum(), 1)) if len(per) else float("nan"),
                        "sample_n_groups": int(len(perg)), "sample_groups_with_errors": int((perg > 0).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# census: sampling-free scores on the complete accept sets (run R1)
# ------------------------------------------------------------------------------------------
def census_eval(root: str, run: str, te: pd.DataFrame, val: pd.DataFrame, mult: np.ndarray) -> Optional[pd.DataFrame]:
    path = os.path.join(P.p_run(root, run), "census.csv")
    if not os.path.isfile(path):
        return None
    cen = pd.read_csv(path, dtype={"record": str}).rename(columns={"g": "g_cheap"})
    df = te.merge(cen, on=["split", "record", "beat_idx"], how="left", validate="one_to_one")
    SC.add_derived(df)
    df["gidx"] = group_idx(df["record"])
    keys = [s.key for s in SC.REGISTRY if not s.expensive]
    tabs = []
    b = min(len(mult), 2000)
    for tau in C.TAUS:
        sub = df[df["pmax"] >= tau].reset_index(drop=True)
        sm = SC.score_matrix(sub, val, keys)
        ev = boot_eval({k: v["values"] for k, v in sm.items()}, sub["is_error"].values, sub["gidx"].values, mult[:b],
                       chunk=40, budget_keys=())
        t = summarise(ev, budgets=())
        t.insert(1, "cohort", "census_" + tau_tag(tau))
        t["n"], t["n_err"] = len(sub), int(sub["is_error"].sum())
        t["frac_folds_flipped"] = [sm[k]["info"].get("frac_folds_flipped", np.nan) for k in t["score"]]
        tabs.append(t)
    return pd.concat(tabs, ignore_index=True)


# ------------------------------------------------------------------------------------------
# driver
# ------------------------------------------------------------------------------------------
def analyze_run(root: str, run: str, log) -> dict:
    prof = P.load_profile(root)
    st = P.np_status(root, [run])
    if not st["complete"]:
        raise RuntimeError(f"{run}: NP scoring incomplete ({st['chunks_done']}/{st['chunks']} chunks) — "
                           "outcome analysis is not allowed before all pre-registered scoring of the run is done")
    full = P.is_full_run(run)
    for need in ["cheap.csv"] + (["extras.csv"] + (["census.csv"] if prof.census else []) if full else []):
        if not os.path.isfile(os.path.join(P.p_run(root, run), need)):
            raise RuntimeError(f"{run}: {need} is missing — run the label-free scoring stages (cheap, extras) before the analysis")
    out_dir = os.path.join(root, "analysis", run)
    os.makedirs(out_dir, exist_ok=True)
    R = load_run(root, run)
    test, val = R["test"], R["val"]
    mult = M.cluster_multiplicities(len(GROUPS), prof.boot_b, C.BOOT_SEED)
    res: dict = {"run": run, "spec": C.run_spec(run), "profile": prof.name, "boot_b": prof.boot_b,
                 "protocol": {"version": C.PROTOCOL_VERSION, "amendments": list(C.PROTOCOL_AMENDMENTS)}, "cohorts": {}}

    ptag = tau_tag(C.TAU_PRIMARY)
    tab, ev, info, sub = cohort_eval(test, val, ptag, mult)
    res["cohorts"][ptag] = info
    res["primary"] = primary_table(tab, ev, sub, val)
    tabs = [tab]
    legacy_vs_absz = {ptag: paired_ap(ev, "rdom_legacy", "sqrt6_absz1")}      # §10.1
    # sensitivity of the primary comparisons: complete cases and inverse-probability weights
    tcc, _, icc, _ = cohort_eval(test, val, ptag, mult, keys=("conf",) + SC.PRIMARY, complete_case=["rdom_local", "rdom_legacy"], budget_keys=())
    tcc["cohort"] = ptag + "_complete_case"
    tw, _, _, _ = cohort_eval(test, val, ptag, mult, keys=SC.KEY_SCORES, weighted=True)
    tw["cohort"] = ptag + "_ipw"
    tabs += [tcc, tw]
    res["primary"]["complete_case"] = {"n": icc["n"], "n_err": icc["n_err"],
                                        **{k: {"delta": float(tcc[tcc.score == k].iloc[0]["d_ap"]),
                                               "ci95": [float(tcc[tcc.score == k].iloc[0]["d_ap_lo"]), float(tcc[tcc.score == k].iloc[0]["d_ap_hi"])]} for k in SC.PRIMARY}}
    reps_primary = {k: ev[k]["ap_reps"] - ev["conf"]["ap_reps"] for k in SC.PRIMARY}
    np.savez_compressed(os.path.join(out_dir, "primary_bootstrap_reps.npz"), **reps_primary)

    if full:
        for tag in [tau_tag(t) for t in C.TAUS if t != C.TAU_PRIMARY] + ["D95"]:
            t2, ev2, i2, _ = cohort_eval(test, val, tag, mult)
            res["cohorts"][tag] = i2
            tabs.append(t2)
            legacy_vs_absz[tag] = paired_ap(ev2, "rdom_legacy", "sqrt6_absz1")
            del ev2
        res["retest"] = retest_analysis(R)
        res["extras"] = extras_analysis(R)
        res["mechanism"] = {tag: mechanism_analysis(test, tag) for tag in [tau_tag(t) for t in C.TAUS] + ["D95"]}
        cen = census_eval(root, run, R["pred_test"], val, mult)
        if cen is not None:
            atomic_to_csv(cen, os.path.join(out_dir, "census_scores.csv"))
    else:
        res["mechanism"] = {ptag: mechanism_analysis(test, ptag)}
    for tag, d in legacy_vs_absz.items():
        res["mechanism"][tag]["auprc_legacy_minus_sqrt6_absz1"] = d
    res["np_diagnostics"] = {"test_" + ptag: np_diagnostics(test[test[ptag] == 1]), "all_main": np_diagnostics(R["all"])}
    res["classifier"] = classifier_metrics(R["pred_test"], mult)
    atomic_to_csv(cohort_summary(R["pred_test"], test, mult), os.path.join(out_dir, "cohort_summary.csv"))
    atomic_to_csv(pd.concat(tabs, ignore_index=True), os.path.join(out_dir, "scores.csv"))
    per_rec = sub.groupby("record").agg(n=("is_error", "size"), n_err=("is_error", "sum"), pmax_median=("pmax", "median"),
                                        rdom_legacy_median=("rdom_legacy", "median"), rdom_local_median=("rdom_local", "median"),
                                        absz1_median=("absz1", "median")).reset_index()
    atomic_to_csv(per_rec, os.path.join(out_dir, "per_record_" + ptag + ".csv"))

    if full:
        rt = res.get("retest", {}).get("rdom_local", {}).get("spearman", float("nan"))
        p1, p2 = res["primary"]["comparisons"]["rdom_local"], res["primary"]["comparisons"]["rdom_legacy"]
        go = bool(p2["confirmed"] or (p1["confirmed"] and np.isfinite(rt) and rt >= 0.70))
        res["decision_DEC009"] = {"P1_confirmed": p1["confirmed"], "P2_confirmed": p2["confirmed"],
                                  "retest_spearman_local": rt, "GO": go}
    write_json(os.path.join(out_dir, "results.json"), res)
    log.info("%s analysed: n=%d, errors=%d (A95)", run, info["n"], info["n_err"])
    return res


def analyze(root: str, runs=None) -> dict:
    prof = P.load_profile(root)
    init_groups(root)
    log = get_logger("analyze", os.path.join(root, "logs", "analyze.log"))
    runs = runs or [r for r in prof.runs if P.np_status(root, [r])["complete"]]
    allres = {r: analyze_run(root, r, log) for r in runs}
    # seed-averaged co-primary estimates over the configuration-S runs that are complete
    s_runs = [r for r in ("R1", "R2", "R3") if os.path.isfile(os.path.join(root, "analysis", r, "primary_bootstrap_reps.npz"))]
    if len(s_runs) >= 2:
        avg = {"runs": s_runs}
        for k in SC.PRIMARY:
            reps = np.mean([np.load(os.path.join(root, "analysis", r, "primary_bootstrap_reps.npz"))[k] for r in s_runs], axis=0)
            pts = [read_json(os.path.join(root, "analysis", r, "results.json"))["primary"]["comparisons"][k]["delta"] for r in s_runs]
            avg[k] = {"delta_mean": float(np.mean(pts)), "delta_per_run": dict(zip(s_runs, pts)),
                      "ci95": list(M.percentile_ci(reps)), "p_boot": M.boot_p_two_sided(reps)}
        write_json(os.path.join(root, "analysis", "seed_average.json"), avg)
    return allres
