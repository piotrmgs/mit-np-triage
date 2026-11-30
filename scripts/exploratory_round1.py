# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Exploratory analyses requested in the internal review, round 1 -- NOT pre-registered.

Every number written by this script is exploratory: it was requested by internal reviewers after the
pre-registered analysis was complete; it is computed from existing outputs of the run root only (anchor
tables, predictions, sampling-free and Newton-Puiseux scores, features, stored weights); no score is
re-computed and no model is re-trained; nothing here changes or enters a pre-registered result.

Intervals: 95 % percentile intervals of a patient-cluster bootstrap.  Analyses of the whole design use the
protocol's replicates (default_rng(BOOT_SEED).multinomial over the 42 patient groups, B = boot_b of the run
root); analyses of a patient subgroup resample the patients of that subgroup (same seed, same B).
Scores, their directions and validation-based orientations are those of the registry (accept_audit/scores.py).

    python3 scripts/exploratory_round1.py --root runs/protocol_v1 --out results/exploratory

Writes to --out: exploratory.json (every number with its definition), error_types.csv, auroc.csv,
subgroups.csv, conformal_alpha.csv, exploratory_macros.tex (one macro per number; each line names its
source key in exploratory.json).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from accept_audit import analysis as A  # noqa: E402
from accept_audit import config as C  # noqa: E402
from accept_audit import metrics as M  # noqa: E402
from accept_audit import pipeline as P  # noqa: E402
from accept_audit import scores as SC  # noqa: E402

LABEL = "exploratory, requested in internal review, not pre-registered"
SCORES = ("conf", "rdom_local", "rdom_legacy", "sqrt6_absz1", "xnorm", "maha", "knn", "distrust")
TAG = {"conf": "Conf", "rdom_local": "Desc", "rdom_legacy": "Rel", "sqrt6_absz1": "AbsZ", "xnorm": "Xnorm",
       "maha": "Maha", "knn": "Knn", "distrust": "Trust"}
V_ONLY = ("109", "111", "118", "124", "207", "214")   # records without any beat annotated N (data manifest)


# ------------------------------------------------------------------------------------------
# AUROC from patient-pair counts (exact; all anchors of a patient share its bootstrap weight)
# ------------------------------------------------------------------------------------------
def pair_counts(score, y, grp, n_grp):
    """C[g, h] = sum over (positive of group g, negative of group h) of 1[s+ > s-] + 1/2 1[s+ = s-]."""
    s = M.clean_score(score)
    pos, neg = y == 1, y == 0
    sp, gp = s[pos], grp[pos]
    Cm = np.zeros((n_grp, n_grp))
    for h in range(n_grp):
        sn = np.sort(s[neg & (grp == h)])
        if len(sn) == 0 or len(sp) == 0:
            continue
        lt = np.searchsorted(sn, sp, side="left")
        le = np.searchsorted(sn, sp, side="right")
        Cm[:, h] = np.bincount(gp, weights=lt + 0.5 * (le - lt), minlength=n_grp)
    npos = np.bincount(grp[pos], minlength=n_grp).astype(float)
    nneg = np.bincount(grp[neg], minlength=n_grp).astype(float)
    return Cm, npos, nneg


def auroc_from_pairs(Cm, npos, nneg, mult, mask=None):
    """AUROC per replicate (rows of mult; a row of ones = point estimate) over the pairs allowed by mask."""
    Mk = np.ones_like(Cm) if mask is None else mask.astype(float)
    num = np.einsum("bg,gh,bh->b", mult, Cm * Mk, mult)
    den = np.einsum("bg,gh,bh->b", mult, np.outer(npos, nneg) * Mk, mult)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[~(den > 0)] = np.nan
    return out


def auroc_stats(score, y, grp, n_grp, mult, mask=None):
    Cm, npos, nneg = pair_counts(score, y, grp, n_grp)
    pt = float(auroc_from_pairs(Cm, npos, nneg, np.ones((1, n_grp)), mask)[0])
    reps = auroc_from_pairs(Cm, npos, nneg, mult, mask)
    lo, hi = M.percentile_ci(reps)
    Mk = np.ones_like(Cm) if mask is None else mask
    pairs = float((np.outer(npos, nneg) * Mk).sum())
    return {"auroc": pt, "lo": lo, "hi": hi, "n_pairs": pairs, "n_pos": int(npos.sum()), "n_neg": int(nneg.sum())}


def ap_delta_stats(vals, y, grp, mult, ref="conf", chunk=500):
    """AUPRC of every score and its difference to ref, with bootstrap intervals."""
    ranked = {k: M.Ranked.make(v, y) for k, v in vals.items()}
    pt = {k: float(M.ap(r)[0]) for k, r in ranked.items()}
    reps = {k: [] for k in ranked}
    for s in range(0, len(mult), chunk):
        W = M.group_weights(mult[s:s + chunk], grp)
        for k, r in ranked.items():
            reps[k].append(M.ap(r, W))
    reps = {k: np.concatenate(v) for k, v in reps.items()}
    out = {}
    for k in ranked:
        lo, hi = M.percentile_ci(reps[k])
        dlo, dhi = M.percentile_ci(reps[k] - reps[ref])
        out[k] = {"ap": pt[k], "ap_lo": lo, "ap_hi": hi, "d_ap": pt[k] - pt[ref], "d_ap_lo": dlo, "d_ap_hi": dhi}
    return out


def check_against_metrics(score, y, grp, n_grp, mult):
    """The pair-count AUROC equals accept_audit.metrics.auroc (point estimate and first replicates)."""
    Cm, npos, nneg = pair_counts(score, y, grp, n_grp)
    r = M.Ranked.make(score, y)
    a = auroc_from_pairs(Cm, npos, nneg, mult[:20])
    b = M.auroc(r, M.group_weights(mult[:20], grp))
    p0 = auroc_from_pairs(Cm, npos, nneg, np.ones((1, n_grp)))[0]
    assert np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True) and abs(p0 - M.auroc(r)[0]) < 1e-12


# ------------------------------------------------------------------------------------------
def legacy_test_records(path):
    """Record IDs of the held-out test folds of the January 2026 runs (positional parse of the table)."""
    recs = set()
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(\d{5})\s*&\s*([0-9,\s]+)\\\\", line)
        if m:
            recs |= {x.strip() for x in m.group(2).split(",") if x.strip()}
    return recs


def conformal_alpha(pv: pd.DataFrame):
    """Per split: miscoverage levels at which split-conformal singleton sets equal the accept sets.

    Calibration set = the validation predictions of the split (the same records that fitted the Platt map);
    nonconformity 1 - p(true label).  For q < 0.5 the prediction set is {y_hat} iff p_max >= 1 - q(alpha);
    tau(alpha) >= t  <=>  alpha >= 1 - #{p_true >= t}/(n + 1);  tau(alpha) <= t  <=>  alpha < 1 - #{p_true > t}/(n + 1).
    """
    rows = []
    for k, d in pv.groupby("split"):
        p1 = 1.0 / (1.0 + np.exp(-d["g"].values))
        pt = np.where(d["label"].values == 1, p1, 1.0 - p1)
        n = len(pt)
        rows.append({"split": int(k), "n_cal": n,
                     "alpha_tau_ge_0.90": 1.0 - np.sum(pt >= 0.90) / (n + 1.0),
                     "alpha_tau_ge_0.95": 1.0 - np.sum(pt >= 0.95) / (n + 1.0),
                     "alpha_tau_ge_0.98": 1.0 - np.sum(pt >= 0.98) / (n + 1.0),
                     "alpha_tau_le_0.98": 1.0 - np.sum(pt > 0.98) / (n + 1.0)})
    return pd.DataFrame(rows)


def output_moduli(root, run, df):
    """min_k |o_k| at the anchors (float64 forward pass of the stored weights, as accept_audit.model_fn)."""
    import torch

    from accept_audit.model_fn import PARAM_KEYS
    out = np.full(len(df), np.nan)
    for k in sorted(df["split"].unique()):
        sd = torch.load(os.path.join(P.p_split(root, run, int(k)), "model.pt"), map_location="cpu")
        W1r, W1i, b1r, b1i, W2r, W2i, b2r, b2i = (sd[p].detach().to(torch.float64) for p in PARAM_KEYS)
        bias = float(np.float32(C.MODRELU_BIAS))
        ix = np.flatnonzero(df["split"].values == k)
        x = torch.tensor(df.iloc[ix][["x0", "x1", "x2", "x3"]].values, dtype=torch.float64)
        xr, xi = x[:, :2], x[:, 2:]
        hr = xr @ W1r.T - xi @ W1i.T + b1r
        hi = xi @ W1r.T + xr @ W1i.T + b1i
        mag = torch.sqrt(torch.clamp(hr * hr + hi * hi, min=1e-9))
        sc = (mag + bias) / mag
        ar, ai = sc * hr, sc * hi
        orr = ar @ W2r.T - ai @ W2i.T + b2r
        oi = ai @ W2r.T + ar @ W2i.T + b2i
        mod = torch.sqrt(orr * orr + oi * oi).numpy()
        d_raw = df.iloc[ix]["d_raw"].values.astype(np.float64)
        assert np.max(np.abs((mod[:, 1] - mod[:, 0]) - d_raw)) < 1e-6, "forward pass does not reproduce d_raw"
        out[ix] = mod.min(axis=1)
    return out


# ------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--root", default="runs/protocol_v1")
    ap_.add_argument("--out", default="results/exploratory")
    ap_.add_argument("--legacy", default=os.path.join(REPO, "legacy_jan2026", "tables", "test_records_per_seed.tex"))
    a = ap_.parse_args(argv)
    root, out = a.root, a.out
    os.makedirs(out, exist_ok=True)
    prof = P.load_profile(root)
    if prof.name != "protocol":
        print("note: smoke profile -- synthetic stand-in data, not a result")
    A.init_groups(root)
    G = len(A.GROUPS)
    mult = M.cluster_multiplicities(G, prof.boot_b, C.BOOT_SEED)          # the protocol's replicates
    res = {"label": LABEL, "root_profile": prof.name, "boot_b": int(prof.boot_b), "boot_seed": int(C.BOOT_SEED),
           "n_groups": G, "interval": "95 % percentile, patient-cluster bootstrap"}

    # ---------------- E1: error types (all runs; audit sample and complete accept sets) -----------------
    et_rows = []
    runs = {}
    for run in ("R1", "R2", "R3", "R4"):
        if not os.path.isfile(os.path.join(P.p_run(root, run), "anchors.csv")):
            continue
        R = A.load_run(root, run)
        runs[run] = R
        te = R["pred_test"]
        cohorts = [("A95", R["test"][R["test"]["A95"] == 1])]
        if run == "R1":
            cohorts = [(c, R["test"][R["test"][c] == 1]) for c in ("A90", "A95", "A98", "D95")]
        for tag, sub in cohorts:
            e = sub[sub["is_error"] == 1]
            et_rows.append({"run": run, "set": "audit sample", "cohort": tag, "n": len(sub), "n_true_V": int((sub["label"] == 1).sum()),
                            "errors": len(e), "errors_V_to_N": int((e["label"] == 1).sum()), "errors_N_to_V": int((e["label"] == 0).sum())})
        pops = [("A95", te[te["pmax"] >= 0.95])]
        if run == "R1":
            pops = [("A90", te[te["pmax"] >= 0.90]), ("A95", te[te["pmax"] >= 0.95]), ("A98", te[te["pmax"] >= 0.98]), ("D95", te[te["pmax"] < 0.95])]
        for tag, sub in pops:
            e = sub[sub["is_error"] == 1]
            et_rows.append({"run": run, "set": "complete set", "cohort": tag, "n": len(sub), "n_true_V": int((sub["label"] == 1).sum()),
                            "errors": len(e), "errors_V_to_N": int((e["label"] == 1).sum()), "errors_N_to_V": int((e["label"] == 0).sum())})
    et = pd.DataFrame(et_rows)
    et["share_V_to_N"] = et["errors_V_to_N"] / et["errors"]
    et.to_csv(os.path.join(out, "error_types.csv"), index=False)
    # consistency with the pre-registered cohort summary of R1
    cs = pd.read_csv(os.path.join(root, "analysis", "R1", "cohort_summary.csv")).set_index("cohort")
    for tag in ("A90", "A95", "A98", "D95"):
        r = et[(et.run == "R1") & (et.cohort == tag) & (et.set == "complete set")].iloc[0]
        s = et[(et.run == "R1") & (et.cohort == tag) & (et.set == "audit sample")].iloc[0]
        assert r["n"] == cs.loc[tag, "pop_n"] and r["errors"] == cs.loc[tag, "pop_n_err"], tag
        assert s["n"] == cs.loc[tag, "sample_n"] and s["errors"] == cs.loc[tag, "sample_n_err"], tag
    res["error_types"] = et.to_dict(orient="records")

    # ---------------- R1 audit sample A95: scores of the registry -------------------------------------
    R1 = runs["R1"]
    test, val = R1["test"], R1["val"]
    sub = test[test["A95"] == 1].reset_index(drop=True)
    sm = SC.score_matrix(sub, val, keys=SCORES)
    vals = {k: sm[k]["values"] for k in SCORES}
    y_err = sub["is_error"].values.astype(int)
    y_v = (sub["label"].values == 1).astype(int)
    grp = sub["gidx"].values
    for k in SCORES:
        check_against_metrics(vals[k], y_err, grp, G, mult)
    au_rows = []

    def add(analysis, subset, ymask, yy, mask_fn=None, keys=SCORES):
        for k in keys:
            sel = np.flatnonzero(ymask)
            mask = None if mask_fn is None else mask_fn
            st = auroc_stats(vals[k][sel], yy[sel], grp[sel], G, mult, mask)
            au_rows.append({"analysis": analysis, "subset": subset, "score": k, **st})

    allm = np.ones(len(sub), bool)
    add("V vs N (target: true class V)", "A95 anchors", allm, y_v)
    add("errors (pooled)", "A95 anchors", allm, y_err)
    add("errors (pooled)", "true V", y_v == 1, y_err)
    add("errors (pooled)", "true N", y_v == 0, y_err)
    add("errors (pooled)", "predicted N", sub["pred"].values == 0, y_err)
    add("errors (pooled)", "predicted V", sub["pred"].values == 1, y_err)
    # within-patient pairs: diagonal of the patient-pair matrix
    add("errors (within patient)", "A95 anchors", allm, y_err, np.eye(G, dtype=bool))
    # within-split pairs (each patient group is in exactly one test fold)
    fold_of_group = np.full(G, -1)
    for g, k in zip(grp, sub["split"].values):
        fold_of_group[g] = k
    same_fold = fold_of_group[:, None] == fold_of_group[None, :]
    add("errors (within split)", "A95 anchors", allm, y_err, same_fold)
    # within-record pairs: records 201 and 202 form one patient group; count pairs per record
    rec = sub["record"].astype(str).values
    for k in SCORES:
        s = M.clean_score(vals[k])
        num = np.zeros((1 + len(mult),))
        den = np.zeros((1 + len(mult),))
        mm = np.vstack([np.ones((1, G)), mult])
        for r_ in np.unique(rec):
            ix = np.flatnonzero(rec == r_)
            yy = y_err[ix]
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            Cm, npos, nneg = pair_counts(s[ix], yy, np.zeros(len(ix), int), 1)
            g = grp[ix[0]]
            num += mm[:, g] ** 2 * Cm[0, 0]
            den += mm[:, g] ** 2 * npos[0] * nneg[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = num / den
        v[~(den > 0)] = np.nan
        lo, hi = M.percentile_ci(v[1:])
        au_rows.append({"analysis": "errors (within record)", "subset": "A95 anchors", "score": k, "auroc": float(v[0]), "lo": lo, "hi": hi,
                        "n_pairs": float(den[0]), "n_pos": int(y_err.sum()), "n_neg": int((1 - y_err).sum())})
    au = pd.DataFrame(au_rows)
    total_pairs = float(y_err.sum() * (1 - y_err).sum())
    au["share_of_all_pairs"] = au["n_pairs"] / total_pairs
    au.to_csv(os.path.join(out, "auroc.csv"), index=False)
    res["auroc"] = au.to_dict(orient="records")
    res["n_error_correct_pairs_A95"] = total_pairs

    # per-split AUROC (descriptive) and records with both classes
    per_split = []
    for k, d in sub.groupby("split"):
        yy = d["is_error"].values.astype(int)
        if 0 < yy.sum() < len(yy):
            ix = d.index.values
            per_split.append({"split": int(k), "n": len(d), "errors": int(yy.sum()),
                              **{f"auroc_{s_}": float(M.auroc(M.Ranked.make(vals[s_][ix], yy))[0]) for s_ in SCORES}})
    ps = pd.DataFrame(per_split)
    res["per_split"] = ps.to_dict(orient="records")
    res["per_split_summary"] = {"n_splits_with_both_classes": int(len(ps)), "auroc_conf_min": float(ps["auroc_conf"].min()),
                                "auroc_conf_max": float(ps["auroc_conf"].max()),
                                "n_splits_absz_above_conf": int((ps["auroc_sqrt6_absz1"] > ps["auroc_conf"]).sum()),
                                "n_splits_rel_above_conf": int((ps["auroc_rdom_legacy"] > ps["auroc_conf"]).sum())}
    per_rec = sub.groupby("record").agg(err_rate=("is_error", "mean"), mean_absz=("sqrt6_absz1", "mean"))
    from scipy.stats import spearmanr
    res["record_level_spearman_error_rate_vs_mean_sqrt6_absz1"] = float(spearmanr(per_rec["err_rate"], per_rec["mean_absz"])[0])
    res["n_records_A95"] = int(len(per_rec))

    # ---------------- subgroups of patients: never tested in Jan 2026 / without V-only records ----------
    leg = legacy_test_records(a.legacy)
    tested_groups = sorted({C.PATIENT_GROUP[r] for r in leg if r in C.PATIENT_GROUP})
    res["legacy_test_records"] = sorted(leg)
    res["legacy_test_records_not_in_design"] = sorted(r for r in leg if r not in C.PATIENT_GROUP)
    res["legacy_tested_patient_groups"] = tested_groups
    gname = np.array(A.GROUPS)[grp]
    vonly_groups = sorted({C.PATIENT_GROUP[r] for r in V_ONLY})
    sg_rows = []
    for name, keep in (("patients never tested in the January 2026 runs", ~np.isin(gname, tested_groups)),
                       ("patients tested in the January 2026 runs", np.isin(gname, tested_groups)),
                       ("without the six records that have no N beat", ~np.isin(gname, vonly_groups))):
        ix = np.flatnonzero(keep)
        gl = np.unique(grp[ix])
        loc = np.searchsorted(gl, grp[ix])
        ml = M.cluster_multiplicities(len(gl), prof.boot_b, C.BOOT_SEED)
        st = ap_delta_stats({k: vals[k][ix] for k in SCORES}, y_err[ix], loc, ml)
        e_ix = ix[y_err[ix] == 1]
        for k in SCORES:
            sg_rows.append({"subgroup": name, "score": k, "n_patients": int(len(gl)), "n_anchors": int(len(ix)),
                            "errors": int(y_err[ix].sum()), "patients_with_errors": int(len(np.unique(grp[e_ix]))), **st[k]})
    sg = pd.DataFrame(sg_rows)
    sg.to_csv(os.path.join(out, "subgroups.csv"), index=False)
    res["subgroups"] = sg.to_dict(orient="records")

    # ---------------- rounding residue Im z1 ------------------------------------------------------------
    z = np.load(os.path.join(P.p_data(root), "features.npz"))
    lab = (z["label"] == 1).astype(int)
    g_all = A.group_idx(z["record"].astype(str))
    im_abs = np.abs(z["feat_raw"][:, 2].astype(np.float64))
    st_v = auroc_stats(im_abs, lab, g_all, G, mult)
    st_v_re = auroc_stats(np.abs(z["feat_raw"][:, 0].astype(np.float64)), lab, g_all, G, mult)
    st_err = auroc_stats(np.abs(sub["x2"].values.astype(np.float64)), y_err, grp, G, mult)
    ap_err = ap_delta_stats({"conf": vals["conf"], "abs_x2": np.abs(sub["x2"].values.astype(np.float64))}, y_err, grp, mult)
    res["residue"] = {
        "auroc_V_vs_N_raw_abs_Im_z1_all_beats": st_v, "auroc_V_vs_N_raw_abs_Re_z1_all_beats": st_v_re,
        "spearman_raw_abs_Im_z1_vs_window_amplitude_all_beats": float(spearmanr(im_abs, z["amp_max"].astype(np.float64))[0]),
        "auroc_errors_A95_standardized_abs_Im_z1": st_err, "auprc_errors_A95_standardized_abs_Im_z1": ap_err["abs_x2"],
        "n_beats": int(len(lab)), "n_V": int(lab.sum()),
    }

    # ---------------- concentration at tau = 0.98 -------------------------------------------------------
    a98 = test[test["A98"] == 1]
    by = a98.groupby("record")["is_error"].sum().sort_values(ascending=False)
    top = str(by.index[0])
    t98 = a98[a98["record"] == top]
    te = R1["pred_test"]
    rec_all = te[te["record"] == top]
    pop98 = rec_all[rec_all["pmax"] >= 0.98]
    v_all = rec_all[rec_all["label"] == 1]
    res["concentration_A98"] = {
        "top_record": top, "top_record_errors_in_sample": int(t98["is_error"].sum()), "sample_errors": int(a98["is_error"].sum()),
        "top_record_anchors_in_sample": int(len(t98)), "top_record_sample_errors_V_to_N": int(((t98["is_error"] == 1) & (t98["label"] == 1)).sum()),
        "top_record_accepted_beats_tau_0.98": int(len(pop98)), "top_record_accepted_errors_tau_0.98": int(pop98["is_error"].sum()),
        "top_record_sensitivity_V_all_test_beats": float((v_all["pred"] == 1).mean()) if len(v_all) else float("nan"),
        "top_record_n_V_beats": int(len(v_all)), "second_record": str(by.index[1]), "second_record_errors_in_sample": int(by.iloc[1]),
    }

    # ---------------- conformal miscoverage levels for tau in [0.90, 0.98] ---------------------------------
    ca = conformal_alpha(R1["pred_val"])
    ca.to_csv(os.path.join(out, "conformal_alpha.csv"), index=False)
    res["conformal_alpha"] = {"per_split": ca.to_dict(orient="records"),
                              **{f"{c}_{f}": float(getattr(ca[c], f)()) for c in ca.columns if c.startswith("alpha") for f in ("min", "median", "max")}}

    # ---------------- smallest output modulus at the anchors (non-smooth points of the logits) ------------
    mo = output_moduli(root, "R1", sub)
    res["output_modulus_A95"] = {"min": float(np.nanmin(mo)), "q01": float(np.nanquantile(mo, 0.01)),
                                 "median": float(np.nanmedian(mo)), "share_ge_0.35": float(np.mean(mo >= 0.35)), "n": int(len(mo))}

    with open(os.path.join(out, "exploratory.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
        f.write("\n")
    with open(os.path.join(out, "exploratory_macros.tex"), "w", encoding="utf-8") as f:
        f.write(macros(res))
    print(f"wrote {out}/ (exploratory; {LABEL})")
    return 0


# ------------------------------------------------------------------------------------------
# macros
# ------------------------------------------------------------------------------------------
def macros(res: dict) -> str:
    src = "results/exploratory/exploratory.json"
    L = [f"% generated by scripts/exploratory_round1.py -- {LABEL.upper()}; do not edit",
         "% each line: \\newcommand{\\Name}{value}% source key in " + src + " (every number here is " + LABEL + ")"]
    names = set()

    def add(name, value, key):
        assert name.isalpha() and name not in names, name
        names.add(name)
        L.append(f"\\newcommand{{\\{name}}}{{{value}}}% {LABEL}; {src} : {key}")

    def num(name, x, nd, key, signed=False, pct=False):
        v = 100 * x if pct else x
        if v is None or not math.isfinite(v):
            add(name, "n/a", key)
            return
        s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
        add(name, f"\\ensuremath{{{s}}}" if (signed or v < 0) else s, key)

    et = pd.DataFrame(res["error_types"])
    r = et[(et.run == "R1") & (et.set == "audit sample") & (et.cohort == "A95")].iloc[0]
    add("ExpErrVN", int(r.errors_V_to_N), "error_types[R1, audit sample, A95].errors_V_to_N")
    add("ExpErrNV", int(r.errors_N_to_V), "error_types[R1, audit sample, A95].errors_N_to_V")
    num("ExpErrVNPct", r.share_V_to_N, 1, "error_types[R1, audit sample, A95].share_V_to_N, per cent", pct=True)
    add("ExpNTrueV", int(r.n_true_V), "error_types[R1, audit sample, A95].n_true_V")
    num("ExpTrueVPct", r.n_true_V / r.n, 1, "error_types[R1, audit sample, A95].n_true_V / n, per cent", pct=True)
    p = et[(et.run == "R1") & (et.set == "complete set") & (et.cohort == "A95")].iloc[0]
    num("ExpErrVNPopPct", p.share_V_to_N, 1, "error_types[R1, complete set, A95].share_V_to_N, per cent", pct=True)
    add("ExpErrVNPop", int(p.errors_V_to_N), "error_types[R1, complete set, A95].errors_V_to_N")
    r4 = et[(et.run == "R4") & (et.set == "audit sample") & (et.cohort == "A95")]
    if len(r4):
        add("ExpErrVNRFour", int(r4.iloc[0].errors_V_to_N), "error_types[R4, audit sample, A95].errors_V_to_N")
        add("ExpErrRFour", int(r4.iloc[0].errors), "error_types[R4, audit sample, A95].errors")

    au = pd.DataFrame(res["auroc"])

    def au_macro(prefix, analysis, subset, keys, ci=True):
        for k in keys:
            row = au[(au.analysis == analysis) & (au.subset == subset) & (au.score == k)].iloc[0]
            key = f"auroc[{analysis} | {subset} | {k}]"
            num(prefix + TAG[k], row.auroc, 3, key + ".auroc")
            if ci:
                num(prefix + TAG[k] + "Lo", row.lo, 3, key + ".lo")
                num(prefix + TAG[k] + "Hi", row.hi, 3, key + ".hi")

    fam = ("sqrt6_absz1", "xnorm", "maha", "knn", "rdom_legacy", "conf")
    au_macro("ExpSepVN", "V vs N (target: true class V)", "A95 anchors", fam)
    au_macro("ExpWithinV", "errors (pooled)", "true V", fam)
    au_macro("ExpWithinN", "errors (pooled)", "true N", fam)
    au_macro("ExpWithinPredN", "errors (pooled)", "predicted N", fam)
    au_macro("ExpWithinRec", "errors (within record)", "A95 anchors", fam)
    au_macro("ExpWithinPat", "errors (within patient)", "A95 anchors", fam)
    au_macro("ExpWithinSplit", "errors (within split)", "A95 anchors", fam)
    for subset, nm in (("predicted N", "PredN"), ("predicted V", "PredV")):
        row = au[(au.analysis == "errors (pooled)") & (au.subset == subset) & (au.score == "conf")].iloc[0]
        add(f"Exp{nm}Anchors", int(row.n_pos + row.n_neg), f"auroc[errors (pooled) | {subset} | conf].n_pos + n_neg")
        add(f"Exp{nm}Err", int(row.n_pos), f"auroc[errors (pooled) | {subset} | conf].n_pos")
    rr = au[(au.analysis == "errors (within record)") & (au.score == "conf")].iloc[0]
    num("ExpWithinRecPairsPct", rr.share_of_all_pairs, 1, "auroc[errors (within record) | A95 anchors | conf].share_of_all_pairs, per cent", pct=True)
    add("ExpWithinRecPairs", int(rr.n_pairs), "auroc[errors (within record) | A95 anchors | conf].n_pairs")
    add("ExpAllPairs", int(res["n_error_correct_pairs_A95"]), "n_error_correct_pairs_A95")
    ps = res["per_split_summary"]
    num("ExpSplitConfMin", ps["auroc_conf_min"], 3, "per_split_summary.auroc_conf_min")
    num("ExpSplitConfMax", ps["auroc_conf_max"], 3, "per_split_summary.auroc_conf_max")
    add("ExpSplitsBoth", ps["n_splits_with_both_classes"], "per_split_summary.n_splits_with_both_classes")
    add("ExpSplitsAbsZAboveConf", ps["n_splits_absz_above_conf"], "per_split_summary.n_splits_absz_above_conf")
    num("ExpRecordSpearman", res["record_level_spearman_error_rate_vs_mean_sqrt6_absz1"], 2, "record_level_spearman_error_rate_vs_mean_sqrt6_absz1")

    sg = pd.DataFrame(res["subgroups"])
    for name, nm in (("patients never tested in the January 2026 runs", "NewPat"), ("patients tested in the January 2026 runs", "OldPat"),
                     ("without the six records that have no N beat", "NoVOnly")):
        d = sg[sg.subgroup == name].set_index("score")
        key = f"subgroups[{name}"
        add(f"Exp{nm}N", int(d.loc["conf", "n_patients"]), key + "].n_patients")
        add(f"Exp{nm}Anchors", int(d.loc["conf", "n_anchors"]), key + "].n_anchors")
        add(f"Exp{nm}Err", int(d.loc["conf", "errors"]), key + "].errors")
        add(f"Exp{nm}PatientsWithErrors", int(d.loc["conf", "patients_with_errors"]), key + "].patients_with_errors")
        num(f"Exp{nm}APConf", d.loc["conf", "ap"], 3, key + " | conf].ap")
        for k, t in (("rdom_legacy", ""), ("rdom_local", "Desc"), ("sqrt6_absz1", "AbsZ"), ("xnorm", "Xnorm"), ("maha", "Maha"), ("knn", "Knn")):
            num(f"Exp{nm}Delta{t}", d.loc[k, "d_ap"], 3, key + f" | {k}].d_ap", signed=True)
            num(f"Exp{nm}Delta{t}Lo", d.loc[k, "d_ap_lo"], 3, key + f" | {k}].d_ap_lo", signed=True)
            num(f"Exp{nm}Delta{t}Hi", d.loc[k, "d_ap_hi"], 3, key + f" | {k}].d_ap_hi", signed=True)
    add("ExpLegacyTestRecords", len(res["legacy_test_records"]), "len(legacy_test_records)")
    add("ExpLegacyTestedPatients", len(res["legacy_tested_patient_groups"]), "len(legacy_tested_patient_groups)")

    rs = res["residue"]
    num("ExpResidueAUROCV", rs["auroc_V_vs_N_raw_abs_Im_z1_all_beats"]["auroc"], 3, "residue.auroc_V_vs_N_raw_abs_Im_z1_all_beats.auroc")
    num("ExpResidueAUROCVLo", rs["auroc_V_vs_N_raw_abs_Im_z1_all_beats"]["lo"], 3, "residue.auroc_V_vs_N_raw_abs_Im_z1_all_beats.lo")
    num("ExpResidueAUROCVHi", rs["auroc_V_vs_N_raw_abs_Im_z1_all_beats"]["hi"], 3, "residue.auroc_V_vs_N_raw_abs_Im_z1_all_beats.hi")
    num("ExpResidueAUROCErr", rs["auroc_errors_A95_standardized_abs_Im_z1"]["auroc"], 3, "residue.auroc_errors_A95_standardized_abs_Im_z1.auroc")
    num("ExpResidueAUROCErrLo", rs["auroc_errors_A95_standardized_abs_Im_z1"]["lo"], 3, "residue.auroc_errors_A95_standardized_abs_Im_z1.lo")
    num("ExpResidueAUROCErrHi", rs["auroc_errors_A95_standardized_abs_Im_z1"]["hi"], 3, "residue.auroc_errors_A95_standardized_abs_Im_z1.hi")
    num("ExpResidueAPErr", rs["auprc_errors_A95_standardized_abs_Im_z1"]["ap"], 3, "residue.auprc_errors_A95_standardized_abs_Im_z1.ap")
    num("ExpResidueSpearmanAmp", rs["spearman_raw_abs_Im_z1_vs_window_amplitude_all_beats"], 2, "residue.spearman_raw_abs_Im_z1_vs_window_amplitude_all_beats")

    c98 = res["concentration_A98"]
    add("ExpTopRecordNinetyEight", c98["top_record"], "concentration_A98.top_record")
    add("ExpTopRecordErrNinetyEight", c98["top_record_errors_in_sample"], "concentration_A98.top_record_errors_in_sample")
    add("ExpTopRecordAnchorsNinetyEight", c98["top_record_anchors_in_sample"], "concentration_A98.top_record_anchors_in_sample")
    add("ExpTopRecordVNNinetyEight", c98["top_record_sample_errors_V_to_N"], "concentration_A98.top_record_sample_errors_V_to_N")
    add("ExpTopRecordPopErrNinetyEight", c98["top_record_accepted_errors_tau_0.98"], "concentration_A98.top_record_accepted_errors_tau_0.98")
    add("ExpTopRecordPopNNinetyEight", c98["top_record_accepted_beats_tau_0.98"], "concentration_A98.top_record_accepted_beats_tau_0.98")
    num("ExpTopRecordSensV", c98["top_record_sensitivity_V_all_test_beats"], 2, "concentration_A98.top_record_sensitivity_V_all_test_beats")

    ca = res["conformal_alpha"]
    for c, nm in (("alpha_tau_ge_0.90", "AlphaNinety"), ("alpha_tau_le_0.98", "AlphaNinetyEight")):
        for f_, t in (("median", ""), ("min", "Min"), ("max", "Max")):
            num(f"ExpConformal{nm}{t}", ca[f"{c}_{f_}"], 2, f"conformal_alpha.{c}_{f_}")

    mo = res["output_modulus_A95"]
    num("ExpOutputModulusQOne", mo["q01"], 3, "output_modulus_A95.q01")
    num("ExpOutputModulusMin", mo["min"], 2, "output_modulus_A95.min")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
