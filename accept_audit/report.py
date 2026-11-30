# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Tables, figures and text macros of the manuscript, generated only from ``<root>/analysis``
(PROTOCOL §15; display subsets fixed by Amendment 2, A2.1).

``make_report(root, out)`` writes a flat folder:

  tab_primary.tex        co-primary comparisons P1, P2 in R1; replication runs; seed average
  tab_scores_tau95.tex   every registered score on A(0.95)
  tab_budget_tau95.tex   budget metrics on A(0.95) for ``scores.BUDGET_TABLE_SCORES``
  tab_tau_sweep.tex      P1 / P2 across thresholds and in the deferred cohort
  tab_cohorts.tex        cohort sizes and error rates
  tab_classifier.tex     classifier and calibration
  tab_mechanism.tex      score as released vs sqrt(6)|z1*|, test–retest, label-free diagnostics
  tab_scores_cohorts.tex selected scores on A(0.90), A(0.98), D(0.95) (PROTOCOL 10.5)
  tab_census.tex         selected sampling-free scores on the complete accept sets (PROTOCOL 10.8)
  fig_delta_forest.pdf   Delta AUPRC of every score against 1 - p_max
  fig_budget_tau95.pdf   capture rate against the review budget (``scores.CURVE_SCORES``)
  fig_tau_sweep.pdf      Delta AUPRC of P1 / P2 across cohorts
  fig_mechanism.pdf      score as released against sqrt(6)|z1*|; test–retest of the score as described
  fig_pr_tau95.pdf       precision–recall curves (repository only)
  results_macros.tex     one \\newcommand per number the text may quote, with its source
  report_manifest.json   SHA-256 of the sources and of the files written

The ``.tex`` tables are ``tabular`` bodies (booktabs) without floats or captions.  No estimate is
computed here: every number is read from ``results.json``, ``scores.csv``, ``cohort_summary.csv``,
``census_scores.csv``, ``per_record_A95.csv``, ``seed_average.json`` or the data manifest; the only arithmetic is
formatting, k = ceil(alpha n), TP_k = precision * k = capture * m, rounding up of a bound and counts of rows.  Figures with per-anchor points read the same merged tables as the analysis.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from . import analysis as A
from . import config as C
from . import metrics as M
from . import pipeline as P
from . import scores as SC
from .cohorts import tau_tag
from .util import atomic_write_text, read_json, sha256_file, write_json

# ---- visual constants: validated categorical slots (blue, orange), inks and chrome ---------
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
SERIES = {"conf": (INK2, "o"), "rdom_local": (BLUE, "s"), "rdom_legacy": (ORANGE, "D")}
NAMES = {"conf": r"$1-p_{\max}$ (reference)", "rdom_local": r"onset score as described (P1)",
         "rdom_legacy": r"onset score as released (P2)"}
FAMILY_ORDER = ["np", "atypicality", "geometry", "hessian", "laplace", "ablation"]
FAMILY_NAME = {"np": "Newton--Puiseux onset score", "atypicality": "Distance from the training data",
               "geometry": "Distance to the decision boundary", "hessian": "Input derivatives",
               "laplace": "Laplace (parameter Hessian)", "ablation": "Ablations of the earlier version"}
# Display names (presentation only): one name per score, as in the article.  Keys and directions are those
# of the registry (scores.py), which is not changed.
LABEL = {
    "rdom_local": "as described (P1)", "rdom_legacy": "as released (P2)",
    "rdom_local_rev": r"as described, reversed ($1/r_{\mathrm{dom}}$)",
    "rdom_quad": r"as described, $N\!\to\!\infty$", "rdom_taylor": "as described, exact Taylor",
    "rdom_local_or": "as described, oriented", "rdom_legacy_or": "as released, oriented",
    "rdom_quad_or": r"as described, $N\!\to\!\infty$, oriented", "rdom_taylor_or": "as described, exact Taylor, oriented",
    "distrust": r"trust ratio $d_{\mathrm{pred}}/d_{\mathrm{other}}$ (uses predicted class)",
}
# scores shown in the census table and the table of the other cohorts (PROTOCOL 10.5, 10.8; presentation only)
COHORT_TABLE_SCORES = ("sqrt6_absz1", "xnorm", "maha", "knn", "distrust", "d1", "d2_lb", "hess_fro", "lap_var")
DIST_TAG = {"sqrt6_absz1": "AbsZ", "xnorm": "Xnorm", "maha": "Maha", "knn": "Knn", "distrust": "Trust"}


def label(k: str) -> str:
    return LABEL.get(k, SC.BY_KEY[k].label)


def duplicate_scores(s: pd.DataFrame) -> Dict[str, str]:
    """Oriented scores that no fold reversed and that equal a fixed registry score (same column and sign)."""
    out = {}
    for sc in SC.REGISTRY:
        if sc.rule != "oriented" or sc.key not in s.index or float(s.loc[sc.key, "frac_folds_flipped"]) != 0.0:
            continue
        for f in SC.REGISTRY:
            if f.rule == "fixed" and f.column == sc.column and f.sign == sc.sign and f.key in s.index:
                assert all(float(s.loc[sc.key, c]) == float(s.loc[f.key, c]) for c in ("ap", "auroc", "d_ap")), sc.key
                out[sc.key] = f.key
    return out
COHORTS = (("A90", r"$p_{\max}\ge 0.90$", "ANinety"), ("A95", r"$p_{\max}\ge 0.95$", "ANinetyFive"),
           ("A98", r"$p_{\max}\ge 0.98$", "ANinetyEight"), ("D95", r"$p_{\max}<0.95$", "DNinetyFive"))
PTAG = tau_tag(C.TAU_PRIMARY)
SCORE_TABLE_BUDGET = 0.05          # budget shown in the all-score table (all budgets: scores.csv)


# ------------------------------------------------------------------------------------------
# formatting
# ------------------------------------------------------------------------------------------
def _ok(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def _f(x, nd=3, plus=False) -> str:
    if not _ok(x):
        return "--"
    s = f"{float(x):+.{nd}f}" if plus else f"{float(x):.{nd}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def _ci(lo, hi, nd=3, plus=False) -> str:
    if not (_ok(lo) and _ok(hi)):
        return "--"
    return f"[{_f(lo, nd, plus)}, {_f(hi, nd, plus)}]"


def _p(p) -> str:
    if not _ok(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _e(x) -> str:
    if not _ok(x):
        return "--"
    m, e = f"{float(x):.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _tabular(spec: str, header: List[str], rows: List[List[str]]) -> str:
    out = ["% generated by accept_audit.report -- do not edit", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        out.append(r[0] if len(r) == 1 else " & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def _style():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "font.size": 8.5,
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlesize": 9, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "text.color": INK,
    })
    import matplotlib.pyplot as plt

    return plt


# ------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------
def tab_primary(root: str, res: Dict[str, dict]) -> str:
    labs = (("rdom_local", "P1: as described"), ("rdom_legacy", "P2: as released"))
    rows: List[List[str]] = []
    for run in ("R1", "R2", "R3", "R4"):
        if run not in res:
            continue
        cfg, seed, _ = C.run_spec(run)
        for k, lab in labs:
            c = res[run]["primary"]["comparisons"][k]
            rows.append([f"{run} ({cfg}, {seed})" if k == "rdom_local" else "", lab, _f(c["ap_score"]), _f(c["ap_conf"]),
                         _f(c["delta"], plus=True), _ci(*c["ci95"], plus=True), _p(c["p_boot"]),
                         _p(c["p_holm"]) if run == "R1" else "--"])
        rows.append(["\\addlinespace"])
    sa = os.path.join(root, "analysis", "seed_average.json")
    if os.path.isfile(sa):
        a = read_json(sa)
        for k, lab in labs:
            rows.append(["Mean of " + ", ".join(a["runs"]) if k == "rdom_local" else "", lab, "--", "--",
                         _f(a[k]["delta_mean"], plus=True), _ci(*a[k]["ci95"], plus=True), _p(a[k]["p_boot"]), "--"])
    if rows and rows[-1] == ["\\addlinespace"]:
        rows = rows[:-1]
    return _tabular("llrrrlrr", ["Run (features, seed)", "Score", "AUPRC", r"AUPRC of $1{-}p_{\max}$", r"$\Delta$AUPRC",
                                 "95\\% CI", "$p$", r"$p_{\mathrm{Holm}}$"], rows)


def tab_scores(scores: pd.DataFrame, cohort: str = PTAG) -> str:
    s = scores[scores["cohort"] == cohort].set_index("score")
    cap = f"capture@{SCORE_TABLE_BUDGET}"
    c = s.loc["conf"]
    rows: List[List[str]] = [[label("conf") + " (reference)", "fixed", _f(c["ap"]), _f(c["auroc"]), "--", "--", _f(c[cap]), _f(c["missing_frac"])]]
    for fam in FAMILY_ORDER:
        keys = [k.key for k in SC.REGISTRY if k.family == fam and k.key in s.index]
        if not keys:
            continue
        rows.append(["\\addlinespace"])
        rows.append([f"\\multicolumn{{8}}{{l}}{{\\emph{{{FAMILY_NAME[fam]}}}}} \\\\"])
        for k in keys:
            r = s.loc[k]
            rule = "fixed" if r["rule"] == "fixed" else f"oriented ({int(round(C.K_FOLDS * r['frac_folds_flipped']))}/{C.K_FOLDS} flipped)"
            rows.append([label(k), rule, _f(r["ap"]), _f(r["auroc"]), _f(r["d_ap"], plus=True),
                         _ci(r["d_ap_lo"], r["d_ap_hi"], plus=True), _f(r[cap]), _f(r["missing_frac"])])
    return _tabular("llrrrlrr", ["Score (larger = reviewed earlier)", "Direction", "AUPRC", "AUROC", r"$\Delta$AUPRC", "95\\% CI",
                                 f"Capture at {100 * SCORE_TABLE_BUDGET:g}\\%", "Missing"], rows)


def tab_budget(scores: pd.DataFrame, cohort: str = PTAG) -> str:
    s = scores[scores["cohort"] == cohort].set_index("score")
    keys = [k for k in SC.BUDGET_TABLE_SCORES if k in s.index]
    n = int(s.loc["conf", "n"])
    rows: List[List[str]] = []
    for a in C.BUDGETS:
        k_rev = int(math.ceil(a * n - 1e-9))
        for i, k in enumerate(keys):
            r = s.loc[k]
            rows.append([f"{100 * a:g}\\% ($k={k_rev}$)" if i == 0 else "", label(k), _f(r[f"precision@{a}"] * k_rev, 1),
                         _f(r[f"precision@{a}"]), _f(r[f"capture@{a}"]), _ci(r[f"capture@{a}_lo"], r[f"capture@{a}_hi"]),
                         "--" if k == "conf" else _f(r[f"d_capture@{a}"], plus=True),
                         "--" if k == "conf" else _ci(r[f"d_capture@{a}_lo"], r[f"d_capture@{a}_hi"], plus=True),
                         _f(r[f"residual@{a}"], 4)])
        rows.append(["\\addlinespace"])
    return _tabular("llrrrlrlr", ["Budget", "Score", r"$\mathrm{TP}_k$", "Precision", "Capture", "95\\% CI", r"$\Delta$capture",
                                  "95\\% CI", "Residual risk"], rows[:-1])


def tab_tau(scores: pd.DataFrame) -> str:
    """P1 and P2 by cohort; fits the text width at small size (anchors, errors, prevalence: tab_cohorts)."""
    rows = []
    for coh, lab, _ in COHORTS:
        s = scores[scores["cohort"] == coh].set_index("score")
        if len(s) == 0:
            continue
        rows.append([lab, _f(s.loc["conf", "ap"])] +
                    [f"{_f(s.loc[k, 'd_ap'], plus=True)} {_ci(s.loc[k, 'd_ap_lo'], s.loc[k, 'd_ap_hi'], plus=True)}" for k in SC.PRIMARY])
    return _tabular("lrll", ["Cohort", r"\shortstack{AUPRC\\$1{-}p_{\max}$}", r"\shortstack{P1: $\Delta$AUPRC\\{}[95\% CI]}",
                             r"\shortstack{P2: $\Delta$AUPRC\\{}[95\% CI]}"], rows)


def _cohort_columns(tab: pd.DataFrame, cohorts, conf_cells, count_label: str) -> str:
    """Rows: 1-p_max, then COHORT_TABLE_SCORES; columns: cohorts; cells: Delta AUPRC [95 % CI]."""
    by = {c: tab[tab["cohort"] == c].set_index("score") for c, _ in cohorts}
    rows = [[count_label] + [f"{int(by[c].loc['conf', 'n'])} / {int(by[c].loc['conf', 'n_err'])}" for c, _ in cohorts],
            [label("conf") + conf_cells[0]] + [conf_cells[1](by[c].loc["conf"]) for c, _ in cohorts], ["\\addlinespace"]]
    for k in COHORT_TABLE_SCORES:
        rows.append([label(k)] + [f"{_f(by[c].loc[k, 'd_ap'], plus=True)} {_ci(by[c].loc[k, 'd_ap_lo'], by[c].loc[k, 'd_ap_hi'], plus=True)}"
                                  for c, _ in cohorts])
    return _tabular("l" + "l" * len(cohorts), ["Score"] + [lab for _, lab in cohorts], rows)


def tab_census(census: pd.DataFrame) -> str:
    """PROTOCOL 10.8: sampling-free scores on the complete accept sets of R1 (2 000 replicates)."""
    cohorts = [(f"census_{tau_tag(t)}", f"$p_{{\\max}}\\ge {t:.2f}$") for t in C.TAUS]
    return _cohort_columns(census, cohorts, (" AUPRC / AUROC", lambda r: f"{_f(r['ap'])} / {_f(r['auroc'])}"), "Accepted beats / errors")


def tab_scores_cohorts(scores: pd.DataFrame) -> str:
    """PROTOCOL 10.5: the same scores on the audit samples of the other cohorts of R1."""
    cohorts = [(c, lab) for c, lab, _ in COHORTS if c != PTAG and (scores["cohort"] == c).any()]
    return _cohort_columns(scores, cohorts, (" AUPRC", lambda r: _f(r["ap"])), "Anchors / errors")


def tab_cohorts(cs: pd.DataFrame) -> str:
    lab = {c: l for c, l, _ in COHORTS}
    rows = []
    for r in cs.itertuples(index=False):
        rows.append([lab.get(r.cohort, r.cohort), str(int(r.pop_n)), _f(r.pop_frac_of_beats), str(int(r.pop_n_err)),
                     f"{_f(r.pop_error_rate, 4)} {_ci(r.pop_error_rate_lo, r.pop_error_rate_hi, 4)}", str(int(r.sample_n)),
                     str(int(r.sample_n_err)), _f(r.sample_prevalence, 4), f"{int(r.sample_records_with_errors)} / {int(r.sample_n_records)}",
                     f"{int(r.sample_groups_with_errors)} / {int(r.sample_n_groups)}", _f(r.sample_max_record_share_of_errors, 2)])
    return _tabular("lrrrlrrrrrr", ["Cohort", "Beats", "Share of beats", "Errors", "Error rate [95\\% CI]", "Anchors", "Errors", "Prevalence",
                                    "Records with errors", "Patients with errors", "Largest record share"], rows)


def tab_classifier(cl: dict) -> str:
    p = cl["pooled"]
    accs = [v["accuracy"] for v in cl["per_split"].values()]
    rows = [["Beats (N / V)", f"{p['n'] - p['n_V']} / {p['n_V']}"],
            ["Share of N beats (accuracy of always predicting N)", _f((p["n"] - p["n_V"]) / p["n"])],
            ["Accuracy", _f(p["accuracy"])],
            ["Error rate [95\\% CI]", f"{_f(p['error_rate'], 4)} {_ci(*p['error_rate_ci95'], 4)}"],
            ["Balanced accuracy", _f(p["balanced_accuracy"])], ["Sensitivity (V)", _f(p["sensitivity_V"])],
            ["Specificity", _f(p["specificity"])], ["Positive predictive value (V)", _f(p["ppv_V"])],
            ["AUROC", _f(p["auroc"])], ["AUPRC (V)", _f(p["auprc_V"])],
            ["ECE, raw / Platt", f"{_f(p['ece_raw'])} / {_f(p['ece_platt'])}"],
            ["Brier score, raw / Platt", f"{_f(p['brier_raw'])} / {_f(p['brier_platt'])}"],
            ["Negative log-likelihood, raw / Platt", f"{_f(p['nll_raw'])} / {_f(p['nll_platt'])}"],
            ["Accuracy per test fold (min / median / max)", f"{_f(min(accs))} / {_f(float(np.median(accs)))} / {_f(max(accs))}"]]
    return _tabular("lr", ["Quantity (test beats pooled over the ten folds)", "Value"], rows)


def _q3(d: dict, nd=2) -> str:
    if not d or "0.5" not in d:
        return "--"
    return f"{_f(d['0.5'], nd)} [{_f(d['0.25'], nd)}, {_f(d['0.75'], nd)}]"


def tab_mechanism(res: dict) -> str:
    m = res["mechanism"][PTAG]
    rows: List[List[str]] = [
        ["\\multicolumn{2}{l}{\\emph{Score as released and the anchor's feature modulus}} \\\\"],
        ["Spearman correlation of the score as released with $\\sqrt{6}\\,|z_1^\\star|$", _f(m["spearman"], 4)],
        ["Anchors with ratio within 1\\% / 5\\% of 1", f"{_f(m['frac_within_1pct'])} / {_f(m['frac_within_5pct'])}"],
        ["Median $|\\log_{10}(\\mathrm{ratio})|$", _f(m["median_abs_log10_ratio"], 4)],
        ["Shift identity $c_2 = \\max_b|a_2 + 3a_3z_1^\\star + 6a_4z_1^{\\star2}|$, largest relative error", _e(m["shift_identity_max_rel_err"])],
        ["Median share of $(\\mathrm{Im}\\,z_1^\\star)^2$ in $|z_1^\\star|^2$", _f(m["median_share_of_Im_z1_in_absz1_sq"])],
        ["AUPRC of the score as released minus AUPRC of $\\sqrt{6}\\,|z_1^\\star|$ [95\\% CI]",
         f"{_f(m['auprc_legacy_minus_sqrt6_absz1']['delta'], 4, plus=True)} {_ci(*m['auprc_legacy_minus_sqrt6_absz1']['ci95'], 4, plus=True)}"]]
    rt = res.get("retest", {})
    if "rdom_local" in rt:
        rows += [["\\addlinespace"], ["\\multicolumn{2}{l}{\\emph{Repeatability (second perturbation draw, same settings)}} \\\\"]]
        for k, lab in (("rdom_local", "as described"), ("rdom_legacy", "as released")):
            t = rt[k]
            rows += [[f"Test--retest Spearman, score {lab} [95\\% CI], $n={t['n_pairs']}$", f"{_f(t['spearman'])} {_ci(*t['spearman_ci95'])}"],
                     [f"\\quad median $|\\log_{{10}}(\\mathrm{{ratio}})|$, score {lab}", _f(t["median_abs_log10_ratio"])],
                     [f"\\quad Spearman between $\\Delta=0.05$ and $\\Delta=0.15$, score {lab}", _f(t["delta_sens_spearman"])]]
    ex = res.get("extras")
    if ex:
        sp = ex["spearman_" + PTAG]
        rows += [["\\addlinespace"], ["\\multicolumn{2}{l}{\\emph{What the score as described measures (label-free)}} \\\\"],
                 [f"Ratio of the $N\\to\\infty$ score at $\\Delta=0.15$ to $\\Delta=0.05$, median [IQR] ($\\Delta^2$ law: {ex['delta_ratio_prediction']:g})",
                  _q3(ex["quad_ratio_d15_d05"].get(PTAG, {}))]]
        if "sampled_ratio_d15_d05" in ex:
            rows.append(["\\quad same ratio for the sampled score as described (retest subset)", _q3(ex["sampled_ratio_d15_d05"]["rdom_local"])])
        for key, lab in (("rdom_local|rdom_quad", "sampled score with its $N\\to\\infty$ limit"),
                         ("rdom_quad|kappa", "$N\\to\\infty$ score with $\\lVert H\\rVert_2/\\lVert\\nabla g\\rVert$"),
                         ("rdom_quad|rdom_taylor", "$N\\to\\infty$ score with the exact-Taylor variant")):
            rows.append([f"Spearman, {lab} [95\\% CI]", f"{_f(sp[key]['spearman'])} {_ci(*sp[key]['ci95'])}"])
        kk = ex["kink"].get(PTAG, {})
        if kk:
            rows.append(["Anchors whose cube contains a non-smooth point of $g$, $\\Delta=0.05$ / $0.15$",
                         f"{_f(kk[f'share_cube_{C.NP_DELTA}_contains_kink'])} / {_f(kk[f'share_cube_{C.NP_DELTA_SENS}_contains_kink'])}"])
    d = res["np_diagnostics"]["all_main"]
    rows += [["\\addlinespace"], ["\\multicolumn{2}{l}{\\emph{Released surrogate fit (all anchors)}} \\\\"],
             ["Fits accepted / refitted", f"{_f(d['fit_ok_frac'], 4)} / {_f(d['refit_frac'], 4)}"],
             ["Anchors with branch exponents $\\{1,2,3,4\\}$", _f(d["frac_exponents_1234"], 4)],
             ["Median $\\max_b|a_2|$ / $|a_3|$ / $|a_4|$", " / ".join(_e(d["branch_coef_abs_q"][k].get("0.5")) for k in ("a2", "a3", "a4"))],
             ["Largest kink fraction; anchors with discarded samples", f"{_f(d['frac_kink_max'])}; {d['n_kept_lt_total']}"],
             ["Fidelity check: median Pearson (structural value 0.954)", _f(d["fit_corr_q"]["0.5"])],
             ["Fidelity check: median RMSE$/(\\lVert\\nabla g\\rVert\\Delta)$ (structural value 0.265)",
              _f(d["rmse_over_halfgrad_median"] / (2 * math.sqrt(3)))],
             ["Spearman of RMSE with $\\lVert\\nabla g\\rVert$", _f(d["spearman_rmse_gradnorm"])],
             ["Median $2\\lVert(c_{10},c_{01})\\rVert/\\lVert\\nabla g\\rVert$ (structural value 1)", _f(d["two_lin_over_gradnorm_q"]["0.5"])]]
    return _tabular("lr", ["Diagnostic (run R1)", "Value"], rows)


# ------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------
def _plain(label: str) -> str:
    return label.replace("--", "–")


def _mpl(label: str) -> str:
    """Registry labels are LaTeX; matplotlib's mathtext has no \\lVert / \\rVert."""
    return label.replace(r"\lVert", r"\Vert ").replace(r"\rVert", r"\Vert ")


PDF_METADATA = {"CreationDate": None}   # no time stamp in the PDFs: a re-run gives byte-identical figures
FOREST_SIZE_PT = (390.0, 210.0)   # natural size: the text width of the article (elsarticle review); text 7.5 pt
FOREST_FONT = 7.5
# shorter labels where the figure has no room for the table label (same scores, same order as the tables)
FIG_LABEL = {"rdom_local_rev": "as described, reversed", "distrust": "trust ratio (uses predicted class)",
             "d2_lb": r"2nd-order ($\lambda_{\max}$)", "d2_grad": r"2nd-order (along $\nabla g$)",
             "lap_var": "Laplace variance", "lap_conf": r"Laplace-moderated $1-p_{\max}$", "fit_rmse": "surrogate RMSE"}


def fig_forest(scores: pd.DataFrame, path: str, cohort: str = PTAG) -> None:
    """Delta AUPRC of every registry score (two panels, shared axis).  Oriented scores that no fold reversed are
    identical to their fixed version and are drawn once (label marked with a double dagger)."""
    plt = _style()
    s = scores[scores["cohort"] == cohort].set_index("score")
    dup = duplicate_scores(s)
    merged = set(dup.values())
    groups = []
    for fam in FAMILY_ORDER:
        ks = [k.key for k in SC.REGISTRY if k.family == fam and k.key in s.index and k.key not in dup]
        if ks:
            groups.append((fam, ks))
    sizes = [len(ks) + 1 for _, ks in groups]
    cut = min(range(1, len(groups)), key=lambda c: max(sum(sizes[:c]), sum(sizes[c:])))
    panels = [groups[:cut], groups[cut:]]
    nrow = max(sum(len(ks) + 1 for _, ks in pg) for pg in panels)
    lo = min(float(np.nanmin(s.loc[[k for _, ks in groups for k in ks], "d_ap_lo"])), 0.0)
    hi = max(float(np.nanmax(s.loc[[k for _, ks in groups for k in ks], "d_ap_hi"])), 0.0)
    # the axis ends at the next multiple of 0.1 beyond every whisker (margin: 5 % of the data range)
    m = 0.05 * (hi - lo)
    k0, k1 = int(np.floor((lo - m) / 0.1)), int(np.ceil((hi + m) / 0.1))
    fig, axes = plt.subplots(1, 2, figsize=(FOREST_SIZE_PT[0] / 72.0, FOREST_SIZE_PT[1] / 72.0), sharex=True)
    for ax, pg in zip(axes, panels):
        ax.axvline(0.0, color=AXIS, lw=0.9, zorder=1)
        yt, yl, y = [], [], nrow - 1
        heads = []
        for fam, ks in pg:
            heads.append((y, _plain(FAMILY_NAME[fam])))
            y -= 1
            for k in ks:
                r = s.loc[k]
                col = BLUE if k == "rdom_local" else ORANGE if k == "rdom_legacy" else MUTED
                oriented = SC.BY_KEY[k].rule == "oriented"
                if np.isfinite(r["d_ap_lo"]) and np.isfinite(r["d_ap_hi"]):
                    ax.plot([r["d_ap_lo"], r["d_ap_hi"]], [y, y], color=col, lw=1.3, solid_capstyle="round", zorder=2)
                ax.plot([r["d_ap"]], [y], marker=SERIES.get(k, (None, "o"))[1], ms=4.2, color=col, zorder=3,
                        mfc="white" if oriented else col, mec=col if oriented else "white", mew=0.9 if oriented else 0.6)
                yt.append(y)
                yl.append(_mpl(FIG_LABEL.get(k, label(k))) + (" \u2021" if k in merged else ""))
                y -= 1
        ax.heads = heads
        ax.set_yticks(yt)
        ax.set_yticklabels(yl, color=INK, fontsize=FOREST_FONT)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", labelsize=FOREST_FONT)
        ax.set_ylim(-0.6, nrow - 0.4)
        ax.set_xlim(0.1 * k0, 0.1 * k1)
        ax.set_xticks([0.1 * k for k in range(k0, k1 + 1) if k % 2 == 0])
        ax.set_xticks([0.1 * k for k in range(k0, k1 + 1)], minor=True)
        ax.xaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:.1f}")
        ax.grid(axis="x", which="minor")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    fig.supxlabel(r"$\Delta$AUPRC relative to $1-p_{\max}$ (estimate and 95 % CI)", fontsize=FOREST_FONT, y=0.0)
    fig.tight_layout(w_pad=0.8, pad=0.2)
    rend = fig.canvas.get_renderer()
    for ax in axes:      # family headers start where the score labels start and run into their empty data row
        x0 = min(t.get_window_extent(rend).x0 for t in ax.get_yticklabels())
        xa = ax.transAxes.inverted().transform((x0, 0.0))[0]
        for y, txt in ax.heads:
            ax.text(xa, y, txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=FOREST_FONT,
                    color=INK, fontweight="bold", clip_on=False, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)


def _pr_curve(y, s):
    """(recall, precision) at the distinct score values, prefixed so that ``step(where="pre")`` draws the
    staircase whose area is the average precision of PROTOCOL §8.2: height P_j on (R_{j-1}, R_j]."""
    r = M.Ranked.make(s, y)
    tp = np.cumsum(r.y_sorted)[r.group_end]
    cnt = (r.group_end + 1).astype(float)
    rec, prec = tp / tp[-1], tp / cnt
    return np.r_[0.0, rec], np.r_[prec[0], prec]


def fig_pr(test: pd.DataFrame, val: pd.DataFrame, scores: pd.DataFrame, path: str, cohort: str = PTAG) -> None:
    plt = _style()
    sub = test[test[cohort] == 1].reset_index(drop=True)
    y = sub["is_error"].values.astype(int)
    sm = SC.score_matrix(sub, val, keys=SC.CURVE_SCORES)
    s = scores[scores["cohort"] == cohort].set_index("score")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    prev = float(y.mean())
    top = prev
    for k in SC.CURVE_SCORES:
        rec, prec = _pr_curve(y, sm[k]["values"])
        ax.step(rec, prec, where="pre", color=SERIES[k][0], lw=1.6, label=f"{NAMES[k]}, AUPRC {s.loc[k, 'ap']:.3f}")
        top = max(top, float(np.max(prec)))
    ax.axhline(prev, color=AXIS, lw=1.0, ls=(0, (4, 3)), label=f"error prevalence {prev:.3f} (random order)", zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, min(1.0, 1.08 * top + 0.02))
    ax.set_xlabel("Recall (share of the errors reviewed)")
    ax.set_ylabel("Precision (error rate among reviewed)")
    ax.grid(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1, borderaxespad=0.0)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)


def fig_budget(scores: pd.DataFrame, path: str, cohort: str = PTAG) -> None:
    plt = _style()
    s = scores[scores["cohort"] == cohort].set_index("score")
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    from matplotlib.lines import Line2D

    xs = np.arange(len(C.BUDGETS))
    ax.hlines(list(C.BUDGETS), xs - 0.42, xs + 0.42, color=AXIS, lw=1.4, zorder=1)
    ax.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    top = 0.0
    keys = [k for k in SC.CURVE_SCORES if k in s.index]
    for j, k in enumerate(keys):
        col, mk = SERIES[k]
        v = np.array([s.loc[k, f"capture@{a}"] for a in C.BUDGETS])
        lo = np.array([s.loc[k, f"capture@{a}_lo"] for a in C.BUDGETS])
        hi = np.array([s.loc[k, f"capture@{a}_hi"] for a in C.BUDGETS])
        x = xs + (j - (len(keys) - 1) / 2) * 0.22
        ax.vlines(x, lo, hi, color=col, lw=1.4, zorder=2)
        ax.plot(x, v, ls="none", marker=mk, ms=5.5, color=col, mec="white", mew=1.0, label=NAMES[k], zorder=3, clip_on=False)
        top = max(top, float(np.nanmax(hi)), float(np.nanmax(v)))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{100 * a:g} %" for a in C.BUDGETS])
    ax.set_xlabel("Review budget (share of the accepted predictions reviewed)")
    ax.set_ylabel("Capture rate (share of the errors found)")
    ax.set_ylim(-0.03 * max(top, 0.1), 1.05 * max(top, 0.1))
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=AXIS, lw=1.4))
    labels.append("random order (capture = budget)")
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0.0, columnspacing=1.5)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)


def fig_tau(scores: pd.DataFrame, path: str) -> None:
    plt = _style()
    cohorts = [(c, l.replace(r"\ge", r"\geq")) for c, l, _ in COHORTS if (scores["cohort"] == c).any()]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.axhline(0.0, color=AXIS, lw=1.0, zorder=1)
    xs = np.arange(len(cohorts))
    for j, k in enumerate(SC.PRIMARY):
        col, mk = SERIES[k]
        rows = [scores[(scores["cohort"] == c) & (scores["score"] == k)].iloc[0] for c, _ in cohorts]
        x = xs + (j - 0.5) * 0.22
        ax.vlines(x, [r["d_ap_lo"] for r in rows], [r["d_ap_hi"] for r in rows], color=col, lw=1.4, zorder=2)
        ax.plot(x, [r["d_ap"] for r in rows], ls="none", marker=mk, ms=5.5, color=col, mec="white", mew=1.0, label=NAMES[k], zorder=3)
    if "D95" in [c for c, _ in cohorts]:
        ax.axvline(len(cohorts) - 1.5, color=GRID, lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([("accepted\n" if c != "D95" else "deferred\n") + l for c, l in cohorts])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel(r"$\Delta$AUPRC relative to $1-p_{\max}$")
    ax.grid(axis="y")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0.0, columnspacing=1.5)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)


def _loglog_identity(ax, x, y, color, marker):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if not ok.any():
        return 0
    lim = [min(x[ok].min(), y[ok].min()) * 0.7, max(x[ok].max(), y[ok].max()) * 1.4]
    ax.plot(lim, lim, color=AXIS, lw=1.0, zorder=1)
    ax.plot(x[ok], y[ok], ls="none", marker=marker, ms=3.2, color=color, mec="white", mew=0.3, alpha=0.85, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.annotate("identity", xy=(lim[0] ** 0.92 * lim[1] ** 0.08,) * 2, xytext=(7, -3), textcoords="offset points", ha="left", va="top",
                fontsize=7.5, color=INK2)
    return int(ok.sum())


def fig_mechanism(run: dict, res: dict, path: str, cohort: str = PTAG) -> None:
    plt = _style()
    t = run["test"]
    sub = t[t[cohort] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.15))
    ax = axes[0]
    n = _loglog_identity(ax, sub["sqrt6_absz1"].values.astype(float), sub["rdom_legacy"].values.astype(float), ORANGE, "D")
    ax.set_xlabel(r"$\sqrt{6}\,|z_1^\star|$ (modulus of the anchor's first feature)")
    ax.set_ylabel("onset score as released")
    ax.set_title(f"(a) As released: Spearman {res['mechanism'][cohort]['spearman']:.3f} (n = {n})", loc="left")
    ax.grid(True)
    ax = axes[1]
    npd = run["np"]
    ids = t.loc[t["RT"] == 1, "anchor_id"].values if "RT" in t.columns else np.array([], dtype=object)
    a = npd[npd["variant"] == "main"].set_index("anchor_id").reindex(ids)["rdom_local"].values.astype(float)
    b = npd[npd["variant"] == "retest"].set_index("anchor_id").reindex(ids)["rdom_local"].values.astype(float)
    n = _loglog_identity(ax, a, b, BLUE, "s")
    rt = res.get("retest", {}).get("rdom_local", {})
    ax.set_xlabel("onset score as described, first draw")
    ax.set_ylabel("onset score as described, second draw")
    ax.set_title(f"(b) As described, repeated: Spearman {rt.get('spearman', float('nan')):.2f} (n = {n})", loc="left")
    ax.grid(True)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# numbers quoted in the text
# ------------------------------------------------------------------------------------------
class _Macros:
    def __init__(self):
        self.lines = ["% generated by accept_audit.report -- one macro per number the text may quote; do not edit",
                      "% each line: \\newcommand{\\Name}{value}% source file : key"]
        self.names = set()

    def add(self, name: str, value, src: str):
        if not name.isalpha():
            raise ValueError(f"macro name {name!r} must consist of letters")
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        self.names.add(name)
        self.lines.append(f"\\newcommand{{\\{name}}}{{{value}}}% {src}")

    def num(self, name, x, nd, src, signed=False, pct=False):
        if not _ok(x):
            self.add(name, "n/a", src)
            return
        v = 100 * float(x) if pct else float(x)
        s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
        self.add(name, f"\\ensuremath{{{s}}}" if (signed or v < 0) else s, src)

    def integer(self, name, x, src):
        self.add(name, str(int(x)), src)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def results_macros(root: str, res: Dict[str, dict], scores: pd.DataFrame, cs: pd.DataFrame, manifest: dict) -> str:
    m = _Macros()
    r1 = res["R1"]
    src = "analysis/R1/results.json"
    # ---- design ------------------------------------------------------------------------
    for name, key in (("NRecords", "n_records"), ("NBeats", "n_beats"), ("NBeatsN", "n_N"), ("NBeatsV", "n_V")):
        m.integer(name, manifest[key], f"data/data_manifest.json : {key}")
    m.integer("NGroups", len(A.GROUPS), "data/data_manifest.json : patient groups of the records")
    if "im_mu_raw" in manifest:
        m.add("ImMuAbsMax", "\\ensuremath{" + _e(manifest["im_mu_raw"]["abs_max"]).strip("$") + "}", "data/data_manifest.json : im_mu_raw.abs_max")
    m.integer("BootB", r1["boot_b"], f"{src} : boot_b")
    # ---- classifier ----------------------------------------------------------------------
    p = r1["classifier"]["pooled"]
    m.num("ShareN", (p["n"] - p["n_V"]) / p["n"], 1, f"{src} : classifier.pooled (n - n_V)/n, per cent", pct=True)
    for name, key, nd in (("ClfAccuracy", "accuracy", 3), ("ClfBalAcc", "balanced_accuracy", 3), ("ClfSensV", "sensitivity_V", 3),
                          ("ClfSpec", "specificity", 3), ("ClfPPV", "ppv_V", 3), ("ClfAUROC", "auroc", 3), ("ClfAUPRC", "auprc_V", 3),
                          ("ClfECERaw", "ece_raw", 3), ("ClfECEPlatt", "ece_platt", 3), ("ClfBrierRaw", "brier_raw", 3),
                          ("ClfBrierPlatt", "brier_platt", 3), ("ClfNLLRaw", "nll_raw", 3), ("ClfNLLPlatt", "nll_platt", 3)):
        m.num(name, p[key], nd, f"{src} : classifier.pooled.{key}")
    m.num("ClfErrRate", p["error_rate"], 2, f"{src} : classifier.pooled.error_rate, per cent", pct=True)
    m.num("ClfErrLo", p["error_rate_ci95"][0], 2, f"{src} : classifier.pooled.error_rate_ci95[0], per cent", pct=True)
    m.num("ClfErrHi", p["error_rate_ci95"][1], 2, f"{src} : classifier.pooled.error_rate_ci95[1], per cent", pct=True)
    accs = [v["accuracy"] for v in r1["classifier"]["per_split"].values()]
    m.num("ClfAccFoldMin", min(accs), 3, f"{src} : classifier.per_split.*.accuracy (min)")
    m.num("ClfAccFoldMax", max(accs), 3, f"{src} : classifier.per_split.*.accuracy (max)")
    # ---- cohorts -------------------------------------------------------------------------
    csrc = "analysis/R1/cohort_summary.csv"
    for coh, _, nm in COHORTS:
        row = cs[cs["cohort"] == coh]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        m.integer(nm + "PopN", row["pop_n"], f"{csrc} : {coh}.pop_n")
        m.integer(nm + "PopErr", row["pop_n_err"], f"{csrc} : {coh}.pop_n_err")
        m.num(nm + "PopRate", row["pop_error_rate"], 2, f"{csrc} : {coh}.pop_error_rate, per cent", pct=True)
        m.num(nm + "PopRateLo", row["pop_error_rate_lo"], 2, f"{csrc} : {coh}.pop_error_rate_lo, per cent", pct=True)
        m.num(nm + "PopRateHi", row["pop_error_rate_hi"], 2, f"{csrc} : {coh}.pop_error_rate_hi, per cent", pct=True)
        m.num(nm + "Coverage", row["pop_frac_of_beats"], 1, f"{csrc} : {coh}.pop_frac_of_beats, per cent", pct=True)
        m.integer(nm + "SampleN", row["sample_n"], f"{csrc} : {coh}.sample_n")
        m.integer(nm + "SampleErr", row["sample_n_err"], f"{csrc} : {coh}.sample_n_err")
        m.num(nm + "SamplePrev", row["sample_prevalence"], 2, f"{csrc} : {coh}.sample_prevalence, per cent", pct=True)
        m.integer(nm + "RecordsWithErrors", row["sample_records_with_errors"], f"{csrc} : {coh}.sample_records_with_errors")
        m.integer(nm + "PatientsWithErrors", row["sample_groups_with_errors"], f"{csrc} : {coh}.sample_groups_with_errors")
        m.num(nm + "MaxRecordShare", row["sample_max_record_share_of_errors"], 0, f"{csrc} : {coh}.sample_max_record_share_of_errors, per cent", pct=True)
    # ---- co-primary comparisons ------------------------------------------------------------
    ssrc = "analysis/R1/scores.csv"
    m.num("ConfAP", r1["primary"]["comparisons"]["rdom_local"]["ap_conf"], 3, f"{src} : primary.comparisons.rdom_local.ap_conf")
    cref = scores[(scores["cohort"] == PTAG) & (scores["score"] == "conf")].iloc[0]
    m.num("ConfAUROC", cref["auroc"], 3, f"{ssrc} : {PTAG}.conf.auroc")
    for k, nm in (("rdom_local", "POne"), ("rdom_legacy", "PTwo")):
        c = r1["primary"]["comparisons"][k]
        pre = f"{src} : primary.comparisons.{k}"
        m.num(nm + "AP", c["ap_score"], 3, pre + ".ap_score")
        m.num(nm + "Delta", c["delta"], 3, pre + ".delta", signed=True)
        m.num(nm + "Lo", c["ci95"][0], 3, pre + ".ci95[0]", signed=True)
        m.num(nm + "Hi", c["ci95"][1], 3, pre + ".ci95[1]", signed=True)
        m.num(nm + "BCaLo", c["ci95_bca"][0], 3, pre + ".ci95_bca[0]", signed=True)
        m.num(nm + "BCaHi", c["ci95_bca"][1], 3, pre + ".ci95_bca[1]", signed=True)
        m.num(nm + "BonfLo", c["ci_bonferroni"][0], 3, pre + ".ci_bonferroni[0]", signed=True)
        m.num(nm + "BonfHi", c["ci_bonferroni"][1], 3, pre + ".ci_bonferroni[1]", signed=True)
        m.num(nm + "P", c["p_boot"], 3, pre + ".p_boot")
        m.num(nm + "PHolm", c["p_holm"], 3, pre + ".p_holm")
        for suffix, key in (("PText", "p_boot"), ("PHolmText", "p_holm")):
            m.add(nm + suffix, ("$p<0.001$" if c[key] < 0.001 else f"$p={c[key]:.3f}$") if _ok(c[key]) else "n/a", pre + "." + key + " as text")
        m.add(nm + "Confirmed", "confirmed" if c["confirmed"] else "not confirmed", pre + ".confirmed")
        m.num(nm + "Missing", c["missing_frac"], 1, pre + ".missing_frac, per cent", pct=True)
        m.num(nm + "JackMin", c["jackknife_min"], 3, pre + ".jackknife_min", signed=True)
        m.num(nm + "JackMax", c["jackknife_max"], 3, pre + ".jackknife_max", signed=True)
        m.add(nm + "OriginalInside", "inside" if c["original_delta_inside_ci"] else "outside", pre + ".original_delta_inside_ci")
        cc = r1["primary"]["complete_case"][k]
        m.num(nm + "DeltaCC", cc["delta"], 3, f"{src} : primary.complete_case.{k}.delta", signed=True)
        m.num(nm + "CCLo", cc["ci95"][0], 3, f"{src} : primary.complete_case.{k}.ci95[0]", signed=True)
        m.num(nm + "CCHi", cc["ci95"][1], 3, f"{src} : primary.complete_case.{k}.ci95[1]", signed=True)
        w = scores[(scores["cohort"] == PTAG + "_ipw") & (scores["score"] == k)]
        if len(w):
            m.num(nm + "DeltaIPW", w.iloc[0]["d_ap"], 3, f"{ssrc} : {PTAG}_ipw.{k}.d_ap", signed=True)
            m.num(nm + "IPWLo", w.iloc[0]["d_ap_lo"], 3, f"{ssrc} : {PTAG}_ipw.{k}.d_ap_lo", signed=True)
            m.num(nm + "IPWHi", w.iloc[0]["d_ap_hi"], 3, f"{ssrc} : {PTAG}_ipw.{k}.d_ap_hi", signed=True)
        for run, rn in (("R2", "RTwo"), ("R3", "RThree"), ("R4", "RFour")):
            if run in res:
                cr = res[run]["primary"]["comparisons"][k]
                pr = f"analysis/{run}/results.json : primary.comparisons.{k}"
                m.num(nm + "Delta" + rn, cr["delta"], 3, pr + ".delta", signed=True)
                m.num(nm + "Lo" + rn, cr["ci95"][0], 3, pr + ".ci95[0]", signed=True)
                m.num(nm + "Hi" + rn, cr["ci95"][1], 3, pr + ".ci95[1]", signed=True)
    m.integer("CompleteCaseN", r1["primary"]["complete_case"]["n"], f"{src} : primary.complete_case.n")
    m.integer("CompleteCaseErr", r1["primary"]["complete_case"]["n_err"], f"{src} : primary.complete_case.n_err")
    sa = os.path.join(root, "analysis", "seed_average.json")
    if os.path.isfile(sa):
        a = read_json(sa)
        m.add("SeedAvgRuns", ", ".join(a["runs"]), "analysis/seed_average.json : runs")
        for k, nm in (("rdom_local", "POne"), ("rdom_legacy", "PTwo")):
            m.num(nm + "DeltaAvg", a[k]["delta_mean"], 3, f"analysis/seed_average.json : {k}.delta_mean", signed=True)
            m.num(nm + "AvgLo", a[k]["ci95"][0], 3, f"analysis/seed_average.json : {k}.ci95[0]", signed=True)
            m.num(nm + "AvgHi", a[k]["ci95"][1], 3, f"analysis/seed_average.json : {k}.ci95[1]", signed=True)
            m.num(nm + "AvgP", a[k]["p_boot"], 3, f"analysis/seed_average.json : {k}.p_boot")
    if "decision_DEC009" in r1:
        m.add("DecisionGO", "GO" if r1["decision_DEC009"]["GO"] else "NO-GO", f"{src} : decision_DEC009.GO")
    # ---- mechanism, repeatability, label-free descriptives -----------------------------------
    for run, rn in (("R1", ""), ("R2", "RTwo"), ("R3", "RThree"), ("R4", "RFour")):
        if run in res and PTAG in res[run].get("mechanism", {}):
            mm = res[run]["mechanism"][PTAG]
            pr = f"analysis/{run}/results.json : mechanism.{PTAG}"
            m.num("MechSpearman" + rn, mm["spearman"], 4, pr + ".spearman")
            m.num("MechWithinOnePct" + rn, mm["frac_within_1pct"], 1, pr + ".frac_within_1pct, per cent", pct=True)
            m.num("MechWithinFivePct" + rn, mm["frac_within_5pct"], 1, pr + ".frac_within_5pct, per cent", pct=True)
    mm = r1["mechanism"][PTAG]
    m.num("MechMedLogRatio", mm["median_abs_log10_ratio"], 4, f"{src} : mechanism.{PTAG}.median_abs_log10_ratio")
    m.add("MechShiftIdErr", _e(mm["shift_identity_max_rel_err"]), f"{src} : mechanism.{PTAG}.shift_identity_max_rel_err")
    m.num("MechImShare", mm["median_share_of_Im_z1_in_absz1_sq"], 1, f"{src} : mechanism.{PTAG}.median_share_of_Im_z1_in_absz1_sq, per cent", pct=True)
    lz = mm["auprc_legacy_minus_sqrt6_absz1"]
    m.num("MechLegacyMinusAbsZ", lz["delta"], 4, f"{src} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.delta", signed=True)
    m.num("MechLegacyMinusAbsZLo", lz["ci95"][0], 4, f"{src} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.ci95[0]", signed=True)
    m.num("MechLegacyMinusAbsZHi", lz["ci95"][1], 4, f"{src} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.ci95[1]", signed=True)
    leg_vs_abs = scores[(scores["cohort"] == PTAG) & (scores["score"].isin(["rdom_legacy", "sqrt6_absz1"]))].set_index("score")
    if len(leg_vs_abs) == 2:
        m.num("AbsZAP", leg_vs_abs.loc["sqrt6_absz1", "ap"], 3, f"{ssrc} : {PTAG}.sqrt6_absz1.ap")
    rt = r1.get("retest", {})
    if "rdom_local" in rt:
        m.integer("RetestN", rt["rdom_local"]["n_pairs"], f"{src} : retest.rdom_local.n_pairs")
        for k, nm in (("rdom_local", "RetestLocal"), ("rdom_legacy", "RetestLegacy")):
            m.num(nm, rt[k]["spearman"], 2, f"{src} : retest.{k}.spearman")
            m.num(nm + "Lo", rt[k]["spearman_ci95"][0], 2, f"{src} : retest.{k}.spearman_ci95[0]")
            m.num(nm + "Hi", rt[k]["spearman_ci95"][1], 2, f"{src} : retest.{k}.spearman_ci95[1]")
            m.num(nm + "MedLogRatio", rt[k]["median_abs_log10_ratio"], 2, f"{src} : retest.{k}.median_abs_log10_ratio")
            m.num(nm + "DeltaSens", rt[k]["delta_sens_spearman"], 2, f"{src} : retest.{k}.delta_sens_spearman")
    ex = r1.get("extras")
    if ex:
        q = ex["quad_ratio_d15_d05"].get(PTAG, {})
        for nm, key in (("QuadRatioMed", "0.5"), ("QuadRatioQOne", "0.25"), ("QuadRatioQThree", "0.75")):
            m.num(nm, q.get(key), 1, f"{src} : extras.quad_ratio_d15_d05.{PTAG}[{key}]")
        m.num("DeltaLawPrediction", ex["delta_ratio_prediction"], 0, f"{src} : extras.delta_ratio_prediction")
        if "sampled_ratio_d15_d05" in ex:
            q = ex["sampled_ratio_d15_d05"]["rdom_local"]
            for nm, key in (("SampledRatioMed", "0.5"), ("SampledRatioQOne", "0.25"), ("SampledRatioQThree", "0.75")):
                m.num(nm, q.get(key), 1, f"{src} : extras.sampled_ratio_d15_d05.rdom_local[{key}]")
        for key, nm in (("rdom_quad|kappa", "SpearmanQuadKappa"), ("rdom_local|rdom_quad", "SpearmanLocalQuad"),
                        ("rdom_quad|rdom_taylor", "SpearmanQuadTaylor"), ("rdom_local|kappa", "SpearmanLocalKappa")):
            e = ex["spearman_" + PTAG][key]
            m.num(nm, e["spearman"], 2, f"{src} : extras.spearman_{PTAG}[{key}].spearman")
            m.num(nm + "Lo", e["ci95"][0], 2, f"{src} : extras.spearman_{PTAG}[{key}].ci95[0]")
            m.num(nm + "Hi", e["ci95"][1], 2, f"{src} : extras.spearman_{PTAG}[{key}].ci95[1]")
        kk = ex["kink"].get(PTAG, {})
        if kk:
            m.num("KinkShareSmall", kk[f"share_cube_{C.NP_DELTA}_contains_kink"], 1, f"{src} : extras.kink.{PTAG}.share_cube_{C.NP_DELTA}_contains_kink, per cent", pct=True)
            m.num("KinkShareLarge", kk[f"share_cube_{C.NP_DELTA_SENS}_contains_kink"], 1, f"{src} : extras.kink.{PTAG}.share_cube_{C.NP_DELTA_SENS}_contains_kink, per cent", pct=True)
    d = r1["np_diagnostics"]["all_main"]
    dsrc = f"{src} : np_diagnostics.all_main"
    m.integer("NPEvaluations", d["n"], dsrc + ".n")
    m.num("FitOkFrac", d["fit_ok_frac"], 1, dsrc + ".fit_ok_frac, per cent", pct=True)
    m.num("RefitFrac", d["refit_frac"], 1, dsrc + ".refit_frac, per cent", pct=True)
    m.num("FracExponents", d["frac_exponents_1234"], 1, dsrc + ".frac_exponents_1234, per cent", pct=True)
    m.num("NPSecondsMedian", d["time_s_median"], 1, dsrc + ".time_s_median")
    m.num("FidelityPearsonMed", d["fit_corr_q"]["0.5"], 3, dsrc + ".fit_corr_q[0.5]")
    m.num("FidelityRmseRatioMed", d["rmse_over_halfgrad_median"] / (2 * math.sqrt(3)), 3, dsrc + ".rmse_over_halfgrad_median / (2 sqrt 3)")
    m.num("FidelityPearsonTheory", 26 / 45 * math.sqrt(30 / 11), 4, "constant (26/45) sqrt(30/11); tests/test_structural_constants.py")
    m.num("FidelityRmseTheory", math.sqrt(19 / 270), 4, "constant sqrt(19/270); tests/test_structural_constants.py")
    # ---- secondary scores on the primary cohort ------------------------------------------------
    sec = scores[(scores["cohort"] == PTAG) & (~scores["score"].isin(("conf",) + SC.PRIMARY))]
    m.integer("NSecondaryScores", len(sec), f"{ssrc} : rows of cohort {PTAG} other than conf, P1, P2")
    m.integer("NSecondaryAbove", int((sec["d_ap_lo"] > 0).sum()), f"{ssrc} : {PTAG} secondary scores with d_ap_lo > 0 (unadjusted intervals)")
    m.integer("NSecondaryBelow", int((sec["d_ap_hi"] < 0).sum()), f"{ssrc} : {PTAG} secondary scores with d_ap_hi < 0 (unadjusted intervals)")
    # ---- added after the analysis (presentation only; every value is read from the analysis outputs) ---------
    s_p = scores[scores["cohort"] == PTAG].set_index("score")
    dup = duplicate_scores(s_p)
    m.integer("NSecondaryDuplicates", len(dup), f"{ssrc} : {PTAG} oriented secondary scores with 0 flipped folds identical to a fixed score")
    m.integer("NSecondaryAboveDistinct", int((sec[~sec["score"].isin(list(dup))]["d_ap_lo"] > 0).sum()),
              f"{ssrc} : {PTAG} secondary scores with d_ap_lo > 0, duplicates removed")
    # 5 % budget (PROTOCOL 8.2; Table S6)
    a5 = 0.05
    nA = int(s_p.loc["conf", "n"])
    m.integer("BudgetFiveK", int(math.ceil(a5 * nA - 1e-9)), f"{ssrc} : ceil(0.05 * {PTAG}.conf.n)")
    for k, nm in (("conf", "Conf"), ("rdom_local", "POne"), ("rdom_legacy", "PTwo"), ("sqrt6_absz1", "AbsZ"), ("maha", "Maha")):
        tp = float(s_p.loc[k, f"capture@{a5}"]) * float(s_p.loc[k, "n_err"])
        m.add("BudgetFiveTP" + nm, str(int(round(tp))) if abs(tp - round(tp)) < 1e-9 else f"{tp:.1f}",
              f"{ssrc} : {PTAG}.{k}.capture@0.05 * n_err")
        m.num("BudgetFiveResidual" + nm, s_p.loc[k, f"residual@{a5}"], 4, f"{ssrc} : {PTAG}.{k}.residual@0.05")
    # distance scores on the other cohorts of R1 (PROTOCOL 10.5)
    for coh, _, cn in COHORTS:
        if coh == PTAG or not (scores["cohort"] == coh).any():
            continue
        sc_ = scores[scores["cohort"] == coh].set_index("score")
        for k, tg in DIST_TAG.items():
            pre = f"{ssrc} : {coh}.{k}"
            m.num("DistDelta" + tg + cn, sc_.loc[k, "d_ap"], 3, pre + ".d_ap", signed=True)
            m.num("DistDelta" + tg + cn + "Lo", sc_.loc[k, "d_ap_lo"], 3, pre + ".d_ap_lo", signed=True)
            m.num("DistDelta" + tg + cn + "Hi", sc_.loc[k, "d_ap_hi"], 3, pre + ".d_ap_hi", signed=True)
    # census of the complete accept sets (PROTOCOL 10.8)
    cpath = os.path.join(root, "analysis", "R1", "census_scores.csv")
    if os.path.isfile(cpath):
        ce = pd.read_csv(cpath)
        csrc2 = "analysis/R1/census_scores.csv"
        for t, tn in ((0.90, "Ninety"), (0.95, "NinetyFive"), (0.98, "NinetyEight")):
            tag = f"census_{tau_tag(t)}"
            cc = ce[ce["cohort"] == tag].set_index("score")
            if len(cc) == 0:
                continue
            m.num("CensusConfAP" + tn, cc.loc["conf", "ap"], 3, f"{csrc2} : {tag}.conf.ap")
            m.num("CensusConfAUROC" + tn, cc.loc["conf", "auroc"], 3, f"{csrc2} : {tag}.conf.auroc")
            for k, tg in DIST_TAG.items():
                pre = f"{csrc2} : {tag}.{k}"
                m.num("Census" + tg + "Delta" + tn, cc.loc[k, "d_ap"], 3, pre + ".d_ap", signed=True)
                m.num("Census" + tg + "Delta" + tn + "Lo", cc.loc[k, "d_ap_lo"], 3, pre + ".d_ap_lo", signed=True)
                m.num("Census" + tg + "Delta" + tn + "Hi", cc.loc[k, "d_ap_hi"], 3, pre + ".d_ap_hi", signed=True)
    # mechanism check and classifier sensitivity in R2-R4 (PROTOCOL 10.1, 10.6, 10.7)
    for run, rn in (("R2", "RTwo"), ("R3", "RThree"), ("R4", "RFour")):
        if run not in res:
            continue
        pr = f"analysis/{run}/results.json"
        lz = res[run].get("mechanism", {}).get(PTAG, {}).get("auprc_legacy_minus_sqrt6_absz1")
        if lz:
            m.num("MechLegacyMinusAbsZ" + rn, lz["delta"], 4, f"{pr} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.delta", signed=True)
            m.num("MechLegacyMinusAbsZ" + rn + "Lo", lz["ci95"][0], 4, f"{pr} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.ci95[0]", signed=True)
            m.num("MechLegacyMinusAbsZ" + rn + "Hi", lz["ci95"][1], 4, f"{pr} : mechanism.{PTAG}.auprc_legacy_minus_sqrt6_absz1.ci95[1]", signed=True)
        if "classifier" in res[run]:
            m.num("ClfSensV" + rn, res[run]["classifier"]["pooled"]["sensitivity_V"], 3, f"{pr} : classifier.pooled.sensitivity_V")
    # records below the cap of 100 accepted beats in the audit sample (PROTOCOL 5)
    prpath = os.path.join(root, "analysis", "R1", "per_record_A95.csv")
    if os.path.isfile(prpath):
        prr = pd.read_csv(prpath)
        cap = int(P.load_profile(root).cap_accept) if os.path.isfile(os.path.join(root, "profile.json")) else 100
        m.integer("ANinetyFiveRecordsBelowCap", int((prr["n"] < cap).sum()), f"analysis/R1/per_record_A95.csv : records with n < {cap}")
        m.integer("ANinetyFiveMinAnchorsRecord", int(prr["n"].min()), "analysis/R1/per_record_A95.csv : min n")
    if "im_mu_raw" in manifest:
        x = float(manifest["im_mu_raw"]["abs_max"])
        e = int(math.floor(math.log10(x)))
        m.add("ImMuAbsMaxBound", f"\\ensuremath{{{math.ceil(x / 10 ** e * 10 - 1e-9) / 10:.1f}\\times10^{{{e}}}}}",
              "data/data_manifest.json : im_mu_raw.abs_max, rounded up to two significant digits")
    return m.text()


# ------------------------------------------------------------------------------------------
def make_report(root: str, out: str) -> dict:
    os.makedirs(out, exist_ok=True)
    A.init_groups(root)
    res = {}
    for run in ("R1", "R2", "R3", "R4"):
        f = os.path.join(root, "analysis", run, "results.json")
        if os.path.isfile(f):
            res[run] = read_json(f)
    if "R1" not in res:
        raise RuntimeError("run R1 has not been analysed")
    adir = os.path.join(root, "analysis", "R1")
    scores = pd.read_csv(os.path.join(adir, "scores.csv"))
    cs = pd.read_csv(os.path.join(adir, "cohort_summary.csv"))
    manifest = read_json(os.path.join(P.p_data(root), "data_manifest.json"))
    prof = P.load_profile(root)
    stamp = "" if prof.name == "protocol" else "SMOKE PROFILE -- SYNTHETIC STAND-IN DATA -- NOT A RESULT"
    files = {
        "tab_primary.tex": tab_primary(root, res), "tab_scores_tau95.tex": tab_scores(scores), "tab_budget_tau95.tex": tab_budget(scores),
        "tab_tau_sweep.tex": tab_tau(scores), "tab_cohorts.tex": tab_cohorts(cs), "tab_classifier.tex": tab_classifier(res["R1"]["classifier"]),
        "tab_mechanism.tex": tab_mechanism(res["R1"]), "results_macros.tex": results_macros(root, res, scores, cs, manifest),
        "tab_scores_cohorts.tex": tab_scores_cohorts(scores),
    }
    census_path = os.path.join(adir, "census_scores.csv")
    if os.path.isfile(census_path):
        files["tab_census.tex"] = tab_census(pd.read_csv(census_path))
    for name, text in files.items():
        atomic_write_text(os.path.join(out, name), (f"% {stamp}\n" if stamp else "") + text)
    run = A.load_run(root, "R1")
    fig_forest(scores, os.path.join(out, "fig_delta_forest.pdf"))
    fig_pr(run["test"], run["val"], scores, os.path.join(out, "fig_pr_tau95.pdf"))
    fig_budget(scores, os.path.join(out, "fig_budget_tau95.pdf"))
    fig_tau(scores, os.path.join(out, "fig_tau_sweep.pdf"))
    fig_mechanism(run, res["R1"], os.path.join(out, "fig_mechanism.pdf"))
    sources = [os.path.join(root, "analysis", r, "results.json") for r in res] + [os.path.join(adir, "scores.csv"), os.path.join(adir, "cohort_summary.csv")]
    sources += [p for p in (census_path, os.path.join(adir, "per_record_A95.csv")) if os.path.isfile(p)]
    if os.path.isfile(os.path.join(root, "analysis", "seed_average.json")):
        sources.append(os.path.join(root, "analysis", "seed_average.json"))
    man = {"root": os.path.abspath(root), "profile": prof.name, "stamp": stamp,
           "protocol": {"version": C.PROTOCOL_VERSION, "amendments": list(C.PROTOCOL_AMENDMENTS)},
           "sources": {os.path.relpath(p, root): sha256_file(p) for p in sources},
           "outputs": {f: sha256_file(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f != "report_manifest.json"}}
    write_json(os.path.join(out, "report_manifest.json"), man)
    return man
