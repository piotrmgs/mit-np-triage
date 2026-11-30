# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Facts about the ORIGINAL (January 2026) runs that the corrective write-up quotes.

Reads only the aggregate tables that survive from the original runs (``legacy_jan2026/tables``; the
per-anchor files and models of those runs are lost) and writes

  <out>/legacy_macros.tex   one \\newcommand per quoted number (comment = source file and column)
  <out>/legacy_facts.json   the same values with full precision

Nothing here is a result of the pre-registered re-analysis (PROTOCOL.md): these numbers describe the
withdrawn analysis.  No model and no raw data are needed.  Every value is recomputed by independent
code in ``tests/test_legacy_facts.py``.

Usage (from the repository root):
    python legacy_jan2026/legacy_facts.py [tables_dir] [out_dir]
Defaults: the folder ``tables`` next to this file, and the folder of this file.
"""
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ACCEPT = "highconf_accept_p95"


def compute(tables):
    """Return (facts, macros): ``facts`` maps name -> value, ``macros`` is a list of (name, text, source)."""

    def rows(name):
        with open(os.path.join(tables, name), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    facts = {}
    macros = []

    def add(name, value, src, fmt=None):
        facts[name] = value
        text = fmt.format(value) if fmt else str(value)
        macros.append((name, text, src))

    # --- per-seed record-cluster bootstrap of the original runs ---------------------------------
    cb = [r for r in rows("clusterboot_per_seed_auprc_and_delta.csv") if r["cohort"] == ACCEPT]
    deltas = [float(r["delta"]) for r in cb]
    contains0 = sum(1 for r in cb if float(r["delta_lo"]) <= 0.0 <= float(r["delta_hi"]))
    npos = [int(r["n_pos"]) for r in cb]
    k_pos = sum(d > 0 for d in deltas)
    n = len(deltas)
    p_sign = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(max(k_pos, n - k_pos), n + 1)) / 2 ** n)
    src = "clusterboot_per_seed_auprc_and_delta.csv"
    add("LegSeeds", n, src)
    add("LegCIContainZero", contains0, src + " (delta_lo <= 0 <= delta_hi)")
    add("LegSeedsPositive", k_pos, src + " (delta > 0)")
    add("LegSignTestP", p_sign, "two-sided exact sign test from LegSeedsPositive/LegSeeds", "{:.3f}")
    add("LegDeltaMin", min(deltas), src, "{:+.3f}")
    add("LegDeltaMax", max(deltas), src, "{:+.3f}")
    add("LegErrMin", min(npos), src + " (n_pos, accept cohort)")
    add("LegErrMax", max(npos), src + " (n_pos, accept cohort)")
    add("LegErrTotal", sum(npos), src + " (sum of n_pos over seeds, accept cohort)")
    unc = [int(r["n_pos"]) for r in rows("clusterboot_per_seed_auprc_and_delta.csv") if r["cohort"] == "uncertain"]
    add("LegUncErrList", ", ".join(str(v) for v in unc), src + " (n_pos, uncertain cohort, seeds in order)")

    # --- across-seed AUPRC table ------------------------------------------------------------------
    au = {(r["cohort"], r["score"]): r for r in rows("auprc_across_seeds_with_consistency.csv")}
    src = "auprc_across_seeds_with_consistency.csv"
    add("LegAPRdom", float(au[(ACCEPT, "Puiseux:r_dom")]["mean_auprc"]), src, "{:.3f}")
    add("LegAPRdomSD", float(au[(ACCEPT, "Puiseux:r_dom")]["sd_auprc"]), src, "{:.3f}")
    add("LegAPConf", float(au[(ACCEPT, "1-pmax")]["mean_auprc"]), src, "{:.3f}")
    add("LegAPConfSD", float(au[(ACCEPT, "1-pmax")]["sd_auprc"]), src, "{:.3f}")
    add("LegDeltaMean", float(au[(ACCEPT, "Puiseux:r_dom")]["mean_delta_vs_1margin"]), src, "{:+.3f}")
    add("LegDeltaSD", float(au[(ACCEPT, "Puiseux:r_dom")]["sd_delta_vs_1margin"]), src, "{:.3f}")
    add("LegAPInvRdom", float(au[(ACCEPT, "Puiseux:inv_r_dom")]["mean_auprc"]), src, "{:.3f}")
    add("LegAPGrad", float(au[(ACCEPT, "Grad:||∇||")]["mean_auprc"]), src, "{:.3f}")
    add("LegAPRmse", float(au[(ACCEPT, "LocalFit:RMSE")]["mean_auprc"]), src, "{:.3f}")
    add("LegAPCfour", float(au[(ACCEPT, "Puiseux:|c4|")]["mean_auprc"]), src, "{:.3f}")
    add("LegUncAPGrad", float(au[("uncertain", "Grad:||∇||")]["mean_auprc"]), src, "{:.3f}")
    add("LegUncAPRmse", float(au[("uncertain", "LocalFit:RMSE")]["mean_auprc"]), src, "{:.3f}")
    add("LegPrevalence", sum(npos) / (1000.0 * n), "clusterboot_per_seed_auprc_and_delta.csv (mean n_pos / 1000)", "{:.3f}")
    add("LegHasGradRayScoreAccept", int((ACCEPT, "Grad:1/flip_r") in au),
        src + " (1 if the score 'Grad:1/flip_r' exists for the accept cohort)")

    # --- budgets computed but not reported ----------------------------------------------------------
    bi = {(r["cohort"], r["metric"], float(r["review_frac"])): r for r in rows("budget_improvements_puiseux_rdom_vs_bestconf.csv")}
    src = "budget_improvements_puiseux_rdom_vs_bestconf.csv"
    for frac, tag in ((0.005, "Half"), (0.01, "One"), (0.05, "Five")):
        add("LegCapture" + tag, 100 * float(bi[(ACCEPT, "capture_rate", frac)]["mean_improvement"]),
            src + f" (capture_rate, {frac}; percentage points)", "{:+.1f}")
        add("LegPrecision" + tag, 100 * float(bi[(ACCEPT, "precision_top", frac)]["mean_improvement"]),
            src + f" (precision_top, {frac}; percentage points)", "{:+.1f}")
    add("LegCaptureFiveMedian", 100 * float(bi[(ACCEPT, "capture_rate", 0.05)]["median_improvement"]),
        src + " (capture_rate, 0.05, median; percentage points)", "{:+.1f}")
    add("LegCaptureFiveSD", 100 * float(bi[(ACCEPT, "capture_rate", 0.05)]["sd_improvement"]),
        src + " (capture_rate, 0.05, sd; percentage points)", "{:.1f}")

    # --- surviving per-anchor rows (case study, seed 11111) ----------------------------------------
    cs = rows("case_study_seed11111.csv")
    target = 4.0 * math.sqrt(6.0)
    ratios = [float(r["r_dom"]) / float(r["puiseux_r_onset_min"]) for r in cs]
    ok = [abs(x / target - 1.0) < 0.002 for x in ratios]
    absz = sorted(float(r["r_dom"]) / math.sqrt(6.0) for r, o in zip(cs, ok) if o)
    src = "case_study_seed11111.csv"
    add("LegCaseRows", len(cs), src)
    add("LegCaseShiftRows", sum(ok), src + " (rows with |r_dom / puiseux_r_onset_min / (4 sqrt 6) - 1| < 0.002)")
    add("LegCaseShiftMaxDev", 100 * max(abs(x / target - 1.0) for x, o in zip(ratios, ok) if o),
        src + " (max relative deviation, percent)", "{:.2f}")
    add("LegCaseAbsZMin", absz[0], src + " (r_dom / sqrt 6, rows satisfying the identity)", "{:.1f}")
    add("LegCaseAbsZMax", absz[-1], src + " (r_dom / sqrt 6, rows satisfying the identity)", "{:.1f}")
    add("LegCaseLeadExpZero", sum(float(r["puiseux_lead_exp_min"]) == 0.0 for r in cs), src + " (rows with puiseux_lead_exp_min = 0)")
    add("LegCaseNoFlip", sum(int(float(r["flip_found"])) == 0 and int(float(r["flip_grad_found"])) == 0 for r in cs),
        src + " (rows without a class flip within the probed radius)")
    add("LegCaseProbeRadius", float(cs[0]["r_flip_cens"]), src + " (r_flip_cens)", "{:.2f}")

    # --- test records per seed --------------------------------------------------------------------
    with open(os.path.join(tables, "test_records_per_seed.tex"), encoding="utf-8") as f:
        tex = f.read()
    slots = []
    for line in tex.splitlines():
        m = re.match(r"\s*(\d{5})\s*&\s*([\d,\s]+)\\\\", line)
        if m:
            slots += [s.strip() for s in m.group(2).split(",") if s.strip()]
    count = {r: slots.count(r) for r in set(slots)}
    src = "test_records_per_seed.tex"
    add("LegSlots", len(slots), src)
    add("LegUniqueRecords", len(count), src)
    add("LegMaxReuse", max(count.values()), src)
    add("LegMaxReuseRecord", sorted(r for r, c in count.items() if c == max(count.values()))[0], src)
    add("LegRecordsReused", sum(c > 1 for c in count.values()), src + " (records in more than one seed)")
    add("LegPacedInTest", ", ".join(sorted(set(slots) & {"102", "104", "107", "217"})), src + " (paced records among test records)")

    # --- classifier of the original runs (cross-validation tables) ----------------------------------
    cv = rows("cv_perf_across_seeds.csv")

    def mean(k):
        return sum(float(r[k]) for r in cv) / len(cv)

    src = "cv_perf_across_seeds.csv (mean over seeds)"
    add("LegClfAcc", mean("Acc"), src, "{:.3f}")
    add("LegClfRecall", mean("Recall"), src, "{:.3f}")
    add("LegClfPrecision", mean("Precision"), src, "{:.3f}")
    add("LegClfBalAcc", mean("BalancedAcc"), src, "{:.3f}")
    add("LegClfSpec", mean("Specificity"), src, "{:.3f}")

    # --- surrogate fidelity of the original runs -----------------------------------------------------
    lf = {r["cohort"]: r for r in rows("localfit_pooled_summary.csv")}
    src = "localfit_pooled_summary.csv"
    add("LegCorrMedianAccept", float(lf[ACCEPT]["corr_median"]), src, "{:.3f}")
    add("LegCorrQLoAccept", float(lf[ACCEPT]["corr_q25"]), src, "{:.3f}")
    add("LegCorrQHiAccept", float(lf[ACCEPT]["corr_q75"]), src, "{:.3f}")
    add("LegCorrMedianUnc", float(lf["uncertain"]["corr_median"]), src, "{:.3f}")
    return facts, macros


def write(tables, out):
    facts, macros = compute(tables)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "legacy_macros.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by legacy_jan2026/legacy_facts.py from the aggregate tables of the ORIGINAL (January 2026) runs -- do not edit\n")
        f.write("% these numbers describe the withdrawn analysis; none is a result of the pre-registered re-analysis\n")
        for name, text, src in macros:
            f.write(f"\\newcommand{{\\{name}}}{{{text}}}% {src}\n")
    with open(os.path.join(out, "legacy_facts.json"), "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    return facts, macros


if __name__ == "__main__":
    tables_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tables")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else HERE
    _, mac = write(tables_dir, out_dir)
    print(f"wrote {len(mac)} macros to {os.path.join(out_dir, 'legacy_macros.tex')}")
