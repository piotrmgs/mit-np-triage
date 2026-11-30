"""Independent re-derivation of every fact that ``legacy_jan2026/legacy_facts.py`` extracts from the
aggregate tables of the original (January 2026) runs.  The code below shares nothing with that script
(positional CSV parsing, NumPy/SciPy arithmetic), so agreement is a genuine second computation."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import re

import numpy as np
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEG = os.path.join(ROOT, "legacy_jan2026")
TAB = os.path.join(LEG, "tables")
ACC = "highconf_accept_p95"


def _table(name):
    with open(os.path.join(TAB, name), newline="", encoding="utf-8") as f:
        rd = list(csv.reader(f))
    return rd[0], rd[1:]


def _col(head, body, name, cast=float, where=None):
    j = head.index(name)
    return [cast(r[j]) for r in body if where is None or where(r)]


def _facts():
    spec = importlib.util.spec_from_file_location("legacy_facts", os.path.join(LEG, "legacy_facts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute(TAB)


def test_tables_are_the_files_of_the_january_package():
    with open(os.path.join(LEG, "SHA256SUMS")) as f:
        sums = {path.split("/")[-1]: digest for digest, path in (line.split() for line in f if line.strip())}
    assert sorted(sums) == sorted(os.listdir(TAB)) and len(sums) == 9
    for name, digest in sums.items():
        with open(os.path.join(TAB, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest


def test_committed_outputs_are_current():
    facts, macros = _facts()
    with open(os.path.join(LEG, "legacy_facts.json"), encoding="utf-8") as f:
        assert json.load(f) == json.loads(json.dumps(facts))
    with open(os.path.join(LEG, "legacy_macros.tex"), encoding="utf-8") as f:
        lines = [l for l in f.read().splitlines() if l.startswith("\\newcommand")]
    assert len(lines) == len(macros) == len(facts)
    for (name, text, _), line in zip(macros, lines):
        assert line.startswith(f"\\newcommand{{\\{name}}}{{{text}}}%") and name.isalpha()


def test_every_legacy_fact_independently():
    facts, _ = _facts()
    exp = {}

    # per-seed record-cluster bootstrap
    h, b = _table("clusterboot_per_seed_auprc_and_delta.csv")
    c = h.index("cohort")
    acc = lambda r: r[c] == ACC  # noqa: E731
    d = np.array(_col(h, b, "delta", where=acc))
    lo, hi = np.array(_col(h, b, "delta_lo", where=acc)), np.array(_col(h, b, "delta_hi", where=acc))
    npos = np.array(_col(h, b, "n_pos", int, where=acc))
    exp.update(LegSeeds=len(d), LegCIContainZero=int(((lo <= 0) & (hi >= 0)).sum()), LegSeedsPositive=int((d > 0).sum()),
               LegSignTestP=binomtest(int((d > 0).sum()), len(d), 0.5).pvalue, LegDeltaMin=d.min(), LegDeltaMax=d.max(),
               LegErrMin=int(npos.min()), LegErrMax=int(npos.max()), LegErrTotal=int(npos.sum()),
               LegPrevalence=npos.sum() / (1000.0 * len(d)),
               LegUncErrList=", ".join(str(v) for v in _col(h, b, "n_pos", int, where=lambda r: r[c] == "uncertain")))
    assert sorted(set(_col(h, b, "seed", int))) == [11111, 22222, 33333, 44444, 55555]

    # across-seed AUPRC table
    h, b = _table("auprc_across_seeds_with_consistency.csv")
    ci, si = h.index("cohort"), h.index("score")

    def cell(cohort, score, column):
        hit = [r for r in b if r[ci] == cohort and r[si] == score]
        assert len(hit) == 1
        return float(hit[0][h.index(column)])

    exp.update(LegAPRdom=cell(ACC, "Puiseux:r_dom", "mean_auprc"), LegAPRdomSD=cell(ACC, "Puiseux:r_dom", "sd_auprc"),
               LegAPConf=cell(ACC, "1-pmax", "mean_auprc"), LegAPConfSD=cell(ACC, "1-pmax", "sd_auprc"),
               LegDeltaMean=cell(ACC, "Puiseux:r_dom", "mean_delta_vs_1margin"), LegDeltaSD=cell(ACC, "Puiseux:r_dom", "sd_delta_vs_1margin"),
               LegAPInvRdom=cell(ACC, "Puiseux:inv_r_dom", "mean_auprc"), LegAPGrad=cell(ACC, "Grad:||∇||", "mean_auprc"),
               LegAPRmse=cell(ACC, "LocalFit:RMSE", "mean_auprc"), LegAPCfour=cell(ACC, "Puiseux:|c4|", "mean_auprc"),
               LegUncAPGrad=cell("uncertain", "Grad:||∇||", "mean_auprc"), LegUncAPRmse=cell("uncertain", "LocalFit:RMSE", "mean_auprc"),
               LegHasGradRayScoreAccept=int(any(r[ci] == ACC and r[si] == "Grad:1/flip_r" for r in b)))
    # the two tables agree with each other: mean, sd and sign test of the five per-seed differences
    assert np.isclose(d.mean(), exp["LegDeltaMean"], atol=1e-12) and np.isclose(d.std(ddof=1), exp["LegDeltaSD"], atol=1e-12)
    assert np.isclose(cell(ACC, "Puiseux:r_dom", "p_sign_delta_vs_1margin"), exp["LegSignTestP"])
    assert cell(ACC, "Puiseux:r_dom", "mean_n_used") == 1000.0

    # budgets
    h, b = _table("budget_improvements_puiseux_rdom_vs_bestconf.csv")

    def imp(metric, frac, column="mean_improvement"):
        hit = [r for r in b if r[0] == ACC and r[1] == metric and abs(float(r[2]) - frac) < 1e-12]
        assert len(hit) == 1
        return 100.0 * float(hit[0][h.index(column)])

    exp.update(LegCaptureHalf=imp("capture_rate", 0.005), LegCaptureOne=imp("capture_rate", 0.01), LegCaptureFive=imp("capture_rate", 0.05),
               LegPrecisionHalf=imp("precision_top", 0.005), LegPrecisionOne=imp("precision_top", 0.01), LegPrecisionFive=imp("precision_top", 0.05),
               LegCaptureFiveMedian=imp("capture_rate", 0.05, "median_improvement"), LegCaptureFiveSD=imp("capture_rate", 0.05, "sd_improvement"))

    # case study: the rows carry two unnamed trailing fields, so columns are addressed by header position
    h, b = _table("case_study_seed11111.csv")
    r = np.array(_col(h, b, "r_dom"))
    onset = np.array(_col(h, b, "puiseux_r_onset_min"))
    dev = np.abs(r / onset / (4 * math.sqrt(6)) - 1)
    ok = dev < 0.002
    assert np.allclose(r, np.sqrt(np.array(_col(h, b, "c2_max_abs")) / np.array(_col(h, b, "c4_max_abs"))), rtol=1e-9)
    exp.update(LegCaseRows=len(b), LegCaseShiftRows=int(ok.sum()), LegCaseShiftMaxDev=100 * dev[ok].max(),
               LegCaseAbsZMin=(r[ok] / math.sqrt(6)).min(), LegCaseAbsZMax=(r[ok] / math.sqrt(6)).max(),
               LegCaseLeadExpZero=int((np.array(_col(h, b, "puiseux_lead_exp_min")) == 0).sum()),
               LegCaseNoFlip=int(((np.array(_col(h, b, "flip_found")) == 0) & (np.array(_col(h, b, "flip_grad_found")) == 0)).sum()),
               LegCaseProbeRadius=_col(h, b, "r_flip_cens")[0])
    assert dev[~ok].min() > 1.0                                    # the one other row is far from the identity

    # test records per seed
    with open(os.path.join(TAB, "test_records_per_seed.tex"), encoding="utf-8") as f:
        per_seed = {m.group(1): re.findall(r"\b\d{3}\b", m.group(2)) for m in re.finditer(r"^(\d{5})\s*&(.*)$", f.read(), flags=re.M)}
    assert len(per_seed) == 5 and all(len(v) == 5 for v in per_seed.values())
    slots = [x for v in per_seed.values() for x in v]
    uniq, cnt = np.unique(slots, return_counts=True)
    exp.update(LegSlots=len(slots), LegUniqueRecords=len(uniq), LegMaxReuse=int(cnt.max()), LegMaxReuseRecord=str(uniq[cnt.argmax()]),
               LegRecordsReused=int((cnt > 1).sum()), LegPacedInTest=", ".join(x for x in ("102", "104", "107", "217") if x in uniq))
    assert (cnt == cnt.max()).sum() == 1

    # classifier and surrogate fidelity
    h, b = _table("cv_perf_across_seeds.csv")
    for name, column in (("LegClfAcc", "Acc"), ("LegClfRecall", "Recall"), ("LegClfPrecision", "Precision"),
                         ("LegClfBalAcc", "BalancedAcc"), ("LegClfSpec", "Specificity")):
        exp[name] = float(np.mean(_col(h, b, column)))
    h, b = _table("localfit_pooled_summary.csv")
    by = {r[0]: r for r in b}
    exp.update(LegCorrMedianAccept=float(by[ACC][h.index("corr_median")]), LegCorrQLoAccept=float(by[ACC][h.index("corr_q25")]),
               LegCorrQHiAccept=float(by[ACC][h.index("corr_q75")]), LegCorrMedianUnc=float(by["uncertain"][h.index("corr_median")]))

    assert sorted(exp) == sorted(facts)
    for k, v in exp.items():
        if isinstance(v, str):
            assert facts[k] == v, k
        else:
            assert np.isclose(facts[k], v, rtol=1e-12, atol=1e-12), (k, facts[k], v)
