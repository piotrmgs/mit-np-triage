# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Checks the result files shipped in results/ without any data (also run by tests/test_results.py).

1. Every file listed in results/SHA256SUMS has that checksum.
2. results/report/ holds the outputs recorded in results/report/report_manifest.json, and the analysis files the
   manifest lists as sources are the ones in results/analysis/.
3. results_macros.tex and the nine tables are regenerated from results/analysis/ and results/data/ with the
   functions of accept_audit.report and compared byte for byte with results/report/.  (The figures need the
   per-anchor files of the run and are covered by check 2 only.)

    python3 scripts/check_results.py [results_dir]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import List

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = ("tab_primary.tex", "tab_scores_tau95.tex", "tab_budget_tau95.tex", "tab_tau_sweep.tex",
          "tab_cohorts.tex", "tab_classifier.tex", "tab_mechanism.tex", "tab_scores_cohorts.tex", "tab_census.tex")


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(res_dir: str) -> List[str]:
    problems: List[str] = []
    # 1. checksums
    with open(os.path.join(res_dir, "SHA256SUMS")) as f:
        sums = [line.rstrip("\n").split(None, 1) for line in f if line.strip()]
    for digest, name in sums:
        p = os.path.join(res_dir, name.lstrip("*"))
        if not os.path.isfile(p):
            problems.append(f"missing: {name}")
        elif _sha(p) != digest:
            problems.append(f"checksum differs: {name}")
    # 2. report manifest: outputs and sources
    with open(os.path.join(res_dir, "report", "report_manifest.json")) as f:
        man = json.load(f)
    if man.get("profile") != "protocol" or man.get("stamp"):
        problems.append("report_manifest.json is not that of the protocol profile")
    for name, digest in man["outputs"].items():
        p = os.path.join(res_dir, "report", name)
        if not os.path.isfile(p) or _sha(p) != digest:
            problems.append(f"report output differs from report_manifest.json: {name}")
    for rel, digest in man["sources"].items():
        p = os.path.join(res_dir, rel)
        if not os.path.isfile(p) or _sha(p) != digest:
            problems.append(f"analysis source differs from report_manifest.json: {rel}")
    # 3. regenerate macros and tables from the analysis outputs
    sys.path.insert(0, REPO)
    import pandas as pd

    from accept_audit import analysis as A
    from accept_audit import report as R
    from accept_audit.util import read_json

    A.init_groups(res_dir)
    res = {run: read_json(os.path.join(res_dir, "analysis", run, "results.json"))
           for run in ("R1", "R2", "R3", "R4") if os.path.isfile(os.path.join(res_dir, "analysis", run, "results.json"))}
    scores = pd.read_csv(os.path.join(res_dir, "analysis", "R1", "scores.csv"))
    cs = pd.read_csv(os.path.join(res_dir, "analysis", "R1", "cohort_summary.csv"))
    manifest = read_json(os.path.join(res_dir, "data", "data_manifest.json"))
    regenerated = {
        "tab_primary.tex": R.tab_primary(res_dir, res), "tab_scores_tau95.tex": R.tab_scores(scores),
        "tab_budget_tau95.tex": R.tab_budget(scores), "tab_tau_sweep.tex": R.tab_tau(scores),
        "tab_cohorts.tex": R.tab_cohorts(cs), "tab_classifier.tex": R.tab_classifier(res["R1"]["classifier"]),
        "tab_mechanism.tex": R.tab_mechanism(res["R1"]), "tab_scores_cohorts.tex": R.tab_scores_cohorts(scores),
        "tab_census.tex": R.tab_census(pd.read_csv(os.path.join(res_dir, "analysis", "R1", "census_scores.csv"))),
        "results_macros.tex": R.results_macros(res_dir, res, scores, cs, manifest),
    }
    for name, text in regenerated.items():
        with open(os.path.join(res_dir, "report", name), encoding="utf-8") as f:
            if f.read() != text:
                problems.append(f"regenerated {name} differs from results/report/{name}")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    res_dir = argv[0] if argv else os.path.join(REPO, "results")
    problems = check(res_dir)
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print(f"{res_dir}: checksums, report manifest and regenerated tables/macros agree")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
