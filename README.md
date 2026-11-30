# mit-np-triage

> **Erratum (November 2026).** The released pipeline of this repository does not compute the score that the
> manuscript submitted as *Post-hoc accept-set auditing with a Newton–Puiseux onset score* (P. Migus, under
> revision) describes. Before reading the branch coefficients, the post-processing re-expands every Newton–Puiseux
> branch around the anchor's first complex feature (`post_processing_real.py` L4337 → `src/local_analysis.py`
> L833–839 → `post_processing_real.py` L4923–4936). The released "NP-onset" score `r_dom` is therefore, to a very
> good approximation, `sqrt(6)·|z1*|`, the modulus of one standardized input feature, whatever the classifier.
> Further issues: the local surrogate fits holomorphic polynomials to a real function, so its higher coefficients
> reflect the sampling cube, the gradient and Monte-Carlo noise; the Newton–Puiseux step is applied to a curve
> through the anchor, not to the decision boundary; the input feature `Im z1` is a floating-point rounding residue
> (zero in exact arithmetic) rescaled to unit variance, whose magnitude is correlated with the signal amplitude; the
> calibrated probabilities are clipped to [1e-6, 1 − 1e-6], so that `1 − p_max` can tie, and the post-processing
> re-estimates the Platt parameters from these clipped probabilities; and the evaluation chose test folds with a
> label-prevalence rule, reused test records across seeds, formed the "uncertain" cohort with the labels, and fixed
> score directions and reported budgets after seeing test results.
> Details: [`PROTOCOL.md`](PROTOCOL.md) §1 and §14, and Table S1 of the revised article's Supplementary Material.
>
> The study was re-run from the raw data under a pre-registered protocol. At the accept threshold 0.95 the score as
> described does not improve on calibrated confidence and does not reproduce itself; the released score does
> improve on it, because it is the feature modulus `sqrt(6)·|z1*|` (pre-registered mechanism check); one data set,
> one weak classifier. Exploratory analyses requested in the internal review of the revised article (its
> Supplementary Material, Sections S5 and S7; `results/exploratory/`) show that most accepted errors are
> ventricular beats classified as normal, and that the distance scores mainly separate ventricular from normal
> beats. The Newton–Puiseux onset score is withdrawn as an audit method. Numbers:
> [`results/report/tab_primary.tex`](results/report/tab_primary.tex), [`results/analysis/R1/results.json`](results/analysis/R1/results.json).

## Contents

| Path | What it is |
|---|---|
| `up_real/`, `post_processing_real/`, `NP-analysis_real/`, `src/`, `mit_bih_pre/`, `up_synthetic/` | **Released pipeline (January 2026), kept unchanged** for transparency; it contains the errors listed above. Its usage instructions are in the previous version of this README (GitHub history, version of 12 May 2026). |
| [`accept_audit/`](accept_audit) | **Pre-registered re-evaluation.** Implements `PROTOCOL.md`; reuses the released preprocessing, classifier, surrogate fit and Newton–Puiseux routine unchanged (`tests/test_np_equivalence.py`) and evaluates the score as described (P1) and as released (P2) against `1 − p_max`, with 26 secondary scores, on label-free folds of patients. |
| [`PROTOCOL.md`](PROTOCOL.md) | Analysis plan v1.0, frozen before any model was trained on the real data (SHA-256 of v1.0 `4666c496…e345138`), and Amendments 1–3, all made before any outcome was computed. No external registry was used; the timing rests on the dated versions of the protocol and their SHA-256 checksums in `protocol_history/`. |
| [`protocol_history/`](protocol_history) | The four versions of `PROTOCOL.md` (v1.0 and Amendments 1–3), their checksums (`SHA256SUMS`) and an index with their dates and SHA-256 ([`INDEX.md`](protocol_history/INDEX.md)). |
| `SHA256SUMS` | SHA-256 of every other file of this repository as deposited (check: `sha256sum -c SHA256SUMS`). |
| [`legacy_jan2026/`](legacy_jan2026) | Surviving aggregate tables of the original January 2026 runs (their per-anchor files and models are lost) and `legacy_facts.py`, which derives every fact about those runs that the revised article and its Supplementary Material quote (`legacy_macros.tex`; re-derived independently by `tests/test_legacy_facts.py`). |
| [`results/`](results) | Final machine-readable results of the re-evaluation and the exploratory analyses requested in internal review (see below). |
| [`scripts/`](scripts) | The scripts that ran the pipeline, a one-command reproduction, the exploratory analyses, and export/check of `results/`. |
| [`tests/`](tests) | Data-free tests. |

## Reproduction

All commands are run from the repository root. Scripts are called with `bash`, because files uploaded through the
GitHub web interface lose their executable bit.

**Environment** (Python 3.13; the analysis ran on Linux x86_64, CPU only, 2 cores, 7 GB RAM):

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: conda env create -f environment.yml && conda activate mit-np-triage
python -B -m pytest -q                 # 35 data-free tests, about 1 min; -B and pytest.ini leave no cache folders
```

**Data.** MIT–BIH Arrhythmia Database v1.0.0 (PhysioNet, doi:[10.13026/C2F305](https://doi.org/10.13026/C2F305),
Open Data Commons Attribution License v1.0); not included in this repository. Download it with the command given on
<https://physionet.org/content/mitdb/1.0.0/>

```bash
wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/
DATA=physionet.org/files/mitdb/1.0.0
(cd "$DATA" && sha256sum -c --quiet SHA256SUMS.txt)     # optional integrity check
```

or download the ZIP file (73.5 MB) from that page and set `DATA` to the unpacked folder that contains `100.dat`,
`100.hea`, `100.atr`, … The SHA-256 of every record file used is also listed in `results/data/data_manifest.json`.

**Pre-registered pipeline** (PROTOCOL.md v1.0 + Amendments 1–3):

```bash
bash scripts/reproduce_protocol_v1.sh "$DATA"                  # resumable: after an interruption, run it again
python -m accept_audit.driver status --root runs/protocol_v1   # progress of the Newton–Puiseux stage
python scripts/exploratory_round1.py --root runs/protocol_v1 --out results/exploratory   # exploratory, not pre-registered
bash scripts/export_results.sh && git diff --stat results/     # replace results/ by the re-run; list differing files
```

It runs `python -m accept_audit.driver` with the stages `prepare` (label counts, features, folds), `train`,
`cohorts`, `cheap` (sampling-free scores), `extras`, `np` (Newton–Puiseux scores), `provenance`, `analyze` and
`report`, first for the confirmatory run R1, then for R2, R3 (other training seeds) and R4 (`Im z1` set to 0).
`analyze` is the only stage that reads labels together with scores; it refuses a run whose scoring is incomplete.
Outputs: `runs/protocol_v1/` (about 0.2 GB: features, models, predictions, per-anchor scores, `analysis/`) and
`runs/protocol_v1_report/` (tables, figures, `results_macros.tex`).

*Run time* on 2 cores of an Intel Xeon at 2.3 GHz: about 11–12 h. The `np` stage takes about 10 h: 23 405 evaluations
(R1 8 630, R2 4 944, R3 4 976, R4 4 855) at a median of 2.7–3.0 s each on one core, with two workers. All other stages
together took about 2 h while sharing the cores with `np`, mostly the sampling-free scores of R1 on all test beats
(about 1 h) and the analysis of R1 (about 15 min). The exploratory analyses take less than a minute.

*The reported run* (27 November 2026) executed the same stage commands, partly in parallel:
`prepare`; `bash scripts/protocol_v1_chain.sh` (train, cohorts, np of R1, then of R2–R4) in the background, together
with `python -m accept_audit.driver cheap --root runs/protocol_v1 --runs R1`; `bash scripts/protocol_v1_post.sh`
(extras R1, cheap R2–R4, provenance); `python -m accept_audit.driver analyze --root runs/protocol_v1 --runs R1` when R1
scoring was complete (the first look at outcomes); `bash scripts/protocol_v1_final.sh` (analysis of R2–R4 and seed
average, report).

*Bit-level reproducibility.* Feature configuration S contains the rounding-residue coordinate `Im z1`, so features
can differ in the last bits between platforms and library builds. `results/provenance.json` records the platform,
library versions and the SHA-256 of the raw feature matrix, of its `Im z1` column and, per run and split, of the
standardized feature matrices and the weights; compare them with those of a re-run (`runs/protocol_v1/provenance.json`).
Run R4 (`Im z1` set to 0) does not depend on that residue.

## `results/`

Copies of the outputs of the run, made with `bash scripts/export_results.sh <run root> <report folder>` (checksums of
all files in `results/SHA256SUMS`). They are byte-identical except for two fields that record folders, `root` in
`report_manifest.json` and `data_dir` in `data_manifest.json`, where the export replaces the absolute folder of the
analysis machine by its path relative to the repository; no code reads these fields.

- `analysis/R1/` … `analysis/R4/`: `results.json` (all pre-registered estimates, intervals, p-values and
  diagnostics), `scores.csv` (AUPRC, AUROC and budget metrics, and their differences to `1 − p_max`, for every score
  and cohort), `cohort_summary.csv`, `per_record_A95.csv`, `primary_bootstrap_reps.npz` (bootstrap replicates of the
  two co-primary differences); `analysis/R1/census_scores.csv` (sampling-free scores on the complete accept sets);
  `analysis/seed_average.json` (R1–R3).
- `report/`: the tables (`tab_*.tex`), figures (`fig_*.pdf`) and `results_macros.tex` from which the manuscript takes
  its numbers (every macro names its source file and key), and `report_manifest.json` (SHA-256 of sources and outputs).
  `tab_census.tex`, `tab_scores_cohorts.tex` and the macros after `\NSecondaryBelow` were added after the analysis;
  they print results of the pre-registered analysis (and data descriptions) that had been computed but not printed,
  read from the same files.
- `data/data_manifest.json` (records, beat and label counts, lead names, SHA-256 of every record file; no signal
  values), `data/splits.json` (the ten folds), `provenance.json`.
- `exploratory/`: **exploratory analyses requested in internal review, not pre-registered**, written by
  `scripts/exploratory_round1.py` from the per-anchor outputs of the run (no score re-computed, no model re-trained):
  error types, class-conditional, within-record/-patient/-split and per-split AUROCs, subgroups of patients, the
  rounding residue, the τ = 0.98 concentration, conformal miscoverage levels, and the output moduli at the anchors (a
  forward pass of the stored weights, checked against the stored outputs); `exploratory.json` (all numbers), CSV
  tables and `exploratory_macros.tex` (every macro names its key in `exploratory.json`).

**Checking `results/` without data:** `python -B scripts/check_results.py` verifies the checksums and the report
manifest and regenerates `results_macros.tex` and the nine tables from `results/analysis/` and `results/data/`,
comparing them byte for byte with `results/report/` (also run by `python -B -m pytest`).

## License and data

Code: MIT License ([LICENSE](LICENSE)). The MIT–BIH Arrhythmia Database is not redistributed here; it is available
from PhysioNet under the Open Data Commons Attribution License v1.0 and should be cited as indicated on its PhysioNet
page.

## Contact

For questions or contributions, please open an issue or contact Piotr Migus at migus.piotr@gmail.com.
