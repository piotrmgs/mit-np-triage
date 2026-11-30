# PROTOCOL.md — pre-registered analysis plan, version 1.0

Study: re-evaluation of the "Newton–Puiseux onset score" for auditing accepted predictions
(manuscript "Post-hoc accept-set auditing with a Newton–Puiseux onset score", P. Migus, under revision).
Code: this repository; the plan is implemented by the package `accept_audit/` at the commit that contains this file.

**Status.** Frozen before any model was trained on real data and before any real-data prediction, score or
outcome existed. After the freeze this file changes only through numbered, dated and justified amendments appended
in §16; analyses that are not described here are labelled *exploratory* wherever they are reported.

**What was known when this plan was frozen.**
1. The aggregate tables of the original (January 2026) runs; their per-anchor files and models are lost.
2. Code audits and runs on *synthetic stand-in* records (never reported as results), which showed (§1).
3. On the real data only label counts, lead names, file hashes and raw feature values: the label-count-only data
   stage (`python -m accept_audit.driver prepare`) was run once before the freeze to fix the record list and the
   folds (§2, §3). No classifier output on real data existed.

---------------------------------------------------------------------------------------------------

## 1. Background: why the submitted analysis is replaced

The code audit of the released pipeline (repository history up to commit `b28ba26`) found:

- **Shift error.** The released score is computed from branch series that were re-expanded around `x + z1*`
  (`post_processing_real.py` L4337 → `src/local_analysis.py` L833–839 → `post_processing_real.py` L4923–4936).
  For a branch `y = a1 x + a2 x² + a3 x³ + a4 x⁴` the released coefficients are `c4 = a4`,
  `c2 = a2 + 3 a3 z1* + 6 a4 z1*²`, so `r_dom = sqrt(max|c2| / max|c4|) ≈ √6·|z1*|` whenever `a4` dominates;
  `z1*` is the anchor's first standardised complex feature. On synthetic stand-in data the ratio
  `r_dom / (√6|z1*|)` was within 1 % for 80 of 80 anchors.
- **Surrogate.** The local surrogate is a complex least-squares fit of holomorphic monomials to a real target; its
  nonlinear coefficients are dominated by sampling-domain artefacts (`∝ conj(gradient)/Δ²`, `∝ 1/Δ²`) and by
  Monte-Carlo noise at N = 600. Newton–Puiseux is applied to the zero set of the nonlinear part through the anchor,
  not to the decision boundary.
- **Design.** The test fold of each seed was selected with a rule that uses label prevalence; test records were
  reused across seeds; the "uncertain" cohort was selected using the labels; score directions and reported budgets
  were chosen after seeing test results; no interval excluded zero.
- **Features (inherited).** The third input coordinate, Im of the mean analytic signal, is numerically zero
  (|value| ≤ 1.3·10⁻¹⁶ on the real records, 958 distinct values, 14 % exact zeros) and is rescaled to unit
  variance by the standardiser, i.e. it is amplified floating-point residue.

Consequently the study is re-run from raw data with the design below. Two questions are confirmatory (§9.1):
does the score *as the manuscript describes it* (unshifted, "local") rank accepted errors better than calibrated
confidence (P1), and does the score *as released* do so (P2)? Everything else is secondary or descriptive.

---------------------------------------------------------------------------------------------------

## 2. Data

- MIT–BIH Arrhythmia Database v1.0.0 (PhysioNet, doi:10.13026/C2F305), files verified against the archive's
  `SHA256SUMS.txt`; per-file SHA-256 of every record file used is stored in `data/data_manifest.json`.
- **Records.** 43 of the 48 records. Excluded: the four records that contain paced beats (102, 104, 107, 217),
  following the practice of de Chazal et al. (2004), who used the 44 non-pacemaker recordings; and record 232, which
  has no beat annotated `N` or `V` (the released pipeline also drops records without beats).
- **Patient groups.** Records 201 and 202 come from the same subject (database directory) and form one group; all
  other records are their own group: 42 groups. Groups are the unit of splitting and of resampling.
- **Beats and labels (released preprocessing, unchanged).** Both channels in file order; zero-phase Butterworth
  band-pass 0.5–40 Hz (`butter(2, …, 'band')` + `filtfilt`); for every annotation with symbol `N` (label 0) or `V`
  (label 1) whose 128-sample window starting 50 samples before the annotated sample lies inside the record, the
  window of each channel is converted to its analytic signal. All other beat types are ignored.
  Result of the label-count-only stage: 81 436 beats (74 534 N, 6 902 V).
  Lead pairs in file order: (MLII, V1) for 37 records; (MLII, V5): 100, 123; (MLII, V2): 103, 117; (V5, MLII): 114;
  (MLII, V4): 124. The code does not use lead names.
- **Features (released, unchanged).** `compress_to_C2`: with `z` the 256 concatenated complex samples of the two
  channels, `z1 = mean(z)`, `z2 = mean(diff(z))` (which equals `(z[255] − z[0])/255`); the input vector is
  `(Re z1, Re z2, Im z1, Im z2)` in float32.
- **Feature configurations.** `S` (as submitted): the four coordinates as released, including the residue
  coordinate `Im z1`. `F` (fixed): `Im z1` set to exactly 0 before standardisation (the standardiser then leaves it
  at 0). Configuration S is confirmatory; configuration F is a sensitivity analysis (§10.7).

## 3. Splits

- 10 folds over patient groups. Rule (label-free): sort the 42 group identifiers, permute them with
  `numpy.random.default_rng(20261127).permutation`, assign position `p` to fold `p mod 10`.
- Feasibility rule (label counts only): the training part and the validation part of every split must each contain
  at least 50 beats of each class; otherwise the seed is increased by 1 until the rule holds. The declared seed
  satisfied the rule (0 increments). Final folds:

  | fold | records |
  |---|---|
  | 0 | 101, 106, 122, 209, 215 |
  | 1 | 100, 119, 201, 202, 223, 233 |
  | 2 | 108, 111, 124, 222 |
  | 3 | 117, 118, 123, 221 |
  | 4 | 109, 203, 213, 234 |
  | 5 | 113, 114, 207, 212 |
  | 6 | 214, 220, 228, 231 |
  | 7 | 105, 115, 205, 210 |
  | 8 | 112, 116, 121, 200 |
  | 9 | 103, 208, 219, 230 |

- Split `k` (k = 0..9): **test** = fold k, **validation** = fold (k+1) mod 10, **training** = the other eight folds.
  Every record is a test record in exactly one split. No fold, record or seed is selected using model output.

## 4. Classifier, calibration, runs

4.1 **Classifier (released, unchanged).** `SimpleComplexNet`: complex linear layer C² → C⁶⁴, modReLU with fixed
bias +0.1, complex linear layer C⁶⁴ → C², logits = moduli of the two complex outputs.
Standardisation: `StandardScaler` fitted on the training records of the split.
Training: released `train_model` — Adam (lr 10⁻³, weight decay 10⁻⁴), batch 128, at most 20 epochs,
`ReduceLROnPlateau` (factor 0.5, patience 2) and early stopping (patience 5) on validation accuracy, checkpoint
with the best validation accuracy, class-balanced `WeightedRandomSampler`; one CPU thread.
Seed of split k of a run with training seed s: `s + 97·(k+1)`; it seeds Python, NumPy, Torch, the sampler and the
weight initialisation.

4.2 **Calibration (released estimator).** Platt scaling: L2-regularised logistic regression (scikit-learn, C = 1,
lbfgs) of the label on the raw logit difference `d(x) = ℓ1(x) − ℓ0(x)` over the validation records of the split,
giving `(A, B)`. The parameters are stored; they are not re-estimated downstream.

4.3 **Decision function.** `g(x) = A·d(x) + B`, evaluated in float64 from the stored float32 weights
(`accept_audit/model_fn.py`); `p̂(y=1|x) = σ(g)`, `p_max = σ(|g|)`, prediction `ŷ = 1[g > 0]`, error indicator
`e = 1[ŷ ≠ y]`. Probabilities are not clipped and not rounded to float32 (the released clipping only creates ties).

4.4 **Runs.**

| run | features | training seed | role | content |
|---|---|---|---|---|
| R1 | S | 11111 | **confirmatory** | all cohorts of §5, all scores, all analyses |
| R2 | S | 22222 | seed replication | accept cohort τ = 0.95 and validation sample |
| R3 | S | 33333 | seed replication | accept cohort τ = 0.95 and validation sample |
| R4 | F | 11111 | feature-fix sensitivity | accept cohort τ = 0.95 and validation sample |

R2–R4 are executed in full whatever R1 shows.

## 5. Cohorts (label-free)

For a run, pool the test predictions of the ten splits (each record once, scored by the model that never saw it).

- **Audit order.** Each record r has one permutation of its beats,
  `numpy.random.default_rng(seed).permutation(n_r)` with `seed` = first 32 bits of
  SHA-256("perm|20261127|r"). It depends on nothing else.
- **Accept cohorts** `A(τ)`, τ ∈ {0.90, 0.95, 0.98} (τ = 0.95 is primary; 0.90 and 0.98 answer Reviewer #3,
  point 4): per record, the first 100 beats in audit order among the test beats with `p_max ≥ τ`. This is a uniform
  sample without replacement of the record's accept set (the whole set if it has ≤ 100 beats).
- **Deferred cohort** `D95` (replaces the label-dependent "uncertain" cohort of the submission): per record, the
  first 50 beats in audit order among the test beats with `p_max < 0.95`.
- **Validation audit sample** `V95` (used only to orient scores, §7): for every split, per validation record, the
  first 30 beats in audit order among validation beats with `p_max ≥ 0.95`, scored with that split's model.
- **Retest subset** `RT` (run R1): per record, the first 10 anchors of `A(0.95)`.
- The cohort samples are record-balanced audit samples. Population quantities (size and error rate of the
  complete accept sets, coverage) are reported separately from all test beats, and a weighted analysis with
  inverse sampling fractions is a sensitivity analysis (§10.4).

## 6. Newton–Puiseux onset scores

6.1 **Released numerics (unchanged).** For an anchor `x*` (standardised features, float32) of a split with model
and Platt map, the body of the released anchor loop is executed with the released functions and the "paper
setting" of the released README: `local_poly_approx_complex` (Δ = 0.05, degree 4, N = 600 uniform perturbations in
the cube, weights and kink guard as released, ridge 10⁻⁸, target = calibrated logit minus its value at the anchor),
`enforce_puiseux_ready_poly`, `evaluate_poly_approx_quality` (200 samples), the released refit loop (accept if
Pearson ≥ 0.5 and sign agreement ≥ 0.75, otherwise up to two refits, each doubling the number of samples), then
`puiseux_expansions(·, prec = 4)` if the fit was accepted. The ray-probe, LIME, SHAP, contour and benchmark steps
of the released script are not executed; they do not enter any score.

6.2 **Scores.** Let `e_b(x)` be the branch series returned by `puiseux_expansions`.
- `rdom_legacy` (**P2**, exactly as released): coefficients of `x²` and `x⁴` of `e_b(x + z1*)`,
  `z1* = x*[0] + i·x*[2]`; `c2 = max_b|·|`, `c4 = max_b|·|`; `r = sqrt(c2 / max(c4, 10⁻¹²))`.
- `rdom_local` (**P1**, the score the manuscript describes): the same with the coefficients of `e_b(x)` itself.
- A score is **missing** if the fit was not accepted, if an exception occurred, or if `c2` or `c4` is 0 (released
  rule). Missing scores are handled as in §8.3.
- Direction of both: larger `r` is reviewed first ("We rank accepted predictions by decreasing r_dom", submitted
  manuscript).

6.3 **Determinism (amendment to the released code).** The released script draws all perturbations from one global
stream. Here Python, NumPy and Torch generators are re-seeded before every anchor evaluation with the first 32
bits of SHA-256("np|20261127|run|anchor_id|variant"), `anchor_id = role:split:record:beat`. Results therefore do
not depend on ordering, chunking or the number of worker processes (`tests/test_np_equivalence.py`).

6.4 **Evaluations.** `main`: every anchor of §5. For the RT anchors of R1 additionally `retest` (independent seed,
same settings) and `delta15` (Δ = 0.15, the radius stated in the submitted text for the accept cohort).

6.5 **Noise-free variants (secondary).** Same score definition as `rdom_local`, with the holomorphic polynomial
obtained without Monte-Carlo sampling (`accept_audit/np_fast.py`; branch coefficients in closed form, verified
against the released symbolic routine):
- `rdom_quad`: the N → ∞ limit of the released weighted ridge fit (same basis, weights and ridge-to-sample ratio
  10⁻⁸/600), computed with a 6-node Gauss–Legendre rule per axis on the cube of half-width 0.05;
- `rdom_taylor`: the holomorphic part of the fourth-order Taylor polynomial of `g` at the anchor,
  `c_ij = (1/i!j!) ∂^{i+j} g / ∂z1^i ∂z2^j` (Wirtinger derivatives by automatic differentiation).

## 7. Scores, directions and sources (answers Reviewer #3, point 2)

All scores are evaluated at the anchor in the standardised feature space with the Euclidean metric; `H` is the
Hessian of `g` with respect to the four real inputs; training-set quantities use the training records of the
anchor's split only. A score ranks anchors for review: **larger = earlier**.

*Fixed* directions are declared here and never changed. *Oriented* scores have no a-priori sign: for the test
records of split k the sign is +1 unless the score, with its default sign, has AUROC < 0.5 for the error indicator
on the pooled validation audit samples `V95` of all splits whose validation fold is not fold k (at least 10 errors
and 10 correct predictions required, otherwise +1). Orientation uses validation-role records and models only;
labels of test records are never used.

| key | audit score (larger = earlier) | rule | source of the direction |
|---|---|---|---|
| `conf` | `1 − p_max = σ(−|g|)` (reference) | fixed | definition; Hendrycks & Gimpel (2017) |
| `rdom_local` (P1) | `r_dom`, unshifted | fixed | submitted manuscript |
| `rdom_legacy` (P2) | `r_dom`, as released | fixed | submitted manuscript |
| `rdom_local_rev` | `−r_dom` unshifted | fixed | base paper: small onset radius = fragile |
| `rdom_quad`, `rdom_taylor` | §6.5 | fixed | as P1 |
| `rdom_local_or`, `rdom_legacy_or`, `rdom_quad_or`, `rdom_taylor_or` | same quantities | oriented | validation |
| `sqrt6_absz1` | `√6·|z1*|` | fixed | large distance from the training mean = risky |
| `xnorm` | `‖x*‖₂` | fixed | same |
| `maha` | min over classes of the Mahalanobis distance to the class mean, tied covariance (Moore–Penrose inverse) | fixed | Lee et al. (2018) |
| `knn` | Euclidean distance to the 10th nearest training beat | fixed | Sun et al. (2022) |
| `distrust` | `d_pred / d_other`: distance to the nearest training beat of the predicted class over that of the other class (trust score without density filtering) | fixed | Jiang et al. (2018) |
| `d1` | `−|g| / ‖∇g‖` (first-order distance to the boundary) | fixed | Moosavi-Dezfooli et al. (2016) |
| `d2_lb` | `−t`, `t` = smallest positive root of `(ν/2)t² + ‖∇g‖t − |g| = 0`, `ν = λ_max(−sign(g)·H)`; `t = +∞` if no real root | fixed | Moosavi-Dezfooli et al. (2019), Thm 1 |
| `d2_grad` | same with `ν` replaced by the curvature of `−sign(g)·g` along its gradient | fixed | same |
| `d_ray` | `−t`, `t` = first sign change of `g` along the steepest-descent ray of `|g|` (scan step 0.01 up to 10, then 40 bisections; `+∞` if none) | fixed | margin |
| `grad_norm` | `‖∇g‖` | oriented | — |
| `hess_fro`, `hess_spec`, `hess_trace_abs` | `‖H‖_F`, `‖H‖₂`, `|tr H|` | oriented | — |
| `curv_grad` | `|∇gᵀH∇g| / ‖∇g‖²` | oriented | — |
| `lap_var` | linearised-Laplace (GGN) variance of `g`: `J(x) Λ⁻¹ J(x)ᵀ`, `Λ = Σ_train p(1−p) J Jᵀ + n_train·10⁻⁴·I`, `J = ∂g/∂θ` (644 weights; A, B fixed) | fixed | MacKay (1992a); Immer et al. (2021) |
| `lap_conf` | `σ(−|g| / sqrt(1 + π·lap_var/8))` | fixed | MacKay (1992b) |
| `c4_abs` | `max_b|a4|` (ablation of the submission) | oriented | — |
| `fit_rmse` | surrogate RMSE (ablation of the submission) | oriented | — |

`sqrt6_absz1`, `xnorm`, `maha`, `knn`, `distrust` are model-free "atypicality" scores; `d1`–`d_ray` are
decision-boundary distances; `grad_norm`–`curv_grad` are input-space derivative magnitudes; `lap_*` are
parameter-space Hessian (Laplace) uncertainty scores.

## 8. Endpoints and metrics (answers Reviewer #3, point 6)

8.1 **Target.** Error indicator `e` among the anchors of a cohort.

8.2 **Metrics.**
- **AUPRC** = average precision `Σ_j (R_j − R_{j−1}) P_j` over the distinct score values in decreasing order
  (scikit-learn's definition). Chance level = error prevalence of the cohort; AUPRC values are not comparable
  across cohorts with different prevalence, differences within a cohort are.
- **AUROC** (prevalence-free companion).
- **Budget metrics** at α ∈ {0.5, 1, 2, 5, 10} %, `k = ⌈αn⌉` reviewed anchors, `TP_k` errors among them, `m`
  errors in the cohort: precision `TP_k/k`, capture `TP_k/m`, residual risk `(m − TP_k)/(n − k)`. If position `k`
  falls inside a group of tied scores, `TP_k` is its expectation under uniformly random tie-breaking. For a given
  cohort the three are functions of the single count `TP_k` (`Δresidual = −(m/(n−k))·Δcapture`); they are reported
  because they answer different operational questions, not as independent evidence. All five budgets are reported.
- With few errors every one of these metrics is volatile; this is quantified by the intervals of §9, not argued.

8.3 **Missing scores.** A missing score is ranked last (tied with all other missing scores of that score), for
every direction. The missing fraction is reported per score and cohort. Sensitivity: complete cases (§10.4).

## 9. Statistical inference

9.1 **Co-primary comparisons** (run R1, cohort `A(0.95)`, all anchors):
- **P1:** `ΔAUPRC = AUPRC(rdom_local) − AUPRC(conf)`;
- **P2:** `ΔAUPRC = AUPRC(rdom_legacy) − AUPRC(conf)`.

9.2 **Patient-cluster bootstrap.** B = 10 000 replicates. A replicate draws 42 patient groups with replacement
from the 42 groups of the design (multiplicities from `default_rng(20261127).multinomial(42, 1/42)`); every anchor
receives the multiplicity of its group as weight; all metrics are recomputed with these weights. The same
replicates are used for every score, cohort and run, so all differences are paired. Replicates in which a metric
is undefined (no error with positive weight) are dropped and counted.
Inference is conditional on the fitted models, calibration maps, cohort samples and orientation signs; it reflects
sampling of patients. Dependence on training randomness is addressed by R2–R3 (§10.6).

9.3 **Intervals and tests.** 95 % percentile intervals. Two-sided p-value for `Δ = 0`:
`p = min{1, 2·min[(#{Δ* ≤ 0}+1)/(B'+1), (#{Δ* ≥ 0}+1)/(B'+1)]}` (B' valid replicates).
The two co-primary p-values are adjusted by Holm's procedure (family-wise α = 0.05). A comparison is **confirmed**
if its Holm-adjusted p < 0.05 and `Δ̂ > 0`. Reported in addition for P1, P2: BCa intervals (jackknife over groups),
Bonferroni-adjusted (97.5 %) percentile intervals, and whether the originally reported mean improvement (+0.049)
lies inside the 95 % interval.

9.4 **Everything else** is reported with unadjusted 95 % intervals and is labelled secondary or descriptive; no
confirmatory claim is based on it.

## 10. Secondary and descriptive analyses (all reported, whatever they show)

10.1 **Mechanism check** (per cohort of R1; also R2–R4 at τ = 0.95): Spearman correlation between `rdom_legacy` and
`√6|z1*|`; median `|log10` ratio`|`; fraction of anchors with ratio within 1 % and 5 %; the identity
`c2 = max_b|a2 + 3a3z1* + 6a4z1*²|` recomputed from the stored branches; `AUPRC(rdom_legacy) − AUPRC(sqrt6_absz1)`
with interval; median share of `(Im z1*)²` in `|z1*|²`.
10.2 **Test–retest** (RT subset of R1): Spearman correlation between the `main` and `retest` values of `rdom_local`
(pairs with both finite), with patient-cluster bootstrap interval, and median `|log10` ratio`|`; the same for
`rdom_legacy`. **Δ-sensitivity:** Spearman between `main` (Δ = 0.05) and `delta15`.
10.3 **All scores of §7** on `A(0.95)`: AUPRC, AUROC, differences to `conf` with intervals, budget metrics; for
oriented scores the fraction of folds with flipped sign.
10.4 **Sensitivity of P1/P2:** complete cases (anchors with both NP scores finite); inverse-sampling-fraction
weights `N_r(τ)/n_r(τ)`; leave-one-group-out estimates (minimum, maximum, the groups responsible).
10.5 **Thresholds and deferred cohort:** the analyses of 10.3 on `A(0.90)`, `A(0.98)` and `D95`.
10.6 **Seed replication:** P1/P2 estimates and intervals in R2 and R3; seed-averaged `Δ` over R1–R3 with the joint
bootstrap (same group multiplicities applied to the three runs).
10.7 **Feature-fix sensitivity:** P1/P2 and 10.1 in R4.
10.8 **Census:** all sampling-free scores on the complete accept sets of R1 (τ ∈ {0.90, 0.95, 0.98}), AUPRC/AUROC
and differences to `conf` (2 000 bootstrap replicates).
10.9 **Descriptions:** classifier performance pooled over test folds and per split (accuracy, balanced accuracy,
sensitivity, specificity, AUROC, AUPRC, ECE with 15 equal-width bins, Brier, NLL, raw and Platt); cohort sizes,
coverage, error rates, number of records contributing errors, largest record share of errors; label-free
diagnostics of the released fit (acceptance and refit rates, branch counts and exponents, coefficient magnitudes,
kink fraction, condition numbers, Pearson and RMSE of the fidelity check and their relation to `‖∇g‖`).

## 11. Decision rule on the manuscript (DEC-009, fixed here)

Recorded by the moderator in `forum/DECISIONS.md` on 2026-11-27 and reproduced verbatim:

> DEC-009 (moderator + SPEC-A + SPEC-B, delegated by the user): NP-onset method paper abandoned as such. Protocol
> frozen and run; all results + erratum released regardless. GO (submit re-titled corrective revision) iff in R1,
> tau=0.95, Holm over {P1,P2}: P2 confirmed (adj. p<0.05, dAUPRC>0) OR (P1 confirmed AND test-retest Spearman >=
> 0.70). Else NO-GO: withdraw, publish the write-up as a public report. Secondary scores cannot trigger GO.

"Test–retest Spearman" is the point estimate of §10.2 for `rdom_local`. No analysis choice depends on this rule.

## 12. Order of work and blinding

1. Freeze and commit this file together with the scoring and analysis code.
2. R1: train → cohorts → sampling-free scores → NP scores. No stage before `analyze` computes an outcome metric;
   `analyze` refuses to run on a run whose NP scoring is incomplete.
3. R1 analysis (first look at outcomes) → decision of §11.
4. R2, R3, R4 scoring and analysis; seed-average; report.
Any change of analysis code after step 3 that alters a reported number is an amendment.

## 13. Compute budget (this machine: 2 CPU cores, 7 GB)

Measured on synthetic stand-in data: 3.4–3.8 s per NP evaluation per core (two workers in parallel), ≈ 8 ms per
anchor for all sampling-free scores, ≈ 1 s per training epoch per 65 000 beats.
Upper bounds for the number of NP evaluations: R1 ≤ 43·(300 + 50 + 20) + 43·30 ≈ 17 200 (expected ≈ 10 000 because
the three accept cohorts overlap); R2–R4 ≤ 43·130 = 5 590 each. Expected wall time with two workers:
R1 ≈ 5–8 h, R2–R4 ≈ 3 h each; training and sampling-free scores < 30 min per run. Everything runs on this machine in
resumable chunks of 100 evaluations; no other hardware is used.

## 14. Changes with respect to the released pipeline (all intentional, none tuned on data)

| # | change | reason |
|---|---|---|
| C1 | every record is a test record once; label-free folds; 201/202 grouped; paced records and record 232 excluded | no selection of test data; no record reuse |
| C2 | per-split seeds; one thread | reproducibility |
| C3 | Platt parameters stored; float64 probabilities without clipping | no re-estimation, no artificial ties |
| C4 | accept rule is `p_max ≥ τ` only; cohorts are label-free uniform per-record samples | the released "uncertain" cohort used labels |
| C5 | per-anchor seeding of the perturbations | independence of ordering and chunking |
| C6 | unshifted score added next to the released one | shift error (§1) |
| C7 | ray probes, LIME, SHAP, contours not executed | not part of any score |
| C8 | new baselines, directions fixed or oriented on validation records | Reviewer #3; no direction chosen on test data |
| C9 | patient-cluster bootstrap over all records, Holm over two co-primary comparisons | valid uncertainty statements |

The released scripts (`up_real`, `post_processing_real`, `NP-analysis_real`) remain in the repository unchanged.

## 15. Outputs

`<root>/data/` (features, manifest, splits); `<root>/<run>/split_k/` (weights, standardiser, Platt parameters,
predictions for validation and test beats); `<root>/<run>/anchors.csv`, `jobs.csv`, `cheap.csv`, `census.csv`,
`np/chunk_*.csv` (per-anchor fit diagnostics, surrogate coefficients, branch coefficients, both scores);
`<root>/analysis/<run>/results.json`, `scores.csv`, `cohort_summary.csv`, `census_scores.csv`,
`per_record_A95.csv`, `primary_bootstrap_reps.npz`; `<root>/analysis/seed_average.json`. Tables and figures of the
manuscript are generated from these files only (`python -m accept_audit.driver report`).

## 16. Amendments

Version 1.0 of this file is the one in commit `1aa5d47a5e4da5a420549c8b9ac2afc87f0d5f73`
(SHA-256 `4666c496d03cdda5ad6ae68826a9608d2814bd058c8b2dfc309aa5802e345138`). Sections 1–15 are unchanged since
then; amendments are appended below and never rewritten.

### Amendment 1 — 2026-11-27 12:50 UTC — dissemination clause of the decision rule (§11)

**Made before unblinding.** When this amendment was written, R1 was trained and its cohorts were built, NP scoring
of R1 was in progress (2 of 87 chunks finished), `analyze` had never been executed on the real data and the
folder `<root>/analysis/` did not exist: no outcome metric had been computed for any run.

**What changes.** Only the two dissemination clauses of DEC-009 as reproduced in §11, "all results + erratum
released regardless" and "publish the write-up as a public report". They are replaced by DEC-010, recorded by the
moderator in `forum/DECISIONS.md` and reproduced verbatim:

> DEC-010 (user, 2026-11-27 12:42 UTC, before unblinding): on NO-GO the author makes the GitHub repository private
> (full results, code and write-up are delivered to him; public release is his decision); on GO he updates the
> repository himself. Replaces the dissemination clause of DEC-009 only; protocol Amendment 1.

**What does not change.** The GO criterion (R1, τ = 0.95, Holm over {P1, P2}: P2 confirmed, or P1 confirmed and
test–retest Spearman ≥ 0.70; otherwise NO-GO; secondary scores cannot trigger GO), every analysis choice of
§2–§10, the order of work and blinding of §12, and all code. Whatever the outcome, the complete results, the code
and the write-up, including the description of the shift error (§1), are produced and delivered to the author.

**Justification** (as recorded by the moderator in the forum, 2026-11-27 12:47 UTC). The author owns the
repository; the claim of the submitted manuscript was never published; on NO-GO the full results, code and
write-up are delivered to the author, and public release is his decision.

### Amendment 2 — 2026-11-27 13:07 UTC — additions made before unblinding (no pre-registered analysis changed)

**Made before unblinding.** When this amendment was written, NP scoring of R1 was in progress (4 of 87
chunks finished), the sampling-free stage of R1 was still running, `analyze` had never been executed on the real
data and the folder `<root>/analysis/` did not exist: no outcome metric had been computed for any run. Of the real
data only quantities that involve no audit outcome had been looked at: label counts, lead names, feature values,
the validation accuracies printed by the training log, cohort sizes, timings and log lines.

**Why.** A forum post of 12:08 UTC, i.e. before the freeze of 12:35 UTC, asked for three things that the freeze
missed: fixing in advance which scores the budget table and figure display, a curvature-to-gradient score, and
platform and hash logging for feature configuration S. A second post (12:46 UTC) asked for label-free
descriptives. They are added here, while no outcome exists, instead of being reported later as exploratory.

**What does not change.** §2–§6; the 28 scores of §7 and their directions; the metrics of §8; the inference of §9
(co-primary comparisons P1 and P2, bootstrap, Holm); every analysis of §10; the decision rule of §11 as amended by
Amendment 1; the scoring that is already running (seeds, jobs, chunks). Every item below is secondary, descriptive
or presentational; none can trigger GO.

A2.1 **Display subsets (presentation only).** The analysis computes all metrics of §8 for every score
(`scores.csv`). The manuscript prints:
- budget table (`tab_budget_tau95`): `conf`, `rdom_local`, `rdom_legacy`, `sqrt6_absz1`, `maha`, `d1`, `d2_lb`,
  `lap_var`, at all five budgets (`scores.BUDGET_TABLE_SCORES`);
- budget figure and precision–recall curves: `conf`, `rdom_local`, `rdom_legacy` (`scores.CURVE_SCORES`);
- all-score table and forest figure: every score of §7 and `kappa` (A2.2), with AUPRC, AUROC, ΔAUPRC and its
  interval, capture at α = 5 %, and the missing fraction;
- threshold table and figure: P1 and P2 on `A(0.90)`, `A(0.95)`, `A(0.98)` and `D95`.

A2.2 **One additional secondary score.** `kappa` = `‖H‖₂ / ‖∇g‖` (`hess_spec / grad_norm`, both already produced by
the sampling-free stage; missing if 0/0). Fixed direction: larger first. A small second-order onset radius
`2‖∇g‖/‖H‖₂`, the distance at which the quadratic Taylor term can equal the linear one, is treated as risky; this
is the base paper's reading of an onset radius. Unlike the unnormalised Hessian norms of §7, `kappa` does not
depend on the per-fold Platt slope `A` (`tests/test_amendment2.py`). It is evaluated wherever the sampling-free
scores are (§10.3, §10.5, §10.8).

A2.3 **Label-free descriptives** (run R1). New stage `python -m accept_audit.driver extras`, which reads weights
and anchor coordinates only and writes `<root>/R1/extras.csv`; `analyze` refuses to analyse R1 without it.
- (a) *Δ² law.* In the N → ∞, ridge-free, small-Δ limit the unshifted score of a smooth target equals `Δ²·Φ`,
  where `Φ` depends only on the gradient (degree −1) and on the holomorphic part of the Hessian (degree +1), not
  on third- or fourth-order terms (`tests/test_structural_constants.py`). Reported: median and quartiles of
  `rdom_quad(Δ = 0.15) / rdom_quad(Δ = 0.05)` over the `A(0.95)` anchors and over RT (the law predicts 9), and of
  the same ratio for the sampled scores (`delta15` / `main`, RT).
- (b) *Rank relations.* Spearman correlations over the `A(0.95)` anchors, with patient-cluster bootstrap
  intervals: `rdom_quad` with `kappa`; `rdom_local` with `rdom_quad`; `rdom_quad` with `rdom_taylor`; `rdom_local`
  with `kappa`; `rdom_taylor` with `kappa`.
- (c) *Non-smooth points.* `g` is smooth except on the 64 sets `{a_h(x) = 0}` of vanishing first-layer
  pre-activations (the released activation is `a·(1 + 0.1 / max(|a|, 3.2·10⁻⁵))`). Per anchor: the Euclidean distance
  `min_h |a_h(x*)| / ‖w_h‖₂` and the exact sup-norm distance to the nearest such set. Reported per cohort: quantiles,
  and the share of anchors whose cube of half-width Δ ∈ {0.05, 0.15} contains a non-smooth point (sup-norm
  distance ≤ Δ).

A2.4 **Provenance.** `python -m accept_audit.driver provenance` writes `<root>/provenance.json`: platform, CPU
model and SIMD flags, library versions, BLAS build information, SHA-256 of the raw feature matrix and of its
`Im z1` column, and per run and split SHA-256 of the standardised float32 feature matrices, of the weights and the
Platt parameters. Reason: configuration S contains a rounding-residue coordinate (§1), so bit-level
reproducibility on another platform cannot be assumed and has to be checkable.

A2.5 **Cohort description (§10.9).** In addition to the record counts: the number of patient groups in each cohort
and the number of groups contributing at least one error.

A2.6 **Report module** (announced in §15). `python -m accept_audit.driver report` reads `<root>/analysis/` only
and writes `tab_primary.tex`, `tab_scores_tau95.tex`, `tab_budget_tau95.tex`, `tab_tau_sweep.tex`,
`tab_cohorts.tex`, `tab_classifier.tex`, `tab_mechanism.tex`, `fig_delta_forest.pdf`, `fig_budget_tau95.pdf`,
`fig_tau_sweep.pdf`, `fig_mechanism.pdf`, `fig_pr_tau95.pdf`, `results_macros.tex` (one macro per quoted number,
with its source file and key) and `report_manifest.json` (SHA-256 of sources and outputs).

A2.7 **Data-free tests** (`tests/test_structural_constants.py`, no effect on any result). For a locally linear
target the released fit followed by the released fidelity check returns Pearson = (26/45)·√(30/11) ≈ 0.9542 and
RMSE = √(19/270)·‖∇g‖·Δ, whatever the model; the Δ² law of A2.3(a) holds in the ridge-free limit and bends below
Δ = 0.05 under the released ridge.

### Amendment 3 — 2026-11-27 13:14 UTC — implementation correction before unblinding (the plan is unchanged)

**Made before unblinding** (6 of 87 R1 chunks finished; `analyze` never executed on the real data; no
`<root>/analysis/` folder).

A line-by-line comparison of §8–§10 with `accept_audit/analysis.py`, made while R1 was being scored, showed that
one pre-registered item was not implemented in the code frozen with version 1.0: the paired difference
`AUPRC(rdom_legacy) − AUPRC(sqrt6_absz1)` with its interval (§10.1). It is now computed for every cohort for which
the mechanism check is run (`analysis.paired_ap`; stored under `mechanism.<cohort>.auprc_legacy_minus_sqrt6_absz1`
in `results.json`), with the same bootstrap replicates as everything else. No other gap was found. Nothing in
§1–§15 changes; no analysis is added that the plan did not already contain.

## References (metadata verified on publisher or proceedings pages)

- de Chazal P., O'Dwyer M., Reilly R. B. Automatic classification of heartbeats using ECG morphology and heartbeat
  interval features. IEEE Trans. Biomed. Eng. 51(7):1196–1206, 2004.
- Hendrycks D., Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural
  networks. ICLR 2017.
- Holm S. A simple sequentially rejective multiple test procedure. Scand. J. Statist. 6(2):65–70, 1979.
- Immer A., Korzepa M., Bauer M. Improving predictions of Bayesian neural nets via local linearization. AISTATS
  2021, PMLR 130:703–711.
- Jiang H., Kim B., Guan M. Y., Gupta M. To trust or not to trust a classifier. NeurIPS 2018.
- Lee K., Lee K., Lee H., Shin J. A simple unified framework for detecting out-of-distribution samples and
  adversarial attacks. NeurIPS 2018.
- MacKay D. J. C. (1992a) A practical Bayesian framework for backpropagation networks. Neural Comput. 4(3):448–472.
- MacKay D. J. C. (1992b) The evidence framework applied to classification networks. Neural Comput. 4(5):720–736.
- Moody G. B., Mark R. G. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng. Med. Biol. Mag. 20(3):45–50, 2001;
  MIT-BIH Arrhythmia Database Directory (PhysioNet), Introduction.
- Moosavi-Dezfooli S.-M., Fawzi A., Frossard P. DeepFool: a simple and accurate method to fool deep neural
  networks. CVPR 2016, 2574–2582.
- Moosavi-Dezfooli S.-M., Fawzi A., Uesato J., Frossard P. Robustness via curvature regularization, and vice versa.
  CVPR 2019, 9078–9086.
- Sun Y., Ming Y., Zhu X., Li Y. Out-of-distribution detection with deep nearest neighbors. ICML 2022, PMLR
  162:20827–20840.
