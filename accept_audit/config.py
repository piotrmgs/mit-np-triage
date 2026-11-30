# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Frozen constants of PROTOCOL.md v1.0.

Nothing in this module may be changed after the protocol is frozen, except through a numbered
amendment recorded in PROTOCOL.md.  The ``smoke`` profile only shrinks sample sizes so that the
pipeline can be exercised end-to-end on synthetic stand-in data; it is never used for results.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, Tuple

PROTOCOL_VERSION = "1.0"
PROTOCOL_AMENDMENTS = (1, 2, 3)   # PROTOCOL.md §16; all made before unblinding

# --------------------------------------------------------------------------------------
# Data (PROTOCOL §2)
# --------------------------------------------------------------------------------------
RECORDS_ALL: Tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)
# Records that contain paced beats (MIT-BIH Arrhythmia Database Directory); excluded.
RECORDS_PACED: Tuple[str, ...] = ("102", "104", "107", "217")
# Record without any beat annotated 'N' or 'V' (found by the label-count-only data stage that was
# run before the protocol was frozen; the released pipeline drops such records as well).
RECORDS_NO_NV: Tuple[str, ...] = ("232",)
RECORDS: Tuple[str, ...] = tuple(r for r in RECORDS_ALL if r not in RECORDS_PACED and r not in RECORDS_NO_NV)
# Records 201 and 202 come from the same subject: one patient group, never split.
PATIENT_GROUP: Dict[str, str] = {r: r for r in RECORDS}
PATIENT_GROUP["202"] = "201"

WINDOW_SIZE = 128
PRE_SAMPLES = 50
FS = 360

# --------------------------------------------------------------------------------------
# Splits (PROTOCOL §3)
# --------------------------------------------------------------------------------------
K_FOLDS = 10
FOLD_SEED = 20261127          # label-free permutation of patient groups
FOLD_MIN_CLASS_BEATS = 50     # feasibility rule on TRAIN and VAL parts (label counts only)

# --------------------------------------------------------------------------------------
# Classifier / calibration (PROTOCOL §4) — values of the released "paper setting"
# --------------------------------------------------------------------------------------
HIDDEN = 64
MODRELU_BIAS = 0.1
EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 128
PLATT_C = 1.0

# --------------------------------------------------------------------------------------
# Runs (PROTOCOL §4.4)
# --------------------------------------------------------------------------------------
#   name: (feature configuration, training seed, role)
RUNS: Dict[str, Tuple[str, int, str]] = {
    "R1": ("S", 11111, "confirmatory"),
    "R2": ("S", 22222, "seed-replication"),
    "R3": ("S", 33333, "seed-replication"),
    "R4": ("F", 11111, "feature-fix sensitivity"),
}

# --------------------------------------------------------------------------------------
# Cohorts (PROTOCOL §5)
# --------------------------------------------------------------------------------------
TAUS: Tuple[float, ...] = (0.90, 0.95, 0.98)
TAU_PRIMARY = 0.95
PERM_SEED = 20261127          # per-record audit order
NP_SEED = 20261127            # per-anchor perturbation seeds

# --------------------------------------------------------------------------------------
# NP-onset numerics (PROTOCOL §6) — defaults of the released post-processing CLI
# --------------------------------------------------------------------------------------
NP_DELTA = 0.05
NP_DELTA_SENS = 0.15
NP_DEGREE = 4
NP_SAMPLES = 600
NP_QUALITY_SAMPLES = 200
NP_KINK_SAMPLES = 1000
NP_EXCLUDE_KINK_EPS = 1e-6
NP_MIN_CORR = 0.50
NP_MIN_SIGN = 0.75
NP_MAX_REFIT = 2
NP_REFIT_SAMPLES_MULT = 2.0
NP_REFIT_KINK_MULT = 5.0
NP_PREC = 4
NP_RIDGE = 1e-8               # default of local_poly_approx_complex (not passed by the CLI)
NP_QUAD_NODES = 6             # Gauss–Legendre nodes per axis for the N→∞ variant

# --------------------------------------------------------------------------------------
# Baselines (PROTOCOL §7)
# --------------------------------------------------------------------------------------
KNN_K = 10
RAY_TMAX = 10.0
RAY_STEP = 0.01
RAY_BISECT = 40
LAPLACE_WEIGHT_DECAY = 1e-4   # weight decay of the released training loop

# --------------------------------------------------------------------------------------
# Evaluation (PROTOCOL §8–9)
# --------------------------------------------------------------------------------------
BUDGETS: Tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)
BOOT_SEED = 20261127
ALPHA = 0.05
ECE_BINS = 15
ORIENT_MIN_CLASS = 10         # min errors and min correct in the validation pool to orient a score
ORIGINAL_DELTA_AUPRC = 0.049  # effect reported in the submitted manuscript (Table 2)


@dataclass(frozen=True)
class Profile:
    """Sample-size profile.  ``protocol`` is the pre-registered one."""

    name: str = "protocol"
    cap_accept: int = 100       # anchors per record and threshold, accept cohorts
    cap_defer: int = 50         # anchors per record, deferred cohort (R1 only)
    cap_val: int = 30           # anchors per validation record (orientation sample)
    retest_per_record: int = 10 # anchors per record with a second draw and a Delta=0.15 fit (R1 only)
    boot_b: int = 10000
    epochs: int = EPOCHS
    chunk_size: int = 100
    runs: Tuple[str, ...] = ("R1", "R2", "R3", "R4")
    census: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: Dict[str, Profile] = {
    "protocol": Profile(),
    # Synthetic stand-in data only.  Small enough to finish in minutes on 2 CPUs.
    "smoke": Profile(name="smoke", cap_accept=2, cap_defer=1, cap_val=1, retest_per_record=1,
                     boot_b=300, epochs=6, chunk_size=25, runs=("R1", "R2", "R4"), census=True),
}


def run_spec(run: str) -> Tuple[str, int, str]:
    if run not in RUNS:
        raise KeyError(f"unknown run {run!r}; expected one of {sorted(RUNS)}")
    return RUNS[run]
