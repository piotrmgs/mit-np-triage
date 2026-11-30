# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Record-wise, label-free folds in which every record is a test record exactly once (PROTOCOL §3)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import config as C


def assign_folds(records=C.RECORDS, seed: int = C.FOLD_SEED, k: int = C.K_FOLDS) -> Dict[str, int]:
    """Fold index (0..k-1) per record.  Patient groups are permuted with ``seed`` and dealt
    round-robin; the assignment uses record identifiers only (no labels, no signals)."""
    groups = sorted({C.PATIENT_GROUP.get(r, r) for r in records})
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(groups))
    fold_of_group = {groups[g]: int(pos % k) for pos, g in enumerate(perm)}
    return {r: fold_of_group[C.PATIENT_GROUP.get(r, r)] for r in records}


def split_records(fold_of: Dict[str, int], split: int, k: int = C.K_FOLDS) -> Dict[str, List[str]]:
    """Split ``split`` (0-based): test = fold ``split``, validation = fold ``split+1 (mod k)``,
    training = the remaining k-2 folds."""
    test_f, val_f = split % k, (split + 1) % k
    out = {"train": [], "val": [], "test": []}
    for r, f in sorted(fold_of.items()):
        if f == test_f:
            out["test"].append(r)
        elif f == val_f:
            out["val"].append(r)
        else:
            out["train"].append(r)
    return out


def feasible(fold_of: Dict[str, int], record: np.ndarray, label: np.ndarray, k: int = C.K_FOLDS,
             min_class: int = C.FOLD_MIN_CLASS_BEATS) -> bool:
    """Feasibility rule (label COUNTS only): every training part and every validation part must
    contain at least ``min_class`` beats of each class."""
    record = np.asarray(record).astype(str)
    label = np.asarray(label).astype(int)
    for s in range(k):
        parts = split_records(fold_of, s, k)
        for role in ("train", "val"):
            m = np.isin(record, parts[role])
            if (label[m] == 0).sum() < min_class or (label[m] == 1).sum() < min_class:
                return False
    return True


def make_splits(record: np.ndarray, label: np.ndarray, records=C.RECORDS, seed: int = C.FOLD_SEED,
                k: int = C.K_FOLDS, max_tries: int = 1000) -> dict:
    """Pre-registered fold construction: start from ``seed``; if the feasibility rule fails,
    increase the seed by 1 until it holds.  Returns the manifest written to ``splits.json``."""
    for t in range(max_tries):
        fo = assign_folds(records, seed + t, k)
        if feasible(fo, record, label, k):
            return {
                "fold_seed_declared": int(seed),
                "fold_seed_used": int(seed + t),
                "n_seed_increments": int(t),
                "k": int(k),
                "fold_of_record": fo,
                "splits": {str(s): split_records(fo, s, k) for s in range(k)},
            }
    raise RuntimeError("no feasible fold assignment found")
