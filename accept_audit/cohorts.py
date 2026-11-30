# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Label-free cohort construction (PROTOCOL §5).

Every record has ONE audit order: a permutation of its beats that depends only on
(PERM_SEED, record id).  A cohort of a record is the first ``cap`` beats, in that order, among the
beats that satisfy the cohort's confidence condition.  This gives, for every record and threshold,
a uniform sample without replacement of that record's accept (or deferred) set, maximally
overlapping across thresholds and runs.  Labels are never read here.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as C
from .util import seed_from


def audit_rank(record: str, n_beats: int, perm_seed: int = C.PERM_SEED) -> np.ndarray:
    """rank[b] = position of beat ``b`` in the audit order of ``record`` (0 = first)."""
    rng = np.random.default_rng(seed_from("perm", perm_seed, record))
    order = rng.permutation(int(n_beats))
    rank = np.empty(int(n_beats), dtype=np.int64)
    rank[order] = np.arange(int(n_beats))
    return rank


def tau_tag(tau: float) -> str:
    return f"A{int(round(100 * tau)):02d}"


def _first_k(df: pd.DataFrame, cond: np.ndarray, cap: int) -> np.ndarray:
    """Boolean membership: per record, the ``cap`` lowest audit ranks among rows with ``cond``."""
    member = np.zeros(len(df), dtype=bool)
    sub = df.loc[cond, ["record", "audit_rank"]]
    if len(sub) == 0:
        return member
    r = sub.groupby("record")["audit_rank"].rank(method="first")
    member[sub.index[(r <= cap).values]] = True
    return member


def build_anchor_table(pred_test: pd.DataFrame, pred_val: pd.DataFrame, n_beats_of: Dict[str, int], *,
                       cap_accept: int, cap_defer: int, cap_val: int, retest_per_record: int,
                       taus=C.TAUS, tau_primary: float = C.TAU_PRIMARY, full: bool = True) -> pd.DataFrame:
    """Anchors of one run.

    ``pred_test``: all test-role beats (each record once); ``pred_val``: validation-role beats of
    all splits.  ``full=True`` (run R1): accept cohorts for all thresholds, deferred cohort,
    retest / Delta-sensitivity subset.  ``full=False``: accept cohort at the primary threshold only.
    Returns one row per anchor with membership flags and population sizes for weighting.
    """
    need = ["role", "split", "record", "beat_idx", "pmax"]
    t = pred_test[need].copy().reset_index(drop=True)
    v = pred_val[need].copy().reset_index(drop=True)
    for df in (t, v):
        df["record"] = df["record"].astype(str)
        df["audit_rank"] = -1
        for rec, idx in df.groupby("record").groups.items():
            rk = audit_rank(rec, n_beats_of[rec])
            df.loc[idx, "audit_rank"] = rk[df.loc[idx, "beat_idx"].values]

    use_taus: List[float] = list(taus) if full else [tau_primary]
    flags = {}
    for tau in use_taus:
        tag = tau_tag(tau)
        cond = (t["pmax"] >= tau).values
        flags[tag] = _first_k(t, cond, cap_accept)
        # population size of the record's accept set (for inverse-probability weights)
        t[f"N_{tag}"] = t.groupby("record")["pmax"].transform(lambda s, tau=tau: int((s >= tau).sum())).values
    ptag = tau_tag(tau_primary)
    if full:
        cond_d = (t["pmax"] < tau_primary).values
        flags["D95"] = _first_k(t, cond_d, cap_defer)
        t["N_D95"] = t.groupby("record")["pmax"].transform(lambda s: int((s < tau_primary).sum())).values
        rt = np.zeros(len(t), dtype=bool)
        sub = t.loc[flags[ptag], ["record", "audit_rank"]]
        if len(sub):
            r = sub.groupby("record")["audit_rank"].rank(method="first")
            rt[sub.index[(r <= retest_per_record).values]] = True
        flags["RT"] = rt
    for k, m in flags.items():
        t[k] = m.astype(int)
    keep = np.zeros(len(t), dtype=bool)
    for m in flags.values():
        keep |= m
    t = t.loc[keep].copy()

    v["V95"] = _first_k(v, (v["pmax"] >= tau_primary).values, cap_val).astype(int)
    v = v.loc[v["V95"] == 1].copy()

    out = pd.concat([t, v], ignore_index=True, sort=False)
    for col in [c for c in out.columns if c.startswith(("A9", "D95", "RT", "V95"))]:
        out[col] = out[col].fillna(0).astype(int)
    out["anchor_id"] = [f"{r}:{int(s)}:{rec}:{int(b)}" for r, s, rec, b in zip(out["role"], out["split"], out["record"], out["beat_idx"])]
    out = out.sort_values(["role", "split", "record", "audit_rank"]).reset_index(drop=True)
    return out


def np_jobs(anchors: pd.DataFrame, run: str, full: bool) -> pd.DataFrame:
    """List of NP-onset evaluations (one row per anchor and variant) with per-anchor seeds.

    Variants: ``main`` (Delta = 0.05, every anchor); for the retest subset of run R1 additionally
    ``retest`` (independent perturbation draw, Delta = 0.05) and ``delta15`` (Delta = 0.15).
    """
    rows = []
    for a in anchors.itertuples(index=False):
        rows.append((a.anchor_id, "main", C.NP_DELTA))
        if full and int(getattr(a, "RT", 0)) == 1:
            rows.append((a.anchor_id, "retest", C.NP_DELTA))
            rows.append((a.anchor_id, "delta15", C.NP_DELTA_SENS))
    jobs = pd.DataFrame(rows, columns=["anchor_id", "variant", "delta"])
    jobs["seed"] = [seed_from("np", C.NP_SEED, run, aid, var) for aid, var in zip(jobs["anchor_id"], jobs["variant"])]
    jobs["job_id"] = np.arange(len(jobs))
    return jobs
