# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Stages of the pre-registered pipeline: prepare -> train -> cohorts -> cheap -> np.

Every stage is idempotent and resumable: finished units (a split, a chunk of anchors) are
detected on disk and skipped, and every anchor carries its own seed, so results do not depend on
how the work is chunked or parallelised.  No stage in this module computes an outcome metric.
"""
from __future__ import annotations

import glob
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as C
from . import cohorts as CO
from . import data as D
from . import splits as S
from . import train as T
from .util import atomic_to_csv, get_logger, read_json, versions, write_json


# ------------------------------------------------------------------------------------------
# layout
# ------------------------------------------------------------------------------------------
def p_data(root): return os.path.join(root, "data")
def p_run(root, run): return os.path.join(root, run)
def p_split(root, run, k): return os.path.join(root, run, f"split_{k}")
def p_np(root, run): return os.path.join(root, run, "np")


def load_profile(root: str) -> C.Profile:
    d = read_json(os.path.join(root, "profile.json"))
    return C.Profile(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d["profile"].items()})


def is_full_run(run: str) -> bool:
    """R1 carries the threshold sweep, the deferred cohort, the retest subset and the census."""
    return run == "R1"


# ------------------------------------------------------------------------------------------
# stage: prepare
# ------------------------------------------------------------------------------------------
def stage_prepare(data_dir: str, root: str, profile: str) -> dict:
    os.makedirs(root, exist_ok=True)
    log = get_logger("prepare", os.path.join(root, "logs", "prepare.log"))
    prof = C.PROFILES[profile]
    man = D.prepare(data_dir, p_data(root), records=C.RECORDS, log=log)
    z = np.load(os.path.join(p_data(root), "features.npz"))
    sp = S.make_splits(z["record"].astype(str), z["label"])
    write_json(os.path.join(p_data(root), "splits.json"), sp)
    write_json(os.path.join(root, "profile.json"), {
        "protocol_version": C.PROTOCOL_VERSION, "profile": prof.to_dict(), "data_dir": os.path.abspath(data_dir),
        "versions": versions(), "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    })
    log.info("prepared %d records, %d beats (N=%d, V=%d); fold seed used %d (declared %d)",
             man["n_records"], man["n_beats"], man["n_N"], man["n_V"], sp["fold_seed_used"], sp["fold_seed_declared"])
    log.info("Im(mean) raw coordinate: abs max %.3e, std %.3e, distinct values %d", man["im_mu_raw"]["abs_max"],
             man["im_mu_raw"]["std"], man["im_mu_raw"]["n_distinct"])
    return man


# ------------------------------------------------------------------------------------------
# stage: train
# ------------------------------------------------------------------------------------------
def stage_train(root: str, runs=None) -> None:
    prof = load_profile(root)
    log = get_logger("train", os.path.join(root, "logs", "train.log"))
    sp = read_json(os.path.join(p_data(root), "splits.json"))
    for run in (runs or prof.runs):
        cfg, seed, role = C.run_spec(run)
        feats = D.load_features(p_data(root), cfg)
        os.makedirs(p_run(root, run), exist_ok=True)
        write_json(os.path.join(p_run(root, run), "run.json"), {"run": run, "feature_config": cfg, "train_seed": seed, "role": role})
        for k in range(C.K_FOLDS):
            info = T.train_split(feats, sp["splits"][str(k)], p_split(root, run, k), train_seed=seed, split=k,
                                 epochs=prof.epochs, log=log)
            if info.get("skipped"):
                log.info("%s split %d: already trained, skipped", run, k)


# ------------------------------------------------------------------------------------------
# stage: cohorts
# ------------------------------------------------------------------------------------------
def load_preds(root: str, run: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    te = pd.concat([pd.read_csv(os.path.join(p_split(root, run, k), "pred_test.csv"), dtype={"record": str}) for k in range(C.K_FOLDS)], ignore_index=True)
    va = pd.concat([pd.read_csv(os.path.join(p_split(root, run, k), "pred_val.csv"), dtype={"record": str}) for k in range(C.K_FOLDS)], ignore_index=True)
    return te, va


def stage_cohorts(root: str, runs=None) -> None:
    prof = load_profile(root)
    log = get_logger("cohorts", os.path.join(root, "logs", "cohorts.log"))
    z = np.load(os.path.join(p_data(root), "features.npz"))
    rec_all = z["record"].astype(str)
    n_beats_of = {r: int((rec_all == r).sum()) for r in np.unique(rec_all)}
    for run in (runs or prof.runs):
        out = os.path.join(p_run(root, run), "anchors.csv")
        if os.path.isfile(out):
            log.info("%s: anchors.csv exists, skipped", run)
            continue
        te, va = load_preds(root, run)
        if te.groupby(["record", "beat_idx"]).size().max() != 1 or len(te) != len(rec_all):
            raise RuntimeError(f"{run}: every beat must be a test beat exactly once")
        full = is_full_run(run)
        anchors = CO.build_anchor_table(te, va, n_beats_of, cap_accept=prof.cap_accept, cap_defer=prof.cap_defer,
                                        cap_val=prof.cap_val, retest_per_record=prof.retest_per_record, full=full)
        jobs = CO.np_jobs(anchors, run, full)
        atomic_to_csv(anchors, out)
        atomic_to_csv(jobs, os.path.join(p_run(root, run), "jobs.csv"))
        flags = [c for c in anchors.columns if c in ("A90", "A95", "A98", "D95", "RT", "V95")]
        log.info("%s: %d anchors (%s); %d NP jobs", run, len(anchors), ", ".join(f"{c}={int(anchors[c].sum())}" for c in flags), len(jobs))


# ------------------------------------------------------------------------------------------
# stage: cheap (sampling-free scores) and census
# ------------------------------------------------------------------------------------------
def _split_objects(root: str, run: str, k: int):
    from . import baselines as B
    from .model_fn import ScoreFn

    state, A, Bp, scaler = T.load_split(p_split(root, run, k))
    fn = ScoreFn(state, A, Bp)
    tr = np.load(os.path.join(p_split(root, run, k), "train_features.npz"))
    Xtr = tr["X"].astype(np.float64)
    lap = B.Laplace(fn, Xtr)
    aty = B.Atypicality(Xtr, tr["y"])
    return fn, lap, aty


def stage_cheap(root: str, runs=None) -> None:
    from . import baselines as B

    prof = load_profile(root)
    log = get_logger("cheap", os.path.join(root, "logs", "cheap.log"))
    for run in (runs or prof.runs):
        out = os.path.join(p_run(root, run), "cheap.csv")
        cen = os.path.join(p_run(root, run), "census.csv")
        do_census = prof.census and is_full_run(run)
        if os.path.isfile(out) and (os.path.isfile(cen) or not do_census):
            log.info("%s: cheap scores exist, skipped", run)
            continue
        anchors = pd.read_csv(os.path.join(p_run(root, run), "anchors.csv"), dtype={"record": str})
        te, va = load_preds(root, run)
        key = ["role", "split", "record", "beat_idx"]
        cols = key + ["x0", "x1", "x2", "x3", "pred"]
        a = anchors.merge(pd.concat([te[cols], va[cols]], ignore_index=True), on=key, how="left", validate="one_to_one")
        parts, cparts = [], []
        for k in range(C.K_FOLDS):
            t0 = time.time()
            fn, lap, aty = _split_objects(root, run, k)
            sub = a[a["split"] == k]
            if len(sub):
                df = B.cheap_scores(fn, sub[["x0", "x1", "x2", "x3"]].values, sub["pred"].values, lap, aty)
                df.insert(0, "anchor_id", sub["anchor_id"].values)
                parts.append(df)
            if do_census:
                tk = te[te["split"] == k]
                dfc = B.cheap_scores(fn, tk[["x0", "x1", "x2", "x3"]].values, tk["pred"].values, lap, aty)
                for c in ("record", "beat_idx", "split"):
                    dfc.insert(0, c, tk[c].values)
                cparts.append(dfc)
            log.info("%s split %d: cheap scores for %d anchors%s in %.1f s", run, k, len(sub),
                     f" and {int((te['split'] == k).sum())} test beats" if do_census else "", time.time() - t0)
        atomic_to_csv(pd.concat(parts, ignore_index=True), out, float_format="%.17g")
        if do_census:
            atomic_to_csv(pd.concat(cparts, ignore_index=True), cen, float_format="%.10g")


# ------------------------------------------------------------------------------------------
# stage: extras (label-free descriptives added by PROTOCOL Amendment 2, A2.3; full runs only)
# ------------------------------------------------------------------------------------------
def extras_path(root: str, run: str) -> str:
    return os.path.join(p_run(root, run), "extras.csv")


def stage_extras(root: str, runs=None) -> None:
    """Per anchor of a full run: distance to the nearest non-smooth set of g and the noise-free
    N -> infinity NP score at Delta = 0.15.  Uses weights and anchor coordinates only (no labels)."""
    from . import np_fast
    from .model_fn import ScoreFn

    prof = load_profile(root)
    log = get_logger("extras", os.path.join(root, "logs", "extras.log"))
    for run in (runs or prof.runs):
        if not is_full_run(run):
            continue
        out = extras_path(root, run)
        if os.path.isfile(out):
            log.info("%s: extras exist, skipped", run)
            continue
        anchors = pd.read_csv(os.path.join(p_run(root, run), "anchors.csv"), dtype={"record": str})
        te, va = load_preds(root, run)
        key = ["role", "split", "record", "beat_idx"]
        cols = key + ["x0", "x1", "x2", "x3"]
        a = anchors.merge(pd.concat([te[cols], va[cols]], ignore_index=True), on=key, how="left", validate="one_to_one")
        parts = []
        for k in range(C.K_FOLDS):
            t0 = time.time()
            sub = a[a["split"] == k]
            if len(sub) == 0:
                continue
            state, A, Bp, _ = T.load_split(p_split(root, run, k))
            fn = ScoreFn(state, A, Bp)
            X = sub[["x0", "x1", "x2", "x3"]].values
            d2, dinf = fn.kink_distances_np(X)
            q = np_fast.rdom_quad(fn, X, delta=C.NP_DELTA_SENS)
            parts.append(pd.DataFrame({"anchor_id": sub["anchor_id"].values, "kink_d2": d2, "kink_dinf": dinf,
                                       "c2_quad_d15": q["c2_quad"], "c4_quad_d15": q["c4_quad"], "rdom_quad_d15": q["rdom_quad"]}))
            log.info("%s split %d: extras for %d anchors in %.1f s", run, k, len(sub), time.time() - t0)
        atomic_to_csv(pd.concat(parts, ignore_index=True), out, float_format="%.17g")


# ------------------------------------------------------------------------------------------
# stage: np (released numerics, chunked)
# ------------------------------------------------------------------------------------------
_CACHE: Dict[Tuple[str, str, int], tuple] = {}


def _np_objects(root: str, run: str, k: int):
    from .model_fn import load_model32
    from .np_legacy import make_calibrator

    key = (root, run, k)
    if key not in _CACHE:
        state, A, Bp, _ = T.load_split(p_split(root, run, k))
        _CACHE[key] = (load_model32(state), make_calibrator(A, Bp))
    return _CACHE[key]


def chunk_path(root: str, run: str, idx: int) -> str:
    return os.path.join(p_np(root, run), f"chunk_{idx:05d}.csv")


def plan_chunks(root: str, runs=None) -> List[Tuple[str, int, int, int]]:
    """(run, chunk index, first job, last job + 1) for all chunks of the requested runs."""
    prof = load_profile(root)
    out = []
    for run in (runs or prof.runs):
        n = len(pd.read_csv(os.path.join(p_run(root, run), "jobs.csv")))
        for i, a in enumerate(range(0, n, prof.chunk_size)):
            out.append((run, i, a, min(a + prof.chunk_size, n)))
    return out


def run_chunk(task) -> Tuple[str, int, int, float]:
    """Worker: compute one chunk of NP jobs and write it atomically."""
    import torch
    import warnings

    from .np_legacy import np_onset_anchor

    root, run, idx, a, b = task
    out = chunk_path(root, run, idx)
    if os.path.isfile(out):
        return run, idx, 0, 0.0
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    t0 = time.time()
    jobs = pd.read_csv(os.path.join(p_run(root, run), "jobs.csv")).iloc[a:b]
    anchors = pd.read_csv(os.path.join(p_run(root, run), "anchors.csv"), dtype={"record": str}).set_index("anchor_id")
    te, va = load_preds(root, run)
    feat = pd.concat([te, va], ignore_index=True)
    feat["anchor_id"] = [f"{r}:{int(s)}:{rec}:{int(bi)}" for r, s, rec, bi in zip(feat["role"], feat["split"], feat["record"], feat["beat_idx"])]
    feat = feat.set_index("anchor_id")[["x0", "x1", "x2", "x3"]]
    rows = []
    import contextlib
    import io
    for j in jobs.itertuples(index=False):
        k = int(anchors.loc[j.anchor_id, "split"])
        model, cal = _np_objects(root, run, k)
        xstar = feat.loc[j.anchor_id].values.astype(np.float32)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = np_onset_anchor(model, cal, xstar, seed=int(j.seed), delta=float(j.delta))
        except Exception as e:  # unexpected: recorded, never silently replaced by a value
            r = {"seed": int(j.seed), "delta": float(j.delta), "error": f"fatal:{type(e).__name__}:{e}"}
        r.update({"job_id": int(j.job_id), "anchor_id": j.anchor_id, "variant": j.variant})
        rows.append(r)
    os.makedirs(p_np(root, run), exist_ok=True)
    atomic_to_csv(pd.DataFrame(rows), out, float_format="%.17g")
    return run, idx, len(rows), time.time() - t0


def np_status(root: str, runs=None) -> dict:
    tasks = plan_chunks(root, runs)
    done = [t for t in tasks if os.path.isfile(chunk_path(root, t[0], t[1]))]
    by_run: Dict[str, dict] = {}
    for run, idx, a, b in tasks:
        d = by_run.setdefault(run, {"chunks": 0, "chunks_done": 0, "jobs": 0, "jobs_done": 0})
        d["chunks"] += 1
        d["jobs"] += b - a
        if os.path.isfile(chunk_path(root, run, idx)):
            d["chunks_done"] += 1
            d["jobs_done"] += b - a
    return {"complete": len(done) == len(tasks), "chunks": len(tasks), "chunks_done": len(done), "by_run": by_run}


def stage_np(root: str, workers: int = 2, max_seconds: float = 0.0, runs=None) -> dict:
    """Run pending chunks.  ``max_seconds`` > 0 stops launching new chunks after that time."""
    import multiprocessing as mp

    log = get_logger("np", os.path.join(root, "logs", "np.log"))
    tasks = [(root, r, i, a, b) for (r, i, a, b) in plan_chunks(root, runs) if not os.path.isfile(chunk_path(root, r, i))]
    log.info("NP stage: %d pending chunks, %d workers, max_seconds=%s", len(tasks), workers, max_seconds or "none")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    done_jobs, done_time = 0, 0.0
    with ctx.Pool(processes=int(workers), maxtasksperchild=8) as pool:
        pending = list(tasks)
        active = []
        while pending or active:
            while pending and len(active) < workers and not (max_seconds and (time.time() - t0) > max_seconds):
                active.append(pool.apply_async(run_chunk, (pending.pop(0),)))
            if not active:
                break
            still = []
            for h in active:
                if h.ready():
                    run, idx, n, dt = h.get()
                    done_jobs += n
                    done_time += dt
                    log.info("chunk %s/%05d done: %d jobs in %.0f s (%.2f s/job)", run, idx, n, dt, dt / max(n, 1))
                else:
                    still.append(h)
            active = still
            time.sleep(0.5)
    st = np_status(root, runs)
    log.info("NP stage stopped: %d/%d chunks done; this call: %d jobs, %.0f s wall", st["chunks_done"], st["chunks"], done_jobs, time.time() - t0)
    return st


def load_np(root: str, run: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(p_np(root, run), "chunk_*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values("job_id").reset_index(drop=True)
