# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Data stage (PROTOCOL §2): beats, labels and the released C^2 features, one record at a time.

The signal processing is the released one, called unchanged:
``mit_bih_pre.pre_pro.process_record`` (band-pass, windowing, Hilbert transform) and
``src.find_up_real.compress_to_C2`` (mean and mean first difference of the analytic signal).
This module only adds beat identities (annotation sample index), file hashes and diagnostics.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np

from . import config as C
from .util import sha256_file, write_json, versions


def _beat_index(data_dir: str, rec: str):
    """Annotation sample indices and labels of the beats kept by ``process_record``.

    Mirrors the filter of ``mit_bih_pre/pre_pro.py`` L149-L156: symbol in {N, V} and the
    128-sample window [s-50, s+78) inside the record.
    """
    import wfdb

    path = os.path.join(data_dir, rec)
    ann = wfdb.rdann(path, extension="atr")
    hdr = wfdb.rdheader(path)
    n_sig = int(hdr.sig_len)
    samples, labels = [], []
    for s, sym in zip(ann.sample, ann.symbol):
        if sym not in ("N", "V"):
            continue
        if s - C.PRE_SAMPLES < 0 or (s - C.PRE_SAMPLES + C.WINDOW_SIZE) > n_sig:
            continue
        samples.append(int(s))
        labels.append(0 if sym == "N" else 1)
    return np.asarray(samples, dtype=np.int64), np.asarray(labels, dtype=np.int8), list(hdr.sig_name)


def load_record(data_dir: str, rec: str) -> Dict[str, np.ndarray]:
    """Beats of one record: annotation samples, labels, released 4-dim raw features."""
    import logging

    from mit_bih_pre.pre_pro import process_record
    from src.find_up_real import compress_to_C2

    for ext in (".dat", ".hea", ".atr"):
        if not os.path.isfile(os.path.join(data_dir, rec + ext)):
            raise FileNotFoundError(f"record {rec}: missing {rec}{ext} in {data_dir}")
    lvl = logging.getLogger().level
    samples, labels = process_record(rec, data_dir, C.WINDOW_SIZE, C.PRE_SAMPLES, C.FS)
    logging.getLogger().setLevel(lvl)
    ann_sample, lab, sig_names = _beat_index(data_dir, rec)
    if len(samples) != len(ann_sample):
        raise RuntimeError(f"record {rec}: beat count mismatch ({len(samples)} vs {len(ann_sample)})")
    if not np.array_equal(np.asarray(labels, dtype=np.int8), lab):
        raise RuntimeError(f"record {rec}: label mismatch between process_record and annotation index")
    if len(samples) == 0:
        raise RuntimeError(f"record {rec}: no N/V beats")
    X = np.asarray(samples, dtype=np.float64)
    feat = compress_to_C2(X, window_size=C.WINDOW_SIZE)  # float32 (n, 4): Re mu, Re slope, Im mu, Im slope
    return {
        "record": np.asarray([rec] * len(lab)),
        "beat_idx": np.arange(len(lab), dtype=np.int32),
        "ann_sample": ann_sample,
        "label": lab,
        "feat_raw": feat.astype(np.float32),
        "sig_names": sig_names,
        "amp_max": np.abs(X).max(axis=1).astype(np.float32),
    }


def prepare(data_dir: str, out_dir: str, records=C.RECORDS, log=None) -> dict:
    """Build ``features.npz`` and ``data_manifest.json`` for all protocol records."""
    os.makedirs(out_dir, exist_ok=True)
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("record", "beat_idx", "ann_sample", "label", "feat_raw", "amp_max")}
    per_record = []
    files = {}
    for rec in records:
        d = load_record(data_dir, rec)
        for k in parts:
            parts[k].append(d[k])
        for ext in (".dat", ".hea", ".atr"):
            files[rec + ext] = sha256_file(os.path.join(data_dir, rec + ext))
        im = d["feat_raw"][:, 2].astype(np.float64)
        per_record.append({
            "record": rec,
            "patient_group": C.PATIENT_GROUP.get(rec, rec),
            "n_beats": int(len(d["label"])),
            "n_N": int((d["label"] == 0).sum()),
            "n_V": int((d["label"] == 1).sum()),
            "sig_names": d["sig_names"],
            "im_mu_abs_max": float(np.abs(im).max()),
            "im_mu_std": float(im.std()),
        })
        if log:
            log.info("record %s: beats=%d (N=%d, V=%d) leads=%s max|Im mu|=%.2e", rec, len(d["label"]),
                     per_record[-1]["n_N"], per_record[-1]["n_V"], d["sig_names"], per_record[-1]["im_mu_abs_max"])
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(os.path.join(out_dir, "features.npz"), **arrays)
    im_all = arrays["feat_raw"][:, 2].astype(np.float64)
    manifest = {
        "protocol_version": C.PROTOCOL_VERSION,
        "data_dir": os.path.abspath(data_dir),
        "records": list(records),
        "n_records": len(records),
        "n_beats": int(len(arrays["label"])),
        "n_N": int((arrays["label"] == 0).sum()),
        "n_V": int((arrays["label"] == 1).sum()),
        "per_record": per_record,
        "file_sha256": files,
        "features_sha256": sha256_file(os.path.join(out_dir, "features.npz")),
        "im_mu_raw": {
            "abs_max": float(np.abs(im_all).max()),
            "std": float(im_all.std()),
            "n_distinct": int(len(np.unique(im_all))),
            "frac_exact_zero": float(np.mean(im_all == 0.0)),
        },
        "versions": versions(),
    }
    write_json(os.path.join(out_dir, "data_manifest.json"), manifest)
    return manifest


def load_features(prep_dir: str, feature_config: str) -> Dict[str, np.ndarray]:
    """Load prepared features.  ``S`` = as released; ``F`` = Im(mean) coordinate set to exactly 0."""
    z = np.load(os.path.join(prep_dir, "features.npz"), allow_pickle=False)
    out = {k: z[k] for k in z.files}
    feat = out["feat_raw"].astype(np.float32).copy()
    if feature_config == "S":
        pass
    elif feature_config == "F":
        feat[:, 2] = 0.0
    else:
        raise ValueError(f"unknown feature configuration {feature_config!r}")
    out["feat"] = feat
    out["record"] = out["record"].astype(str)
    return out
