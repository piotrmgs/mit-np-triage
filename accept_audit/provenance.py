# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Platform and bit-level provenance of a run root (PROTOCOL Amendment 2, A2.4).  Label-free.

Feature configuration S contains a coordinate that is floating-point rounding residue of the
Hilbert transform (PROTOCOL §1), rescaled to unit variance.  Whether a re-run on another machine
reproduces configuration S bit for bit therefore depends on the platform (CPU instruction set,
SciPy's bundled pocketfft, BLAS).  ``write_provenance`` records what is needed to tell:

* platform, CPU model and SIMD flags, library versions, BLAS/LAPACK build information;
* SHA-256 of the raw feature matrix and of the label-free beat index;
* per run and split: SHA-256 of the standardised float32 feature matrices (train / validation /
  test, exactly as fed to the network), of the network weights and the Platt parameters.

Two roots with identical hashes were computed from bit-identical inputs and weights.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict

import numpy as np
import pandas as pd

from . import config as C
from . import pipeline as P
from .util import read_json, sha256_file, versions, write_json


def _sha_array(a: np.ndarray, dtype) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=dtype)).tobytes()).hexdigest()


def _cpu() -> Dict[str, object]:
    out: Dict[str, object] = {}
    try:
        with open("/proc/cpuinfo") as f:
            block = f.read().split("\n\n")[0]
        kv = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in block.splitlines() if ":" in l}
        out["model_name"] = kv.get("model name", "")
        flags = set(kv.get("flags", "").split())
        out["simd_flags"] = sorted(f for f in flags if f.startswith(("sse", "ssse", "avx", "fma", "f16c")))
    except Exception as e:  # not Linux
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _blas() -> Dict[str, object]:
    out: Dict[str, object] = {}
    try:
        cfg = np.show_config(mode="dicts")
        out["numpy_build"] = {k: {kk: vv for kk, vv in v.items() if kk in ("name", "version", "openblas configuration")}
                              for k, v in cfg.get("Build Dependencies", {}).items()}
        out["numpy_simd"] = cfg.get("SIMD Extensions", {})
    except Exception as e:
        out["numpy_build_error"] = f"{type(e).__name__}: {e}"
    try:
        import threadpoolctl

        out["threadpools"] = [{k: d.get(k) for k in ("user_api", "internal_api", "version", "threading_layer", "architecture", "num_threads")}
                              for d in threadpoolctl.threadpool_info()]
    except Exception as e:
        out["threadpools_error"] = f"{type(e).__name__}: {e}"
    try:
        import torch

        out["torch_config"] = [l.strip() for l in torch.__config__.show().splitlines()[1:9]]
        out["torch_num_threads"] = int(torch.get_num_threads())
    except Exception as e:
        out["torch_error"] = f"{type(e).__name__}: {e}"
    return out


def write_provenance(root: str) -> dict:
    prep = P.p_data(root)
    z = np.load(os.path.join(prep, "features.npz"), allow_pickle=False)
    info: dict = {
        "protocol": {"version": C.PROTOCOL_VERSION, "amendments": list(C.PROTOCOL_AMENDMENTS)},
        "versions": versions(), "cpu": _cpu(), "blas": _blas(),
        "fft_note": "features use scipy.signal.hilbert (scipy.fft, bundled pocketfft; no separate version number)",
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")},
        "data": {
            "features_npz_sha256": sha256_file(os.path.join(prep, "features.npz")),
            "feat_raw_float32_sha256": _sha_array(z["feat_raw"], np.float32),
            "feat_raw_im_z1_column_sha256": _sha_array(z["feat_raw"][:, 2], np.float32),
            "beat_index_sha256": hashlib.sha256("\n".join(f"{r}:{int(b)}" for r, b in zip(z["record"].astype(str), z["beat_idx"])).encode()).hexdigest(),
            "n_beats": int(len(z["beat_idx"])),
        },
        "runs": {},
    }
    for run in P.load_profile(root).runs:
        splits = {}
        for k in range(C.K_FOLDS):
            d = P.p_split(root, run, k)
            if not os.path.isfile(os.path.join(d, "DONE.json")):
                continue
            done = read_json(os.path.join(d, "DONE.json"))
            tr = np.load(os.path.join(d, "train_features.npz"))
            row = {"seed": done["seed"], "state_sha256": done["state_sha256"], "platt_A": done["platt_A"], "platt_B": done["platt_B"],
                   "x_train_float32_sha256": _sha_array(tr["X"], np.float32)}
            for role in ("val", "test"):
                x = pd.read_csv(os.path.join(d, f"pred_{role}.csv"), usecols=["x0", "x1", "x2", "x3"]).values
                row[f"x_{role}_float32_sha256"] = _sha_array(x, np.float32)
            splits[str(k)] = row
        if splits:
            info["runs"][run] = {"spec": list(C.run_spec(run)), "splits": splits}
    write_json(os.path.join(root, "provenance.json"), info)
    return info
