# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Training stage (PROTOCOL §4): one frozen classifier + Platt map per split.

Uses the released building blocks unchanged: ``create_train_val_test_loaders`` (StandardScaler
fitted on the training records, class-balanced sampler), ``SimpleComplexNet`` and ``train_model``
(Adam, weight decay 1e-4, early stopping on validation accuracy).  Platt scaling is the released
estimator (L2-regularised logistic regression, C = 1, on the raw logit difference of the
validation records); here its two parameters are stored explicitly.
"""
from __future__ import annotations

import os
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from . import config as C
from .model_fn import ScoreFn
from .util import atomic_to_csv, write_json


def split_seed(train_seed: int, split: int) -> int:
    """Seed of split ``split`` (0-based) of a run with training seed ``train_seed``."""
    return int(train_seed) + 97 * (int(split) + 1)


def fit_platt(d_val: np.ndarray, y_val: np.ndarray):
    """Released Platt estimator (src/find_up_real.py L205): returns (A, B) with p = sigmoid(A d + B)."""
    from sklearn.linear_model import LogisticRegression

    y_val = np.asarray(y_val).astype(int)
    if len(np.unique(y_val)) < 2 or len(y_val) < 10:
        raise RuntimeError("Platt scaling needs both classes in the validation records")
    lr = LogisticRegression(solver="lbfgs", C=C.PLATT_C, max_iter=1000)
    lr.fit(np.asarray(d_val, dtype=np.float64).reshape(-1, 1), y_val)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _pred_table(fn: ScoreFn, feats: Dict[str, np.ndarray], mask: np.ndarray, Xs: np.ndarray, role: str, split: int) -> pd.DataFrame:
    g = fn.g_np(Xs)
    d = (g - fn.B) / fn.A
    pmax = expit(np.abs(g))
    pred = (g > 0).astype(int)
    y = feats["label"][mask].astype(int)
    return pd.DataFrame({
        "role": role,
        "split": int(split),
        "record": feats["record"][mask],
        "beat_idx": feats["beat_idx"][mask].astype(int),
        "ann_sample": feats["ann_sample"][mask].astype(int),
        "label": y,
        "x0": Xs[:, 0], "x1": Xs[:, 1], "x2": Xs[:, 2], "x3": Xs[:, 3],
        "d_raw": d,
        "g": g,
        "pmax": pmax,
        "pred": pred,
        "is_error": (pred != y).astype(int),
    })


def train_split(feats: Dict[str, np.ndarray], parts: Dict[str, list], out_dir: str, *, train_seed: int,
                split: int, epochs: int = C.EPOCHS, log=None) -> dict:
    """Train, calibrate and export predictions for one split.  Idempotent: skips if complete."""
    from src.find_up_real import create_train_val_test_loaders, seed_everything, train_model
    from src.find_up_synthetic import SimpleComplexNet

    done = os.path.join(out_dir, "DONE.json")
    if os.path.isfile(done):
        return {"skipped": True}
    os.makedirs(out_dir, exist_ok=True)
    rec = feats["record"]
    m_tr, m_va, m_te = (np.isin(rec, parts[k]) for k in ("train", "val", "test"))
    X, y = feats["feat"], feats["label"].astype(int)
    seed = split_seed(train_seed, split)

    torch.set_num_threads(1)
    seed_everything(seed)
    tr_ld, va_ld, te_ld, scaler = create_train_val_test_loaders(
        X[m_tr], y[m_tr], X[m_va], y[m_va], X[m_te], y[m_te],
        batch_size=C.BATCH_SIZE, num_workers=0, pin_memory=False, seed=seed,
    )
    torch.manual_seed(seed)
    model = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS)
    history, best_state = train_model(model, tr_ld, va_ld, epochs=int(epochs), lr=C.LR, device="cpu")
    if best_state is None:
        raise RuntimeError("training returned no checkpoint")
    state = {k: v.detach().cpu().clone() for k, v in best_state.items()}

    # standardised float32 features exactly as fed to the network
    Xs = {k: te.dataset.tensors[0].numpy().astype(np.float64) for k, te in (("train", tr_ld), ("val", va_ld), ("test", te_ld))}
    raw = ScoreFn(state, 1.0, 0.0)
    A, B = fit_platt(raw.g_np(Xs["val"]), y[m_va])
    fn = ScoreFn(state, A, B)

    torch.save(state, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    write_json(os.path.join(out_dir, "platt.json"), {"A": A, "B": B})
    write_json(os.path.join(out_dir, "history.json"), history)
    atomic_to_csv(_pred_table(fn, feats, m_va, Xs["val"], "val", split), os.path.join(out_dir, "pred_val.csv"), float_format="%.17g")
    atomic_to_csv(_pred_table(fn, feats, m_te, Xs["test"], "test", split), os.path.join(out_dir, "pred_test.csv"), float_format="%.17g")
    np.savez_compressed(os.path.join(out_dir, "train_features.npz"), X=Xs["train"].astype(np.float32), y=y[m_tr].astype(np.int8))
    info = {
        "split": int(split), "seed": int(seed), "epochs_run": int(len(history.get("train_loss", []))),
        "best_val_acc": float(max(history.get("val_acc", [float("nan")]))),
        "n_train": int(m_tr.sum()), "n_val": int(m_va.sum()), "n_test": int(m_te.sum()),
        "pos_train": int(y[m_tr].sum()), "pos_val": int(y[m_va].sum()), "pos_test": int(y[m_te].sum()),
        "platt_A": A, "platt_B": B,
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "records": parts,
        "state_sha256": _state_hash(state),
    }
    write_json(done, info)
    if log:
        log.info("split %d: seed=%d epochs=%d best_val_acc=%.4f Platt A=%.4f B=%.4f n(train/val/test)=%d/%d/%d",
                 split, seed, info["epochs_run"], info["best_val_acc"], A, B, info["n_train"], info["n_val"], info["n_test"])
    return info


def _state_hash(state: Dict[str, torch.Tensor]) -> str:
    import hashlib

    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].numpy().tobytes())
    return h.hexdigest()


def load_split(split_dir: str):
    """(state_dict, A, B, scaler) of a trained split."""
    from .util import read_json

    state = torch.load(os.path.join(split_dir, "model.pt"), map_location="cpu")
    pl = read_json(os.path.join(split_dir, "platt.json"))
    with open(os.path.join(split_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return state, float(pl["A"]), float(pl["B"]), scaler
