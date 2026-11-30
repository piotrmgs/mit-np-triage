"""Splits, cohorts, functional model."""
import numpy as np
import pandas as pd
import torch

from accept_audit import cohorts as CO
from accept_audit import config as C
from accept_audit import splits as S
from accept_audit.model_fn import ScoreFn


def test_records_and_groups():
    assert len(C.RECORDS) == 43 and not set(C.RECORDS) & set(C.RECORDS_PACED) and "232" not in C.RECORDS
    assert C.PATIENT_GROUP["201"] == C.PATIENT_GROUP["202"] == "201"
    assert len(set(C.PATIENT_GROUP.values())) == 42


def test_every_record_is_test_once_and_roles_are_disjoint():
    fo = S.assign_folds()
    assert fo["201"] == fo["202"]
    seen = []
    for k in range(C.K_FOLDS):
        p = S.split_records(fo, k)
        assert not (set(p["train"]) & set(p["val"])) and not (set(p["train"]) & set(p["test"])) and not (set(p["val"]) & set(p["test"]))
        assert sorted(p["train"] + p["val"] + p["test"]) == sorted(C.RECORDS)
        seen += p["test"]
    assert sorted(seen) == sorted(C.RECORDS)
    assert S.assign_folds() == fo  # deterministic, label-free


def test_cohort_sampling_is_label_free_nested_and_capped():
    rng = np.random.default_rng(0)
    rows = []
    for rec, n in (("100", 500), ("101", 40), ("103", 7)):
        rows.append(pd.DataFrame({"role": "test", "split": 0, "record": rec, "beat_idx": np.arange(n), "pmax": rng.uniform(0.5, 1, n)}))
    te = pd.concat(rows, ignore_index=True)
    va = te.copy(); va["role"] = "val"; va["split"] = 1
    nb = {"100": 500, "101": 40, "103": 7}
    a = CO.build_anchor_table(te, va, nb, cap_accept=20, cap_defer=5, cap_val=3, retest_per_record=4, full=True)
    t = a[a.role == "test"]
    for tag, tau in (("A90", 0.90), ("A95", 0.95), ("A98", 0.98)):
        s = t[t[tag] == 1]
        assert (s.pmax >= tau).all() and s.groupby("record").size().max() <= 20
        # prefix property: selected anchors are the lowest audit ranks among eligible beats of the record
        for rec, g in s.groupby("record"):
            elig = te[(te.record == rec) & (te.pmax >= tau)]
            rk = CO.audit_rank(rec, nb[rec])[elig.beat_idx.values]
            assert set(g.audit_rank) == set(np.sort(rk)[:len(g)])
    assert (t[t.D95 == 1].pmax < 0.95).all() and t[t.RT == 1].A95.all()
    assert t[t.RT == 1].groupby("record").size().max() <= 4
    b = CO.build_anchor_table(te, va, nb, cap_accept=20, cap_defer=5, cap_val=3, retest_per_record=4, full=True)
    assert a.equals(b)
    j1, j2 = CO.np_jobs(a, "R1", True), CO.np_jobs(a.sample(frac=1, random_state=1), "R1", True)
    assert dict(zip(j1.anchor_id + j1.variant, j1.seed)) == dict(zip(j2.anchor_id + j2.variant, j2.seed))


def test_functional_model_matches_released_module():
    from src.find_up_synthetic import SimpleComplexNet, complex_modulus_to_logits

    torch.manual_seed(0)
    m = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS)
    A, B = 1.7, -0.4
    fn = ScoreFn(m.state_dict(), A, B)
    X = np.random.default_rng(0).normal(size=(64, 4))
    md = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS).double()
    md.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
    with torch.no_grad():
        lg = complex_modulus_to_logits(md(torch.from_numpy(X)))
        ref = (A * (lg[:, 1] - lg[:, 0]) + B).numpy()
        lg32 = complex_modulus_to_logits(m(torch.from_numpy(X.astype(np.float32))))
        ref32 = (A * (lg32[:, 1] - lg32[:, 0]) + B).numpy()
    assert np.abs(fn.g_np(X) - ref).max() < 1e-12
    assert np.abs(fn.g_np(X.astype(np.float32).astype(np.float64)) - ref32).max() < 1e-4
    g, G, H = fn.grad_hess_np(X[:8])
    eps = 1e-6
    Gfd = np.stack([(fn.g_np(X[:8] + eps * np.eye(4)[j]) - fn.g_np(X[:8] - eps * np.eye(4)[j])) / (2 * eps) for j in range(4)], axis=1)
    assert np.allclose(G, Gfd, rtol=1e-4, atol=1e-5) and np.allclose(H, np.swapaxes(H, 1, 2))
