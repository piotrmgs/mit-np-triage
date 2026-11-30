"""Additions of PROTOCOL Amendment 2: kink distances, the kappa score, display subsets."""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog

from accept_audit import config as C
from accept_audit import scores as SC
from accept_audit.model_fn import PARAM_KEYS, ScoreFn


def _random_fn(seed=0, hidden=7):
    g = torch.Generator().manual_seed(seed)
    shapes = {"fc1.weight_real": (hidden, 2), "fc1.weight_imag": (hidden, 2), "fc1.bias_real": (hidden,), "fc1.bias_imag": (hidden,),
              "fc2.weight_real": (2, hidden), "fc2.weight_imag": (2, hidden), "fc2.bias_real": (2,), "fc2.bias_imag": (2,)}
    state = {k: torch.randn(*shapes[k], generator=g, dtype=torch.float32) for k in PARAM_KEYS}
    return ScoreFn(state, 1.3, -0.2), state


def test_kink_distances_match_linear_programme():
    fn, state = _random_fn()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 4))
    d2, dinf = fn.kink_distances_np(X)
    W1r, W1i = state["fc1.weight_real"].double().numpy(), state["fc1.weight_imag"].double().numpy()
    b1r, b1i = state["fc1.bias_real"].double().numpy(), state["fc1.bias_imag"].double().numpy()
    for n, x in enumerate(X):
        best_inf, best_2 = np.inf, np.inf
        for h in range(len(W1r)):
            M = np.array([[W1r[h, 0], W1r[h, 1], -W1i[h, 0], -W1i[h, 1]],
                          [W1i[h, 0], W1i[h, 1], W1r[h, 0], W1r[h, 1]]])
            a = M @ x + np.array([b1r[h], b1i[h]])                   # (Re a_h, Im a_h)
            # min t  s.t.  M delta = -a,  -t <= delta_i <= t      (variables: delta_1..4, t)
            A_ub = np.vstack([np.hstack([np.eye(4), -np.ones((4, 1))]), np.hstack([-np.eye(4), -np.ones((4, 1))])])
            res = linprog(c=[0, 0, 0, 0, 1], A_ub=A_ub, b_ub=np.zeros(8), A_eq=np.hstack([M, np.zeros((2, 1))]), b_eq=-a,
                          bounds=[(None, None)] * 4 + [(0, None)], method="highs")
            assert res.status == 0
            best_inf = min(best_inf, res.x[4])
            best_2 = min(best_2, np.linalg.norm(np.linalg.lstsq(M, -a, rcond=None)[0]))
        assert np.isclose(dinf[n], best_inf, rtol=1e-7, atol=1e-10)
        assert np.isclose(d2[n], best_2, rtol=1e-9, atol=1e-12)
    assert np.all(dinf <= d2 * (1 + 1e-12)) and np.all(d2 <= 2 * dinf * (1 + 1e-12))


def test_kink_distance_zero_on_the_singular_set_and_g_is_not_smooth_there():
    fn, state = _random_fn(seed=3)
    W1r, W1i = state["fc1.weight_real"].double().numpy(), state["fc1.weight_imag"].double().numpy()
    b1r, b1i = state["fc1.bias_real"].double().numpy(), state["fc1.bias_imag"].double().numpy()
    h = 2
    M = np.array([[W1r[h, 0], W1r[h, 1], -W1i[h, 0], -W1i[h, 1]], [W1i[h, 0], W1i[h, 1], W1r[h, 0], W1r[h, 1]]])
    x0 = np.linalg.lstsq(M, -np.array([b1r[h], b1i[h]]), rcond=None)[0]          # a point with a_h(x0) = 0
    d2, dinf = fn.kink_distances_np(x0[None, :])
    assert d2[0] < 1e-12 and dinf[0] < 1e-12
    # crossing the set along a direction that changes a_h flips the unit's output by 2 * bias in modulus:
    # the logit has a jump-like change over a distance of 1e-3, far larger than away from the set
    u = M[0] / np.linalg.norm(M[0])
    jump = abs(fn.g_np((x0 + 5e-4 * u)[None, :])[0] - fn.g_np((x0 - 5e-4 * u)[None, :])[0])
    x1 = x0 + 0.5 * u
    smooth = abs(fn.g_np((x1 + 5e-4 * u)[None, :])[0] - fn.g_np((x1 - 5e-4 * u)[None, :])[0])
    assert jump > 20 * smooth


def test_kappa_is_registered_fixed_and_scale_free():
    s = SC.BY_KEY["kappa"]
    assert (s.rule, s.sign, s.column, s.expensive) == ("fixed", 1, "kappa", False)
    df = SC.add_derived(pd.DataFrame({"absz1": [1.0, 2.0], "hess_spec": [2.0, 3.0], "grad_norm": [4.0, 0.0]}))
    assert np.isclose(df["kappa"][0], 0.5) and np.isinf(df["kappa"][1])
    assert np.isclose(df["sqrt6_absz1"][1], 2 * np.sqrt(6))
    fn, state = _random_fn(seed=5)
    X = np.random.default_rng(2).normal(size=(5, 4))
    _, G, H = fn.grad_hess_np(X)
    fn2 = ScoreFn(state, 7.0 * fn.A, fn.B + 3.0)                     # another Platt map, same network
    _, G2, H2 = fn2.grad_hess_np(X)
    k = np.abs(np.linalg.eigvalsh(H)).max(axis=1) / np.linalg.norm(G, axis=1)
    k2 = np.abs(np.linalg.eigvalsh(H2)).max(axis=1) / np.linalg.norm(G2, axis=1)
    assert np.allclose(k, k2, rtol=1e-10)                            # invariant to the Platt slope and offset


def test_display_subsets_are_registry_keys_and_contain_the_primaries():
    for subset in (SC.BUDGET_TABLE_SCORES, SC.CURVE_SCORES, SC.KEY_SCORES):
        assert all(k in SC.BY_KEY for k in subset)
        assert subset[:3] == ("conf",) + SC.PRIMARY
    assert len({s.key for s in SC.REGISTRY}) == len(SC.REGISTRY) == 29
    assert C.PROTOCOL_AMENDMENTS[:2] == (1, 2)


def test_paired_ap_is_the_paired_bootstrap_difference():
    from accept_audit import analysis as A
    from accept_audit import metrics as M

    rng = np.random.default_rng(0)
    ra, rb = rng.normal(0.30, 0.05, 500), rng.normal(0.25, 0.05, 500)
    ra[:3] = np.nan                                                # undefined replicates are dropped and counted
    ev = {"a": {"ap": 0.31, "ap_reps": ra}, "b": {"ap": 0.24, "ap_reps": rb}}
    out = A.paired_ap(ev, "a", "b")
    d = (ra - rb)[3:]
    assert np.isclose(out["delta"], 0.07) and out["n_boot_valid"] == 497
    assert np.allclose(out["ci95"], np.percentile(d, [2.5, 97.5]))
    assert np.isclose(out["p_boot"], M.boot_p_two_sided(ra - rb))
