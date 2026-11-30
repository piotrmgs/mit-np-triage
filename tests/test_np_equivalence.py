"""The per-anchor wrapper reproduces the released code path, and is order-independent."""
import numpy as np
import pytest
import sympy
import torch

from accept_audit import config as C
from accept_audit.np_legacy import _legacy_extract, _series_strings, make_calibrator, np_onset_anchor

X, Y = sympy.symbols("x y")


@pytest.fixture(scope="module")
def setup():
    from src.find_up_synthetic import SimpleComplexNet

    torch.manual_seed(3)
    m = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS)
    m.eval()
    return m, make_calibrator(1.3, -0.2)


def _released_path(model, cal, xstar, seed):
    """Released functions called exactly as in post_processing_real.py (anchor loop body)."""
    import random

    from post_processing_real.post_processing_real import enforce_puiseux_ready_poly
    from src.local_analysis import (estimate_nonholomorphic_fraction, evaluate_poly_approx_quality,
                                    local_poly_approx_complex, puiseux_uncertain_point)
    from src.post_processing import interpret_puiseux_expansions, kink_score

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    kink_score(model, xstar, radius=0.01, samples=24, device="cpu")
    estimate_nonholomorphic_fraction(model, xstar, delta=0.05, n_samples=1000, kink_eps=1e-6, device="cpu")
    F, diag = local_poly_approx_complex(model, xstar, delta=0.05, degree=4, n_samples=600, device="cpu", calibrator=cal,
                                        remove_linear=True, exclude_kink_eps=1e-6, weight_by_distance=True, return_diag=True)
    F, _ = enforce_puiseux_ready_poly(F, X, Y, tol=1e-10)
    q = evaluate_poly_approx_quality(model=model, poly_expr=F, xstar=xstar, delta=0.05, n_samples=200, device="cpu",
                                     calibrator=cal, fit_diag=diag, include_linear_and_const=True)
    assert q["corr_pearson"] >= 0.5 and q["sign_agreement"] >= 0.75
    out = {}
    for name, bp in (("legacy", xstar), ("local", None)):
        ir = interpret_puiseux_expansions(puiseux_uncertain_point(F, prec=4, base_point=bp), X, Y)
        out[name] = _legacy_extract([r["puiseux_expr"] for r in ir])
    return out, q


@pytest.mark.parametrize("xs", [[0.7, -0.4, 0.3, 1.1], [-1.2, 0.5, 0.8, -0.3]])
def test_wrapper_equals_released_path(setup, xs):
    model, cal = setup
    xstar = np.asarray(xs, dtype=np.float32)
    ref, q = _released_path(model, cal, xstar, seed=4242)
    r = np_onset_anchor(model, cal, xstar, seed=4242)
    assert r["fit_ok"] == 1 and r["n_branches"] == 2
    for name in ("legacy", "local"):
        assert np.isclose(r[f"c2_{name}"], ref[name]["c2"], rtol=1e-12)
        assert np.isclose(r[f"c4_{name}"], ref[name]["c4"], rtol=1e-12)
        assert np.isclose(r[f"rdom_{name}"], ref[name]["rdom"], rtol=1e-12)
    assert np.isclose(r["fit_rmse"], q["RMSE"]) and np.isclose(r["fit_corr"], q["corr_pearson"])
    # the released score is the shifted one
    z = complex(xstar[0], xstar[2])
    assert r["c4_legacy"] == r["c4_local"]
    assert abs(r["rdom_legacy"] / (np.sqrt(6) * abs(z)) - 1) < 0.05


def test_order_and_chunk_independence(setup):
    model, cal = setup
    pts = [np.asarray(p, dtype=np.float32) for p in ([0.7, -0.4, 0.3, 1.1], [-1.2, 0.5, 0.8, -0.3], [0.1, 0.9, -0.6, 0.2])]
    seeds = [11, 22, 33]
    a = [np_onset_anchor(model, cal, p, seed=s) for p, s in zip(pts, seeds)]
    b = [np_onset_anchor(model, cal, p, seed=s) for p, s in reversed(list(zip(pts, seeds)))][::-1]
    for u, v in zip(a, b):
        for k in ("rdom_legacy", "rdom_local", "c2_local", "c4_local", "fit_rmse", "cond"):
            assert u[k] == v[k]
