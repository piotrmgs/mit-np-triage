"""Closed-form branches vs the released symbolic routine; analytic properties of the fits."""
import numpy as np
import sympy
import torch

from accept_audit import config as C
from accept_audit import np_fast
from accept_audit.model_fn import ScoreFn


def test_closed_form_matches_released_puiseux():
    from src.puiseux import puiseux_expansions

    x, y = sympy.symbols("x y")
    rng = np.random.default_rng(0)
    for trial in range(3):
        c = {}
        for (i, j) in np_fast.MONOS:
            if 2 <= i + j <= 4:
                c[(i, j)] = {2: 3.0, 3: 300.0, 4: 200.0}[i + j] * (rng.normal() + 1j * rng.normal())
        expr = sum((sympy.Float(v.real) + sympy.I * sympy.Float(v.imag)) * x ** i * y ** j for (i, j), v in c.items())
        sym = np.array([[complex(sympy.N(sympy.expand(e).coeff(x, k))) for k in range(1, 5)]
                        for e in puiseux_expansions(sympy.expand(expr), x, y, 4)])
        cf = np_fast.branches_closed_form(c)
        assert sym.shape == cf.shape == (2, 4)
        for b in cf:
            k = int(np.argmin(np.abs(sym[:, 0] - b[0])))
            assert np.allclose(sym[k], b, rtol=1e-6)


def test_wirtinger_coefficients_of_known_function():
    # g = Re(h(z)) + L |z1|^2 with h holomorphic: holomorphic Taylor coefficients are those of h/2
    import torch.func as tf

    h = {(2, 0): 1.0 + 0.5j, (1, 1): -0.7 + 0.2j, (0, 2): 0.3 - 1.1j, (3, 0): 0.4 - 0.2j, (2, 2): 0.9 + 0.3j, (0, 4): -0.5j}

    def g(x):
        z1 = torch.complex(x[0], x[2]); z2 = torch.complex(x[1], x[3])
        val = sum(torch.tensor(c, dtype=torch.complex128) * z1 ** i * z2 ** j for (i, j), c in h.items())
        return val.real + 0.8 * (x[0] ** 2 + x[2] ** 2)

    x0 = torch.zeros(4, dtype=torch.float64)
    d1 = tf.jacrev(g); d2 = tf.jacfwd(d1); d3 = tf.jacfwd(d2); d4 = tf.jacfwd(d3)
    c = np_fast.wirtinger_coeffs(d2(x0).numpy(), d3(x0).numpy(), d4(x0).numpy())
    for k, v in h.items():
        assert np.isclose(c[k], v / 2, atol=1e-10)
    assert abs(c[(1, 2)]) < 1e-10 and abs(c[(4, 0)]) < 1e-10


def test_population_fit_reproduces_projection_constants():
    """Real linear + quadratic target: c10 = a/2, c30 = -(7/36) conj(a)/Delta^2, c20 = q/2 - (3/14) conj(q)."""
    a1, a2, q20 = 3.0 - 2.0j, -1.0 + 4.0j, 1.0 + 0.5j

    class Fn:
        def g_np(self, X):
            X = np.atleast_2d(X); z1 = X[:, 0] + 1j * X[:, 2]; z2 = X[:, 1] + 1j * X[:, 3]
            return np.real(a1 * z1 + a2 * z2 + q20 * z1 ** 2)

        def first_layer_margin_np(self, X):
            return np.ones(len(np.atleast_2d(X)))

    d = 0.05
    c = np_fast.fit_population(Fn(), np.zeros(4), delta=d, ridge=0.0)
    assert np.isclose(c[(1, 0)], a1 / 2, rtol=1e-8) and np.isclose(c[(0, 1)], a2 / 2, rtol=1e-8)
    assert np.isclose(c[(3, 0)] * d ** 2, -(7 / 36) * np.conj(a1), rtol=1e-6)
    assert np.isclose(c[(0, 3)] * d ** 2, -(7 / 36) * np.conj(a2), rtol=1e-6)
    assert np.isclose(c[(2, 0)], q20 / 2 - (3 / 14) * np.conj(q20), rtol=1e-6)


def test_quadrature_is_converged():
    from src.find_up_synthetic import SimpleComplexNet

    torch.manual_seed(5)
    m = SimpleComplexNet(in_features=2, hidden_features=C.HIDDEN, out_features=2, bias=C.MODRELU_BIAS)
    fn = ScoreFn(m.state_dict(), 1.0, 0.0)
    X = np.random.default_rng(0).normal(size=(8, 4))
    for x in X:
        c6 = np_fast.fit_population(fn, x, m=6)
        c8 = np_fast.fit_population(fn, x, m=8)
        v6 = np.array([c6[k] for k in np_fast.MONOS]); v8 = np.array([c8[k] for k in np_fast.MONOS])
        assert np.linalg.norm(v6 - v8) / np.linalg.norm(v8) < 5e-2
