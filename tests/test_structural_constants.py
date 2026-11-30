"""Data-free tests of three structural facts about the released surrogate fit (PROTOCOL §1, Amendment 2).

They hold for ANY model whose calibrated logit is locally smooth, so they explain numbers of the
submitted manuscript without reference to the data:

1. Fidelity constants.  For a locally linear real target on the cube of half-width Delta (unit
   weights, no ridge, N -> infinity) the released holomorphic degree-4 fit followed by the released
   fidelity check returns
       Pearson = (26/45) sqrt(30/11) = 0.9542   and   RMSE = sqrt(19/270) ||grad g|| Delta,
   whatever the gradient.  (The submitted "median Pearson ~ 0.95" is this constant.)
2. Delta^2 law.  In the same limit the unshifted onset score of a smooth real target equals
   Delta^2 * Phi + O(Delta^4), where Phi depends only on the gradient and on the holomorphic part of
   the Hessian: it halves when the gradient doubles, doubles when the quadratic part doubles, and
   does not depend on third-order terms or on the Hermitian (Levi) part of the Hessian.
3. With the released ridge-to-sample ratio the law already bends at Delta = 0.05.

Expectations over the cube are computed with a 6-node Gauss–Legendre rule per axis, which is exact
for the polynomial integrands that occur (degree <= 11 per axis).
"""
import numpy as np

from accept_audit import np_fast

B1, B2 = 3.0 - 2.0j, -1.0 + 4.0j                       # linear part  Re(B1 z1 + B2 z2)
A11, A12, A22 = 1.0 + 0.5j, -0.7 + 0.2j, 0.3 - 1.1j    # Re(A11 z1^2 + A12 z1 z2 + A22 z2^2)
L11, L22, L12 = 0.8, -0.4, 0.3 + 0.6j                  # Hermitian (Levi) part
K3, C3 = 0.9 - 0.4j, 0.5 + 0.2j                        # third-order terms


class Target:
    """Real polynomial target with unit least-squares weights (duck-typed ``ScoreFn``)."""

    def __init__(self, lin=1.0, quad=1.0, herm=1.0, cubic=1.0):
        self.s = (lin, quad, herm, cubic)

    def g_np(self, X):
        X = np.atleast_2d(X)
        z1, z2 = X[:, 0] + 1j * X[:, 2], X[:, 1] + 1j * X[:, 3]
        lin, quad, herm, cubic = self.s
        return (lin * np.real(B1 * z1 + B2 * z2)
                + quad * np.real(A11 * z1 ** 2 + A12 * z1 * z2 + A22 * z2 ** 2)
                + herm * (L11 * np.abs(z1) ** 2 + L22 * np.abs(z2) ** 2 + 2 * np.real(L12 * z1 * np.conj(z2)))
                + cubic * (np.real(K3 * z1 ** 2 * np.conj(z2)) + np.real(C3 * z1 ** 3)))

    def first_layer_margin_np(self, X):
        return np.ones(len(np.atleast_2d(X)))


def _r(fn, delta, ridge=0.0):
    c = np_fast.fit_population(fn, np.zeros(4), delta=delta, ridge=ridge)
    nl = {k: v for k, v in c.items() if 2 <= k[0] + k[1] <= 4}
    return np_fast.rdom_from_branches(np_fast.branches_closed_form(nl))[2]


def _phi(lin=1.0, quad=1.0):
    """Limit of r / Delta^2 from the projection constants of the holomorphic fit."""
    c = {(2, 0): quad * (A11 / 2 - 3 / 14 * np.conj(A11)), (1, 1): quad * A12 / 2,
         (0, 2): quad * (A22 / 2 - 3 / 14 * np.conj(A22)),
         (3, 0): -7 / 36 * lin * np.conj(B1), (0, 3): -7 / 36 * lin * np.conj(B2)}
    return np_fast.rdom_from_branches(np_fast.branches_closed_form(c))[2]


def test_fidelity_constants_with_the_released_solver():
    from src.local_analysis import fit_polynomial_complex

    for delta in (0.05, 0.15):
        off, wq = np_fast._gl_cube(delta)
        z1, z2 = off[:, 0] + 1j * off[:, 2], off[:, 1] + 1j * off[:, 3]
        F = np.real(B1 * z1 + B2 * z2)                               # locally linear real target, score0 = 0
        grad_norm = np.sqrt(abs(B1) ** 2 + abs(B2) ** 2)
        coeffs, _, _ = fit_polynomial_complex(list(zip(z1, z2)), F, degree=4, remove_linear=False, weights=wq, ridge=0.0)
        c = dict(zip(np_fast.MONOS, coeffs))
        # projection constants: half of the linear part survives, the other half leaks into z^3
        assert np.isclose(c[(1, 0)], B1 / 2, atol=1e-9) and np.isclose(c[(0, 1)], B2 / 2, atol=1e-9)
        assert np.isclose(c[(3, 0)], -7 / 36 * np.conj(B1) / delta ** 2, rtol=1e-8)
        assert np.isclose(c[(0, 3)], -7 / 36 * np.conj(B2) / delta ** 2, rtol=1e-8)
        others = [abs(v) * delta ** (i + j) for (i, j), v in c.items() if (i, j) not in ((1, 0), (0, 1), (3, 0), (0, 3))]
        assert max(others) < 1e-9
        # released fidelity check: score_hat = score0 + Re(cx z1 + cy z2 + P_nl(z1, z2))
        hat = np.real(np_fast.design(z1, z2) @ coeffs)
        E = lambda v: float(np.sum(wq * v))  # noqa: E731
        rmse = np.sqrt(E((hat - F) ** 2))
        cov = E(hat * F) - E(hat) * E(F)
        pearson = cov / np.sqrt((E(hat ** 2) - E(hat) ** 2) * (E(F ** 2) - E(F) ** 2))
        assert np.isclose(pearson, 26 / 45 * np.sqrt(30 / 11), rtol=1e-9)
        assert np.isclose(pearson, 0.9542, atol=5e-5)
        assert np.isclose(rmse, np.sqrt(19 / 270) * grad_norm * delta, rtol=1e-9)


def test_delta_squared_law_in_the_ridge_free_limit():
    phi = _phi()
    errs = [abs(_r(Target(), d) / d ** 2 - phi) / phi for d in (0.04, 0.02, 0.01)]
    assert errs[2] < 5e-5                                             # converges to the closed form
    assert 3.5 < errs[0] / errs[1] < 4.5 and 3.5 < errs[1] / errs[2] < 4.5   # remainder is O(Delta^2) relative
    d = 0.01
    base = _r(Target(), d)
    assert np.isclose(_r(Target(lin=2.0), d) / base, 0.5, rtol=1e-3)          # degree -1 in the gradient
    assert np.isclose(_r(Target(quad=2.0), d) / base, 2.0, rtol=1e-3)         # degree +1 in the quadratic part
    assert np.isclose(_r(Target(cubic=0.0), d) / base, 1.0, rtol=1e-3)        # third-order terms: no effect
    assert np.isclose(_r(Target(herm=0.0), d) / base, 1.0, rtol=1e-3)         # Hermitian part: no effect
    assert np.isclose(_r(Target(), 0.15) / _r(Target(), 0.05), 9.0, rtol=0.02)


def test_released_ridge_bends_the_law_at_small_radius():
    """Ridge 1e-8 acts on unnormalised columns of size Delta^3, Delta^4: below Delta = 0.05 it dominates."""
    ridge = 1e-8
    assert _r(Target(), 0.05, ridge) / _r(Target(), 0.025, ridge) < 3.8       # ridge-free value: 4.00
    assert abs(_r(Target(), 0.05, 0.0) / _r(Target(), 0.025, 0.0) - 4.0) < 0.01
    assert _r(Target(), 0.025, ridge) / _r(Target(), 0.0125, ridge) < 1.0      # the score even decreases with Delta


def test_sampling_noise_of_the_quadratic_coefficients_at_n600():
    """For a locally linear target the fitted quadratic coefficients are pure sampling noise of size
    about 0.02 ||grad g|| / Delta at N = 600 (0.4 ||grad g|| at Delta = 0.05), whatever the curvature scale.

    Population residual of the holomorphic fit: E|r|^2 = (19/135) ||grad g||^2 Delta^2.  Asymptotic
    (sandwich) variance of the coefficient of a monomial m that is orthogonal to the rest of the
    basis: E[|r|^2 |m|^2] / (N (E|m|^2)^2).
    """
    delta, n = 0.05, 600
    grad_norm = np.sqrt(abs(B1) ** 2 + abs(B2) ** 2)
    off, wq = np_fast._gl_cube(delta)
    z1, z2 = off[:, 0] + 1j * off[:, 2], off[:, 1] + 1j * off[:, 3]
    F = np.real(B1 * z1 + B2 * z2)
    A = np_fast.design(z1, z2)
    sw = np.sqrt(wq)
    r = F - A @ np.linalg.lstsq(sw[:, None] * A, sw * F.astype(complex), rcond=None)[0]
    E = lambda v: float(np.sum(wq * v))  # noqa: E731
    assert np.isclose(E(np.abs(r) ** 2), 19 / 135 * (grad_norm * delta) ** 2, rtol=1e-9)
    unit = grad_norm / delta
    pred = {m: np.sqrt(E(np.abs(r) ** 2 * np.abs(mono) ** 2) / (n * E(np.abs(mono) ** 2) ** 2)) / unit
            for m, mono in (((2, 0), z1 ** 2), ((0, 2), z2 ** 2), ((1, 1), z1 * z2))}
    assert 0.0195 < pred[(2, 0)] < 0.0210 and 0.0195 < pred[(0, 2)] < 0.0210 and 0.024 < pred[(1, 1)] < 0.027
    rng = np.random.default_rng(20261127)
    est = []
    for _ in range(800):                                             # the released problem: N = 600, ridge 1e-8
        X = rng.uniform(-delta, delta, size=(n, 4))
        a1, a2 = X[:, 0] + 1j * X[:, 2], X[:, 1] + 1j * X[:, 3]
        Ar = np.vstack([np_fast.design(a1, a2), np.sqrt(1e-8) * np.eye(len(np_fast.MONOS))])
        br = np.concatenate([np.real(B1 * a1 + B2 * a2).astype(complex), np.zeros(len(np_fast.MONOS))])
        est.append(np.linalg.lstsq(Ar, br, rcond=None)[0])
    est = np.asarray(est)
    for m, p in pred.items():
        rms = np.sqrt(np.mean(np.abs(est[:, np_fast.MONO_INDEX[m]]) ** 2)) / unit
        assert abs(rms / p - 1.0) < 0.12, (m, rms, p)             # Monte Carlo error of an rms over 800 draws: about 2.5 %
