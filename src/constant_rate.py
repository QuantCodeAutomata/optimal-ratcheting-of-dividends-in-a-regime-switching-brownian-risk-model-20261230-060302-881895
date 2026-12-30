"""Value function of a constant dividend rate (paper Section 3, Eqs. (3.3)-(3.5)).

Three routes are provided:

* spectral: decaying modes of the killed matrix exponent F(theta);
* matrix exponential: V = c (I - e^{Lambda^- x}) rho, with Lambda^- taken from the
  stable invariant subspace of the first-order form of Eq. (3.3);
* boundary-value problem: scipy.integrate.solve_bvp applied to Eq. (3.3).
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import solve_bvp
from scipy.linalg import expm, schur, svd

from src.model import RegimeModel

ROOT_SEPARATION = 1e-7  # smaller gaps between zeros are treated as a repeated zero


def killed_exponent(model: RegimeModel, c: float, theta: complex) -> np.ndarray:
    """F(theta) = Sigma^2 theta^2 / 2 + (M - c I) theta + (Q - R)."""
    diag = 0.5 * model.sigma**2 * theta**2 + (model.mu - c) * theta - model.r
    return model.Q + np.diag(diag)


def _determinant(matrix: list) -> Polynomial:
    """Laplace expansion of a matrix with polynomial entries."""
    if len(matrix) == 1:
        return matrix[0][0]
    total = Polynomial([0.0])
    for col, entry in enumerate(matrix[0]):
        minor = [row[:col] + row[col + 1 :] for row in matrix[1:]]
        total = total + (-1) ** col * entry * _determinant(minor)
    return total


def det_polynomial(model: RegimeModel, c: float) -> Polynomial:
    """det F(theta) as a scalar polynomial of degree 2N."""
    n = model.n_regimes
    entries = [
        [
            Polynomial([model.Q[i, i] - model.r[i], model.mu[i] - c, 0.5 * model.sigma[i] ** 2])
            if i == j
            else Polynomial([model.Q[i, j]])
            for j in range(n)
        ]
        for i in range(n)
    ]
    return _determinant(entries)


def characteristic_roots(model: RegimeModel, c: float) -> np.ndarray:
    """All 2N zeros of det F, sorted by real part and polished by Newton steps."""
    poly = det_polynomial(model, c)
    derivative = poly.deriv()
    roots = poly.roots().astype(complex)
    for _ in range(3):
        roots = roots - poly(roots) / derivative(roots)
    return roots[np.argsort(roots.real)]


@dataclass(frozen=True)
class ConstantRateValue:
    """V(x, i) = c rho_i + sum_k w_k v_k(i) e^{theta_k x} over the N decaying zeros theta_k."""

    c: float
    rho: np.ndarray
    roots: np.ndarray
    modes: np.ndarray  # column k is the null vector v_k of F(theta_k)
    weights: np.ndarray

    def _combine(self, factors: np.ndarray) -> np.ndarray:
        return np.real(factors @ (self.modes * self.weights).T)

    def value(self, x: np.ndarray) -> np.ndarray:
        """V at the points ``x``; shape (len(x), N). The expm1 form gives V(0) = 0 exactly."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._combine(np.expm1(np.outer(x, self.roots)))

    def derivative(self, x: np.ndarray, order: int = 1) -> np.ndarray:
        """Surplus derivative of the given order (>= 1); shape (len(x), N)."""
        if order < 1:
            raise ValueError("order must be at least 1")
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._combine(np.exp(np.outer(x, self.roots)) * self.roots**order)

    def increment(self, x: np.ndarray, dx: float) -> np.ndarray:
        """V(x + dx) - V(x) without cancellation; shape (len(x), N)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._combine(np.exp(np.outer(x, self.roots)) * np.expm1(self.roots * dx))

    def slope_upper_bound(self, x: np.ndarray) -> np.ndarray:
        """Bound on V'(y, i) valid for all y >= x; shape (len(x), N).

        Dropping the negative exponential terms of V' leaves a non-increasing
        function that dominates V'. Requires real zeros.
        """
        if np.iscomplexobj(self.roots):
            raise ValueError("the slope bound requires real zeros of det F")
        x = np.atleast_1d(np.asarray(x, dtype=float))
        coefficients = self.modes * self.weights * self.roots
        return np.exp(np.outer(x, self.roots)) @ np.clip(coefficients, 0.0, None).T


def spectral_value(model: RegimeModel, c: float) -> ConstantRateValue:
    """Solve Eq. (3.3) from the decaying modes e^{theta_k x} v_k and V(0) = 0."""
    n = model.n_regimes
    roots = characteristic_roots(model, c)
    stable = roots[roots.real < 0]
    if stable.size != n:
        raise ValueError(f"expected {n} zeros with negative real part, found {stable.size}")
    gaps = np.abs(stable[:, None] - stable[None, :]) + np.eye(n)
    if np.min(gaps) < ROOT_SEPARATION:
        raise ValueError("repeated zeros of det F need Jordan chains; use value_matrix_exponential")
    if np.all(np.abs(stable.imag) < 1e-12):
        stable = stable.real
    modes = np.empty((n, n), dtype=stable.dtype)
    for k, theta in enumerate(stable):
        null_vector = svd(killed_exponent(model, c, theta))[2][-1].conj()
        modes[:, k] = null_vector / null_vector[np.argmax(np.abs(null_vector))]
    weights = np.linalg.solve(modes, -c * model.rho)
    return ConstantRateValue(float(c), model.rho, stable, modes, weights)


def companion_matrix(model: RegimeModel, c: float) -> np.ndarray:
    """A with (V, V')' = A (V, V') for the homogeneous part of Eq. (3.3)."""
    n = model.n_regimes
    scale = 2.0 / model.sigma**2
    lower_left = -scale[:, None] * (model.Q - np.diag(model.r))
    lower_right = -np.diag(scale * (model.mu - c))
    return np.block([[np.zeros((n, n)), np.eye(n)], [lower_left, lower_right]])


def lambda_minus(model: RegimeModel, c: float) -> np.ndarray:
    """Lambda^- of Eq. (3.4) from the ordered Schur form (also valid for repeated zeros).

    The stable invariant subspace of the companion matrix is spanned by the columns
    of [Z1; Z2] with Z2 = Lambda^- Z1.
    """
    n = model.n_regimes
    _, z, n_stable = schur(companion_matrix(model, c), output="real", sort="lhp")
    if n_stable != n:
        raise ValueError(f"expected a stable subspace of dimension {n}, got {n_stable}")
    z1, z2 = z[:n, :n], z[n:, :n]
    return np.linalg.solve(z1.T, z2.T).T


def value_matrix_exponential(model: RegimeModel, c: float, x: np.ndarray) -> np.ndarray:
    """V(x) = c (I - e^{Lambda^- x}) rho, Eq. (3.5); shape (len(x), N)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    exponentials = expm(x[:, None, None] * lambda_minus(model, c))
    return c * (model.rho - exponentials @ model.rho)


def value_boundary_value_problem(
    model: RegimeModel, c: float, x: np.ndarray, x_max: float, tol: float
) -> np.ndarray:
    """Solve Eq. (3.3) on [0, x_max] with V(0) = 0 and V(x_max) = c rho; shape (len(x), N)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if x.min() < 0 or x.max() > x_max:
        raise ValueError("evaluation points must lie in [0, x_max]")
    n = model.n_regimes
    a = companion_matrix(model, c)
    limit = c * model.rho

    def ode(_: np.ndarray, y: np.ndarray) -> np.ndarray:
        # y holds (V - c rho, V'), which removes the constant particular solution.
        return a @ y

    def ode_jac(t: np.ndarray, _: np.ndarray) -> np.ndarray:
        return np.repeat(a[:, :, None], t.size, axis=2)

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.concatenate([ya[:n] + limit, yb[:n]])

    # Geometric refinement at both ends, where the boundary layers sit.
    half = np.concatenate([[0.0], np.geomspace(1e-3, x_max / 2, 200)])
    mesh = np.unique(np.concatenate([half, x_max - half]))
    guess = np.zeros((2 * n, mesh.size))
    guess[:n] = -limit[:, None] * np.exp(-mesh / 10.0)
    guess[n:] = limit[:, None] * np.exp(-mesh / 10.0) / 10.0
    solution = solve_bvp(
        ode, bc, mesh, guess, fun_jac=ode_jac, tol=tol, bc_tol=tol, max_nodes=200_000
    )
    if not solution.success:
        raise RuntimeError(f"solve_bvp failed: {solution.message}")
    return limit + solution.sol(x)[:n].T


def ode_residual(model: RegimeModel, value: ConstantRateValue, x: np.ndarray) -> np.ndarray:
    """Residual of Eq. (3.3) for a spectral solution at the points ``x``; shape (len(x), N)."""
    v = value.value(x)
    return (
        0.5 * model.sigma**2 * value.derivative(x, 2)
        + (model.mu - value.c) * value.derivative(x, 1)
        + v @ model.Q.T
        - model.r * v
        + value.c
    )
