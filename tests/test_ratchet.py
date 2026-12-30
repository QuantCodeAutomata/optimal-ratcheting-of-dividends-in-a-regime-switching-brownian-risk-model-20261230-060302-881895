"""Finite-rate obstacle problem: stencil, policy iteration and backward recursion (Eq. (5.1))."""

import numpy as np
import pytest

from src.constant_rate import spectral_value
from src.model import make_model, two_regime_model
from src.ratchet import (
    complementarity_gap,
    fitted_coefficients,
    policy_iteration,
    rate_grid,
    solve_policy_system,
    solve_ratchet,
)


@pytest.fixture(scope="module")
def model():
    return two_regime_model((11.0, 38.0), (4.0, 1.5), (0.04, 0.04), 0.30, 0.023)


@pytest.fixture(scope="module")
def small_model():
    return two_regime_model((1.0, 2.0), (1.0, 0.8), (0.1, 0.1), 0.4, 0.2)


def test_fitted_stencil_is_nonnegative_and_exact_for_exponentials(model):
    dx = 0.1
    for rate in (0.0, 11.0, 20.0, 38.0, 60.0):
        left, right = fitted_coefficients(model, rate, dx)
        assert np.all(left >= 0) and np.all(right >= 0)
        diffusion, drift = 0.5 * model.sigma**2, model.mu - rate
        theta = -drift / diffusion  # D u'' + b u' = 0 for u = exp(theta x)
        applied = left * np.expm1(-theta * dx) + right * np.expm1(theta * dx)
        np.testing.assert_allclose(applied / (left + right), 0.0, atol=1e-10)


def test_fitted_stencil_without_drift_is_the_central_difference(model):
    left, right = fitted_coefficients(model, 11.0, 0.05)
    assert left[0] == pytest.approx(8.0 / 0.05**2)
    assert right[0] == pytest.approx(left[0])


def test_policy_system_matches_dense_solve(small_model):
    rng = np.random.default_rng(0)
    nodes, n = 12, 2
    mask = rng.random((nodes, n)) < 0.7
    source = rng.standard_normal((nodes, n))
    left, right = fitted_coefficients(small_model, 0.5, 0.2)
    operator = np.column_stack(
        [
            complementarity_gap(
                np.pad(unit.reshape(nodes, n), ((1, 1), (0, 0))), 0.0 * source, left, right,
                small_model,
            ).ravel()
            for unit in np.eye(nodes * n)
        ]
    )
    matrix = np.where(mask.ravel()[:, None], operator, np.eye(nodes * n))
    expected = np.linalg.solve(matrix, np.where(mask, source, 0.0).ravel()).reshape(nodes, n)
    solved = solve_policy_system(mask, source, left, right, small_model)
    np.testing.assert_allclose(solved, expected, atol=1e-12)


def test_policy_iteration_matches_projected_gauss_seidel(small_model):
    nodes, n = 25, 2
    source = np.outer(np.linspace(2.0, -3.0, nodes), [1.0, 0.6])
    left, right = fitted_coefficients(small_model, 0.5, 0.25)
    w, _, _ = policy_iteration(np.zeros((nodes, n), dtype=bool), source, left, right, small_model)

    reference = np.zeros((nodes + 2, n))
    q = small_model.Q - np.diag(np.diag(small_model.Q))
    diagonal = left + right + small_model.r + small_model.exit_rates
    for _ in range(4000):
        for j in range(1, nodes + 1):
            for i in range(n):
                rhs = source[j - 1, i] + left[i] * reference[j - 1, i]
                rhs += right[i] * reference[j + 1, i] + q[i] @ reference[j]
                reference[j, i] = max(0.0, rhs / diagonal[i])
    np.testing.assert_allclose(w, reference, atol=1e-9)
    assert np.any(w > 0) and np.any(w[1:-1] == 0)


def test_rate_grid_endpoints_and_validation():
    grid = rate_grid(11.5, 20.0, 0.025)
    assert grid.size == 341 and grid[0] == 11.5 and grid[-1] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        rate_grid(11.5, 20.0, 0.4)


@pytest.fixture(scope="module")
def coarse(model):
    return solve_ratchet(model, 11.5, 20.0, 0.05, 0.5, keep_all_values=True)


def test_ratchet_values_respect_obstacle_and_boundaries(coarse):
    premium = coarse.premium
    assert np.all(premium[-1] == 0.0)
    assert np.all(np.diff(premium, axis=0) <= 1e-12)  # V^k >= V^{k+1}
    assert np.all(premium[:, 0] == 0.0)  # ruin
    assert np.all(premium[:, -1] == 0.0)  # immediate increase far to the right
    assert coarse.max_residual < 1e-9
    assert coarse.right_boundary <= 126.45 + coarse.dx  # first node of this spacing
    assert coarse.max_boundary_gap <= 0.0
    assert np.all(np.diff(coarse.value(0), axis=0) >= -1e-9)


def test_ratchet_value_is_at_least_every_constant_rate_value(coarse, model):
    for rate in (11.5, 15.5, 20.0):
        constant = spectral_value(model, rate).value(coarse.x)
        level = coarse.rate_index(rate)
        # the upwind error of the coarse grid is of order dx times the top value
        assert np.all(coarse.value(level) >= constant - 1.0)


def test_lowest_level_does_not_depend_on_what_is_kept(model, coarse):
    lean = solve_ratchet(model, 11.5, 20.0, 0.05, 0.5)
    np.testing.assert_array_equal(lean.premium[0], coarse.premium[0])
    with pytest.raises(ValueError):
        lean.value(1)


def test_right_boundary_is_not_binding(model, coarse):
    """Solving one level on a much longer domain leaves the value unchanged."""
    one_level = solve_ratchet(model, 19.5, 20.0, 0.05, 0.5)
    left, right = fitted_coefficients(model, 19.5, 0.05)
    cap_left, cap_right = fitted_coefficients(model, 20.0, 0.05)
    nodes = 4000
    top = spectral_value(model, 20.0)
    increments = top.increment(np.arange(nodes + 1) * 0.05, 0.05)
    source = (right - cap_right) * increments[1:] - (left - cap_left) * increments[:-1] - 0.5
    w, _, _ = policy_iteration(source > 0, source, left, right, model)
    size = one_level.premium.shape[1]
    np.testing.assert_allclose(w[:size], one_level.premium[0], atol=1e-8)
    assert np.all(w[size:] == 0.0)


def test_single_regime_has_one_threshold_per_rate():
    model = make_model((4.0,), (2.0,), (0.1,), np.zeros((1, 1)))
    solution = solve_ratchet(model, 1.0, 3.0, 0.05, 0.25)
    for mask in solution.continuation[:-1, 1:, 0]:
        assert np.all(np.diff(mask.astype(int)) <= 0)


def test_invalid_grid_arguments(model):
    with pytest.raises(ValueError):
        solve_ratchet(model, 11.5, 20.0, 0.0, 0.5)
    with pytest.raises(ValueError):
        solve_ratchet(model, 20.0, 11.5, 0.05, 0.5)
    with pytest.raises(RuntimeError):
        solve_ratchet(model, 11.5, 20.0, 0.05, 0.5, surplus_budget=20.0)
