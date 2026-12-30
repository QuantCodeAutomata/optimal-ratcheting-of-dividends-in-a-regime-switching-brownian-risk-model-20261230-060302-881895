"""Model validation and the constant-rate value function (Sections 2 and 3)."""

import numpy as np
import pytest

from src.constant_rate import (
    characteristic_roots,
    killed_exponent,
    lambda_minus,
    spectral_value,
    value_boundary_value_problem,
    value_matrix_exponential,
)
from src.model import make_model, two_regime_model

X = np.linspace(0.0, 30.0, 121)


@pytest.fixture(scope="module")
def two_regimes():
    return two_regime_model((11.0, 38.0), (4.0, 1.5), (0.04, 0.04), 0.30, 0.023)


@pytest.fixture(scope="module")
def three_regimes():
    q = np.array([[-0.5, 0.3, 0.2], [0.1, -0.4, 0.3], [0.2, 0.2, -0.4]])
    return make_model((2.0, 3.0, 1.0), (1.0, 2.0, 1.5), (0.05, 0.08, 0.1), q)


def test_single_regime_matches_closed_form():
    mu, sigma, r, c = 2.0, 1.5, 0.1, 0.7
    model = make_model((mu,), (sigma,), (r,), np.zeros((1, 1)))
    theta = (-(mu - c) - np.sqrt((mu - c) ** 2 + 2 * sigma**2 * r)) / sigma**2
    expected = c / r * (1 - np.exp(theta * X))
    np.testing.assert_allclose(spectral_value(model, c).value(X)[:, 0], expected, rtol=1e-12)
    assert lambda_minus(model, c)[0, 0] == pytest.approx(theta)


@pytest.mark.parametrize("name, c", [("two_regimes", 20.0), ("three_regimes", 1.2)])
def test_three_solution_routes_agree(request, name, c):
    model = request.getfixturevalue(name)
    spectral = spectral_value(model, c).value(X)
    np.testing.assert_allclose(value_matrix_exponential(model, c, X), spectral, atol=1e-8)
    boundary_value = value_boundary_value_problem(model, c, X, 400.0, 1e-9)
    np.testing.assert_allclose(boundary_value, spectral, atol=1e-6)


def test_boundary_values_monotonicity_and_limit(two_regimes):
    value = spectral_value(two_regimes, 20.0)
    on_grid = value.value(X)
    assert np.all(on_grid[0] == 0.0)
    assert np.all(np.diff(on_grid, axis=0) >= 0)
    np.testing.assert_allclose(two_regimes.rho, 1 / 0.04)
    np.testing.assert_allclose(value.value(np.array([2000.0]))[0], 500.0, rtol=1e-10)
    assert np.all(value.derivative(np.array([2000.0])) < 1e-8)


def test_slope_bound_dominates_the_slope_to_the_right(two_regimes):
    value = spectral_value(two_regimes, 20.0)
    start = np.array([0.5, 5.0, 50.0])
    bound = value.slope_upper_bound(start)
    for x0, limit in zip(start, bound):
        slopes = value.derivative(np.linspace(x0, x0 + 200.0, 2001))
        assert np.all(slopes <= limit * (1 + 1e-12))


def test_increment_matches_difference_of_values(two_regimes):
    value = spectral_value(two_regimes, 20.0)
    np.testing.assert_allclose(
        value.increment(X, 0.1), value.value(X + 0.1) - value.value(X), atol=1e-9
    )


@pytest.mark.parametrize("c", [11.0, 20.0, 38.0])
def test_zeros_split_by_sign_and_annihilate_determinant(two_regimes, c):
    roots = characteristic_roots(two_regimes, c)
    assert np.sum(roots.real < 0) == 2 and np.sum(roots.real > 0) == 2
    for root in roots:
        matrix = killed_exponent(two_regimes, c, root)
        singular = np.linalg.svd(matrix, compute_uv=False)
        assert singular[-1] < 1e-9 * singular[0]
    eigenvalues = np.sort(np.linalg.eigvals(lambda_minus(two_regimes, c)).real)
    np.testing.assert_allclose(eigenvalues, np.sort(roots.real[roots.real < 0]), rtol=1e-9)


def test_zero_rate_pays_nothing(two_regimes):
    assert np.all(value_matrix_exponential(two_regimes, 0.0, X) == 0.0)


@pytest.mark.parametrize(
    "arguments",
    [
        ((1.0, 2.0), (1.0, 0.0), (0.1, 0.1), [[-1, 1], [1, -1]]),
        ((1.0, 2.0), (1.0, 1.0), (0.1, -0.1), [[-1, 1], [1, -1]]),
        ((1.0, 2.0), (1.0, 1.0), (0.1, 0.1), [[-1, 2], [1, -1]]),
        ((1.0, 2.0), (1.0, 1.0), (0.1, 0.1), [[0, 0], [1, -1]]),
    ],
)
def test_invalid_models_are_rejected(arguments):
    with pytest.raises(ValueError):
        make_model(*arguments[:3], np.array(arguments[3], dtype=float))
