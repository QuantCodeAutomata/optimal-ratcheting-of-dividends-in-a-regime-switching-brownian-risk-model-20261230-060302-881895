"""Dyadic rate grids and their limit (paper Propositions 2.4, 7.1, 7.2 and Appendix A)."""

from dataclasses import dataclass

import numpy as np

from src import config
from src.model import RegimeModel
from src.ratchet import RatchetSolution, solve_ratchet


def lipschitz_constants(model: RegimeModel, c_max: float) -> dict[str, float]:
    """Constants of Appendix A: beta of (A.1), L^x = c_bar beta / r, L^c = L^x / (e r).

    beta is taken at the infimum of the admissible values of (A.1), the largest
    positive root of sigma_i^2 beta^2 / 2 - mu_i beta - r = 0 over the regimes.
    """
    r_low = float(model.r.min())
    roots = (model.mu + np.sqrt(model.mu**2 + 2.0 * model.sigma**2 * r_low)) / model.sigma**2
    beta = float(roots.max())
    l_x = c_max / r_low * beta
    l_c = l_x / (np.e * r_low)
    return {"beta": beta, "L_x": l_x, "L_c": float(l_c), "L": float(max(l_x, l_c))}


@dataclass(frozen=True)
class GridValues:
    """V^{S_n} - V^{c_bar} on a common surplus window, shape (levels, nodes, regimes)."""

    n: int
    delta: float
    rates: np.ndarray
    premium: np.ndarray
    right_boundary: float
    max_residual: float


def solve_dyadic(
    model: RegimeModel, c_min: float, c_max: float, n: int, dx: float, x_max: float
) -> tuple[GridValues, RatchetSolution]:
    """Solve the finite-rate problem on S_n and place it on the nodes of [0, x_max]."""
    delta = (c_max - c_min) / 2**n
    solution = solve_ratchet(model, c_min, c_max, dx, delta, keep_all_values=True)
    nodes = int(round(x_max / dx)) + 1
    premium = np.zeros((solution.rates.size, nodes, model.n_regimes))
    kept = min(nodes, solution.premium.shape[1])
    if solution.premium.shape[1] > nodes and np.any(solution.premium[:, nodes:] != 0):
        raise ValueError("x_max cuts off surplus levels where the grid value exceeds V^c_bar")
    premium[:, :kept] = solution.premium[:, :kept]
    values = GridValues(
        n=n,
        delta=delta,
        rates=solution.rates,
        premium=premium,
        right_boundary=solution.right_boundary,
        max_residual=solution.max_residual,
    )
    return values, solution


def upper_rate_index(grid_rates: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Index of pi_n(c) = min{d in S_n : d >= c} for every c in ``rates``."""
    if rates.max() > grid_rates[-1] + 1e-9 or rates.min() < grid_rates[0] - 1e-9:
        raise ValueError("rates must lie inside the grid range")
    return np.searchsorted(grid_rates, rates - 1e-9)


def sup_difference(
    finer: GridValues, coarser: GridValues, block: int = 64
) -> tuple[float, float, float, float]:
    """Compare tilde V of two nested grids over all c of the finer grid.

    Returns (max difference, min difference) of finer - coarser and the sup norms of
    the difference of the surplus forward differences and of its value (same as the
    first two entries in absolute value). The analytic top-rate value cancels.
    """
    index = upper_rate_index(coarser.rates, finer.rates)
    high, low, slope = -np.inf, np.inf, 0.0
    dx_nodes = finer.premium.shape[1] - 1
    for start in range(0, finer.rates.size, block):
        rows = slice(start, start + block)
        gap = finer.premium[rows] - coarser.premium[index[rows]]
        high, low = max(high, float(gap.max())), min(low, float(gap.min()))
        slope = max(slope, float(np.abs(np.diff(gap, axis=1)).max()))
    return high, low, slope, float(dx_nodes)


def surplus_derivative_bounds(
    values: GridValues, solution: RatchetSolution, dx: float, block: int = 64
) -> dict[str, float]:
    """kappa = max |second difference|, extreme slopes and the jump of the slope in c."""
    nodes = values.premium.shape[1]
    x = np.arange(nodes - 1) * dx
    top_slope = solution.top.increment(x, dx) / dx
    second_top = np.diff(top_slope, axis=0) / dx
    kappa, slope_min, slope_max, rate_jump = 0.0, np.inf, -np.inf, 0.0
    previous = None
    for start in range(0, values.rates.size, block):
        premium_slope = np.diff(values.premium[start : start + block], axis=1) / dx
        slope = premium_slope + top_slope
        second = np.diff(premium_slope, axis=1) / dx + second_top
        kappa = max(kappa, float(np.abs(second).max()))
        slope_min, slope_max = min(slope_min, float(slope.min())), max(slope_max, float(slope.max()))
        if previous is not None:
            rate_jump = max(rate_jump, float(np.abs(premium_slope[0] - previous).max()))
        if premium_slope.shape[0] > 1:
            rate_jump = max(rate_jump, float(np.abs(np.diff(premium_slope, axis=0)).max()))
        previous = premium_slope[-1]
    return {
        "kappa": kappa,
        "slope_min": slope_min,
        "slope_max": slope_max,
        "slope_jump_between_adjacent_rates": rate_jump,
    }


def rate_lipschitz_estimate(values: GridValues, block: int = 64) -> float:
    """max |V(x, i, c') - V(x, i, c)| / (c' - c) over adjacent rates of the grid."""
    best = 0.0
    for start in range(0, values.rates.size - 1, block):
        rows = values.premium[start : start + block + 1]
        best = max(best, float(np.abs(np.diff(rows, axis=0)).max()))
    return best / values.delta


def dyadic_study(
    model: RegimeModel,
    c_min: float,
    c_max: float,
    levels: tuple[int, ...],
    reference_level: int,
    dx: float,
    x_max: float = config.EXP5_X_MAX,
) -> tuple[list[dict], dict[str, float]]:
    """One row per dyadic level n and the constants used in the bounds.

    The continuous-rate value is replaced by the grid value at ``reference_level``.
    """
    levels = tuple(sorted(levels))
    if not levels or levels[0] < 1 or reference_level <= levels[-1]:
        raise ValueError("levels must be positive and below the reference level")
    reference, solution = solve_dyadic(model, c_min, c_max, reference_level, dx, x_max)
    constants = lipschitz_constants(model, c_max)
    constants["L_estimate"] = rate_lipschitz_estimate(reference)
    constants.update(
        {f"reference_{k}": v for k, v in surplus_derivative_bounds(reference, solution, dx).items()}
    )
    r_low = float(model.r.min())

    rows: list[dict] = []
    previous: GridValues | None = None
    for n in levels + (None,):
        values = reference if n is None else solve_dyadic(model, c_min, c_max, n, dx, x_max)[0]
        if previous is not None:
            high, low, slope, _ = sup_difference(values, previous)
            rows[-1].update(
                {
                    "min_next_minus_this": low,
                    "sup_next_minus_this": high,
                    "sup_slope_next_minus_this": slope / dx,
                }
            )
        if n is None:
            break
        high, low, slope, _ = sup_difference(reference, values)
        bounds = surplus_derivative_bounds(values, solution, dx)
        rows.append(
            {
                "n": n,
                "delta_n": values.delta,
                "sup_error": high,
                "min_error": low,
                "bound_appendix_A": (constants["L_c"] + 1.0 / r_low) * values.delta,
                "bound_estimated_L": (constants["L_estimate"] + 1.0 / r_low) * values.delta,
                "sup_slope_error": slope / dx,
                **bounds,
                "right_boundary": values.right_boundary,
                "max_complementarity_residual": values.max_residual,
            }
        )
        rows[-1]["bound_slope_prop72"] = 2.0 * np.sqrt(
            max(bounds["kappa"], constants["reference_kappa"])
            * (constants["L_estimate"] + 1.0 / r_low)
            * values.delta
        )
        previous = values
    for row, following in zip(rows, rows[1:]):
        row["observed_order"] = float(np.log2(row["sup_error"] / following["sup_error"]))
    return rows, constants
