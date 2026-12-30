"""Finite rate-grid ratcheting problem, Eq. (5.1), solved backwards in the rate (paper Section 8).

For the rate levels c_1 < ... < c_K = c_bar the solver computes the increments
w^k = V^k - V^{k+1} >= 0 from the discrete linear complementarity problem

    min( w^k, A_h^k w^k - f^k ) = 0,   w^k(0) = 0,   w^k(x_right) = 0,

where A_h^k is the exponentially fitted (Il'in, Allen-Southwell) discretisation of
-(L^{c_k} - R) and f^k = L_h^{c_k} V^{k+1} + c_k. The spatial stencil is applied to
the difference from the analytic value V^{c_bar}: the discrete equation of the
highest rate is subtracted from f^k, so V^{c_bar} satisfies it exactly. The same
formulation is used in the authors' application (D'Auria 2026, js/math/solver.js).
Each problem is solved by Howard's policy iteration.

Arrays over surplus nodes have shape (nodes, regimes) with node j at x = j dx.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import exprel

from src import config
from src.constant_rate import ConstantRateValue, spectral_value
from src.model import RegimeModel


def fitted_coefficients(model: RegimeModel, rate: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Left and right neighbour weights of the fitted stencil for every regime.

    With D = sigma^2 / 2, b = mu - rate and z = b dx / D the weights are
    D B(z) / dx^2 and D B(-z) / dx^2, B(z) = z / (e^z - 1). Both are non-negative
    for a drift of either sign, including b = 0.
    """
    diffusion = 0.5 * model.sigma**2
    z = (model.mu - rate) * dx / diffusion
    scale = diffusion / dx**2
    return scale / exprel(z), scale / exprel(-z)


def complementarity_gap(
    w: np.ndarray, source: np.ndarray, left: np.ndarray, right: np.ndarray, model: RegimeModel
) -> np.ndarray:
    """A w - f at the interior nodes; ``w`` includes the two zero boundary nodes."""
    off_diagonal = model.Q - np.diag(np.diag(model.Q))
    diagonal = left + right + model.r + model.exit_rates
    interior = w[1:-1]
    return (
        diagonal * interior
        - left * w[:-2]
        - right * w[2:]
        - interior @ off_diagonal.T
        - source
    )


def solve_policy_system(
    continue_mask: np.ndarray,
    source: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    model: RegimeModel,
) -> np.ndarray:
    """Linear system of one policy: PDE rows where continuing, w = 0 where acting.

    Unknowns are ordered node by node, so the block system has bandwidth N and is
    solved by LAPACK's banded LU. Returns the interior values, shape (nodes, N).
    """
    nodes, n = source.shape
    size = nodes * n
    active = continue_mask.ravel()
    regime = np.tile(np.arange(n), nodes)
    rows = np.arange(size)
    diagonal = (left + right + model.r + model.exit_rates)[regime]
    # Columns of action nodes are dropped (w = 0 there) and action rows keep the PDE diagonal,
    # so the matrix stays diagonally dominant and pivoting cannot leak round-off into w = 0.
    bands = np.zeros((2 * n + 1, size))
    bands[n] = diagonal
    bands[2 * n, : size - n] = np.where(active[n:] & active[:-n], -left[regime[n:]], 0.0)
    bands[0, n:] = np.where(active[:-n] & active[n:], -right[regime[:-n]], 0.0)
    for offset in range(-(n - 1), n):
        if offset == 0:
            continue
        other = regime + offset
        row = rows[(other >= 0) & (other < n)]
        row = row[active[row] & active[row + offset]]
        bands[n - offset, row + offset] = -model.Q[regime[row], regime[row] + offset]
    rhs = np.where(active, source.ravel(), 0.0)
    return solve_banded((n, n), bands, rhs, check_finite=False).reshape(nodes, n)


def policy_iteration(
    continue_mask: np.ndarray,
    source: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    model: RegimeModel,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Howard iteration for min(w, A w - f) = 0 with zero boundary values.

    Returns (w including both boundary nodes, converged continuation mask, iterations).
    """
    nodes, n = source.shape
    w = np.zeros((nodes + 2, n))
    diagonal = left + right + model.r + model.exit_rates
    max_iterations = max(config.POLICY_MIN_ITERATIONS, nodes + 20)
    for iteration in range(1, max_iterations + 1):
        w[1:-1] = solve_policy_system(continue_mask, source, left, right, model)
        gap = complementarity_gap(w, source, left, right, model)
        residual = np.abs(np.minimum(w[1:-1], gap)).max()
        # The PDE branch is divided by its diagonal so that both branches are in value units;
        # unscaled, nodes with a tiny increment cycle between the two actions on fine grids.
        updated = gap / diagonal < w[1:-1] - config.POLICY_SWITCH_TOL
        if np.array_equal(updated, continue_mask) or residual <= config.POLICY_STOP_RESIDUAL:
            return w, continue_mask, iteration
        continue_mask = updated
    raise RuntimeError(f"policy iteration did not converge in {max_iterations} iterations")


@dataclass
class RatchetSolution:
    """Solution of the finite-rate problem on the surplus nodes x_j = j dx, j < n_nodes.

    ``continuation[k, j, i]`` is True where V^k > V^{k+1} (rate level k, regime i).
    The last level k = K-1 is the highest rate, where no action exists.
    ``premium`` is V^k - V^{c_bar}: shape (K, n_nodes, N) with all levels kept,
    otherwise (1, n_nodes, N) holding the lowest rate only. Right of
    ``right_boundary`` every V^k equals V^{c_bar}.
    """

    model: RegimeModel
    rates: np.ndarray
    dx: float
    dc: float
    top: ConstantRateValue
    continuation: np.ndarray
    premium: np.ndarray
    right_boundary: float
    policy_iterations: int
    inherited_levels: int
    max_residual: float
    min_increment: float
    max_boundary_gap: float

    @property
    def x(self) -> np.ndarray:
        """Surplus nodes."""
        return np.arange(self.continuation.shape[1]) * self.dx

    def rate_index(self, rate: float) -> int:
        """Index of the grid rate equal to ``rate``."""
        k = int(np.argmin(np.abs(self.rates - rate)))
        if abs(self.rates[k] - rate) > 1e-9:
            raise ValueError(f"rate {rate} is not a node of the rate grid")
        return k

    def value(self, level: int = 0) -> np.ndarray:
        """V^k at the surplus nodes, shape (n_nodes, N)."""
        if level != 0 and self.premium.shape[0] == 1:
            raise ValueError("only the lowest level was kept; solve with keep_all_values=True")
        return self.top.value(self.x) + self.premium[level]


def _tail_index(top: ConstantRateValue, dx: float, max_index: int) -> int:
    """First node from which (V^c_bar)' <= 1 - margin in every regime, for all larger x."""
    bound = top.slope_upper_bound(np.arange(max_index) * dx)
    admissible = np.all(bound <= 1.0 - config.TAIL_SLOPE_MARGIN, axis=1)
    if not admissible[-1]:
        raise RuntimeError("the slope bound of V^c_bar stays above one inside the surplus budget")
    return max(2, int(np.argmax(admissible)) + 1)


def rate_grid(c_min: float, c_max: float, dc: float) -> np.ndarray:
    """Uniform rate grid c_1 = c_min < ... < c_K = c_max with spacing dc."""
    intervals = int(round((c_max - c_min) / dc))
    if intervals < 1 or abs(intervals * dc - (c_max - c_min)) > 1e-9:
        raise ValueError("dc must divide c_max - c_min")
    return c_min + dc * np.arange(intervals + 1)


def solve_ratchet(
    model: RegimeModel,
    c_min: float,
    c_max: float,
    dx: float,
    dc: float,
    *,
    keep_all_values: bool = False,
    surplus_budget: float = config.SURPLUS_BUDGET,
) -> RatchetSolution:
    """Backward recursion over the rate grid from c_max down to c_min.

    The right boundary of every level is accepted only if the discrete obstacle
    inequality holds at the first omitted node in both regimes; farther to the
    right it follows from the analytic slope bound of V^{c_max}.
    """
    if dx <= 0 or dc <= 0 or not 0 <= c_min < c_max:
        raise ValueError("require dx > 0, dc > 0 and 0 <= c_min < c_max")
    rates = rate_grid(c_min, c_max, dc)
    levels, n = rates.size, model.n_regimes
    budget = int(round(surplus_budget / dx))
    top = spectral_value(model, c_max)
    tail_index = _tail_index(top, dx, budget)
    increments = top.increment(np.arange(budget + 1) * dx, dx)
    cap_left, cap_right = fitted_coefficients(model, c_max, dx)

    premium = np.zeros((budget + 2, n))
    policy = np.zeros((budget + 2, n), dtype=bool)
    continuation = np.zeros((levels, budget + 1, n), dtype=bool)
    continuation[-1] = True
    kept = np.zeros((levels if keep_all_values else 1, budget + 1, n))
    support = previous_horizon = max_horizon = iterations_total = inherited = 0
    max_residual, min_increment, max_boundary_gap = 0.0, 0.0, -np.inf

    for k in range(levels - 2, -1, -1):
        rate = rates[k]
        left, right = fitted_coefficients(model, rate, dx)
        horizon = min(budget, max(3, tail_index, support + 2))
        while True:
            # Source at the nodes 1..horizon; node `horizon` is the first omitted one.
            current = premium[1 : horizon + 1]
            source = (
                left * (premium[:horizon] - current)
                + right * (premium[2 : horizon + 2] - current)
                + current @ model.Q.T
                - model.r * current
                + (right - cap_right) * increments[1 : horizon + 1]
                - (left - cap_left) * increments[:horizon]
                - (c_max - rate)
            )
            interior = source[:-1]
            if np.any(interior > 0):
                start = policy[1:horizon].copy()
                new = max(previous_horizon, 1) - 1
                start[new:] = interior[new:] > 0
                w, mask, iterations = policy_iteration(start, interior, left, right, model)
            else:
                # Waiting cannot help in any regime: the whole level inherits V^{k+1}.
                w = np.zeros((horizon + 1, n))
                mask, iterations = np.zeros((horizon - 1, n), dtype=bool), 0
            iterations_total += iterations
            boundary_gap = float(np.max(source[-1] + left * w[horizon - 1]))
            if horizon >= tail_index and horizon > support and boundary_gap <= 0:
                break
            if horizon == budget:
                raise RuntimeError(f"no admissible right boundary below {surplus_budget} at c={rate}")
            horizon = min(budget, horizon + max(8, int(np.ceil(horizon * config.HORIZON_GROWTH))))

        gap = complementarity_gap(w, interior, left, right, model)
        max_residual = max(max_residual, float(np.abs(np.minimum(w[1:-1], gap)).max()))
        min_increment = min(min_increment, float(w.min()))
        max_boundary_gap = max(max_boundary_gap, boundary_gap)
        inherited += not mask.any()

        policy[:] = False
        policy[1:horizon] = mask
        premium[1:horizon] += w[1:-1]
        nonzero = np.flatnonzero(np.any(premium != 0, axis=1))
        support = int(nonzero[-1]) if nonzero.size else 0
        previous_horizon, max_horizon = horizon, max(max_horizon, horizon)

        contact_tol = max(config.CONTACT_TOL_PER_DC * dc, config.CONTACT_TOL_FLOOR)
        continuation[k, 1:horizon] = w[1:-1] > contact_tol
        if keep_all_values:
            kept[k] = premium[: budget + 1]
    if not keep_all_values:
        kept[0] = premium[: budget + 1]

    nodes = max_horizon + 1
    return RatchetSolution(
        model=model,
        rates=rates,
        dx=dx,
        dc=dc,
        top=top,
        continuation=continuation[:, :nodes].copy(),
        premium=kept[:, :nodes].copy(),
        right_boundary=max_horizon * dx,
        policy_iterations=iterations_total,
        inherited_levels=int(inherited),
        max_residual=max_residual,
        min_increment=min_increment,
        max_boundary_gap=max_boundary_gap,
    )
