"""Band structure, curvature and region geometry of finite-rate solutions (paper Section 8).

Regimes are 0-based in the code: index 0 is the paper's Regime 1.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, generate_binary_structure, label

from src import config
from src.ratchet import RatchetSolution


def continuation_bands(
    mask: np.ndarray, dx: float, min_nodes: int = config.MIN_BAND_NODES
) -> list[tuple[float, float]]:
    """Runs of continuation nodes as (first node, last node) in surplus units.

    Runs shorter than ``min_nodes`` are dropped, as in the authors' application.
    """
    flags = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    starts = np.flatnonzero(flags[1:] & ~flags[:-1])
    ends = np.flatnonzero(~flags[1:] & flags[:-1]) - 1
    return [
        (float(a * dx), float(b * dx))
        for a, b in zip(starts, ends)
        if b - a + 1 >= min_nodes
    ]


def bands_at_rate(solution: RatchetSolution, rate: float, regime: int) -> list[tuple[float, float]]:
    """Continuation bands of ``regime`` at a grid rate below the maximum rate."""
    level = solution.rate_index(rate)
    if level == solution.rates.size - 1:
        raise ValueError("at the maximum rate there is no action region")
    return continuation_bands(solution.continuation[level, :, regime], solution.dx)


def policy_pattern(bands: list[tuple[float, float]], dx: float) -> str:
    """Sequence of 'C' (continuation) and 'A' (action) intervals as surplus increases."""
    if not bands:
        return "A"
    pattern = [] if bands[0][0] <= 1.5 * dx else ["A"]
    for _ in bands:
        pattern += ["C", "A"]
    return "-".join(pattern)


def switching_node(
    solution: RatchetSolution, rate: float, regime: int, near: float
) -> int:
    """Last continuation node of the band whose right end is closest to ``near``."""
    bands = bands_at_rate(solution, rate, regime)
    if not bands:
        raise ValueError(f"no continuation band at c={rate}")
    right_end = min((b for _, b in bands), key=lambda b: abs(b - near))
    return int(round(right_end / solution.dx))


def second_difference(
    solution: RatchetSolution, level: int, regime: int, nodes: np.ndarray
) -> np.ndarray:
    """Centred second difference of V^level at interior nodes.

    The increments of the analytic top-rate value are evaluated in closed form, which
    avoids cancellation in V(x+dx) - 2 V(x) + V(x-dx).
    """
    nodes = np.atleast_1d(np.asarray(nodes, dtype=int))
    premium = solution.premium[level, :, regime]
    if level != 0 and solution.premium.shape[0] == 1:
        raise ValueError("only the lowest level was kept; solve with keep_all_values=True")
    if nodes.min() < 1 or nodes.max() > premium.size - 2:
        raise ValueError("second differences need one node on either side")
    dx = solution.dx
    top = (
        solution.top.increment(nodes * dx, dx) - solution.top.increment((nodes - 1) * dx, dx)
    )[:, regime]
    own = premium[nodes + 1] - 2.0 * premium[nodes] + premium[nodes - 1]
    return (top + own) / dx**2


@dataclass(frozen=True)
class CurvatureJump:
    """One-sided curvature estimates at a switching boundary."""

    boundary: float
    continuation_side: float
    action_side: float

    @property
    def difference(self) -> float:
        """Continuation-side minus action-side curvature."""
        return self.continuation_side - self.action_side


def curvature_jump(
    solution: RatchetSolution,
    rate: float,
    regime: int,
    near: float,
    offset_cells: float = config.EXP3_SAMPLE_OFFSET_CELLS,
) -> CurvatureJump:
    """Table 8.1 estimates: boundary midpoint and second differences at offset_cells * dx.

    The boundary is the midpoint of the last continuation node and the first action
    node. Both stencils must stay on their own side of it.
    """
    last = switching_node(solution, rate, regime, near)
    boundary_cells = last + 0.5
    left = int(round(boundary_cells - offset_cells))
    right = int(round(boundary_cells + offset_cells))
    level = solution.rate_index(rate)
    mask = solution.continuation[level, :, regime]
    if not (mask[left - 1 : left + 2].all() and not mask[right - 1 : right + 2].any()):
        raise ValueError("a second-difference stencil crosses a switching boundary")
    cont, act = second_difference(solution, level, regime, np.array([left, right]))
    return CurvatureJump(float(boundary_cells * solution.dx), float(cont), float(act))


def curvature_profile(
    solution: RatchetSolution,
    rate: float,
    regime: int,
    boundary: float,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Second differences on [x_min, x_max], omitting stencils that cross ``boundary``."""
    dx = solution.dx
    nodes = np.arange(int(np.ceil(x_min / dx - 1e-9)), int(np.floor(x_max / dx + 1e-9)) + 1)
    crosses = ((nodes - 1) * dx < boundary) & ((nodes + 1) * dx > boundary)
    nodes = nodes[~crosses]
    level = solution.rate_index(rate)
    return nodes * dx, second_difference(solution, level, regime, nodes)


def identity_right_side(solution: RatchetSolution, boundary: float) -> dict[str, float]:
    """Right side of Eq. (8.1) at ``boundary`` for the two-regime problem.

    c_1 is the lowest grid rate and Regime 2 the regime with the examined boundary.
    V_2^{c_bar}' is analytic; V_1^1 - V_1^{c_bar} is linearly interpolated between nodes.
    """
    model = solution.model
    if model.n_regimes != 2:
        raise ValueError("Eq. (8.1) is stated for two regimes")
    c_min, c_max = float(solution.rates[0]), float(solution.rates[-1])
    slope = float(solution.top.derivative(boundary)[0, 1])
    gap = float(np.interp(boundary, solution.x, solution.premium[0, :, 0]))
    right_side = (c_max - c_min) * (1.0 - slope) - model.Q[1, 0] * gap
    return {
        "top_slope_regime2": slope,
        "value_gap_regime1": gap,
        "right_side": float(right_side),
        "right_side_over_half_sigma2": float(right_side / (0.5 * model.sigma[1] ** 2)),
    }


def joint_components(solution: RatchetSolution, regime: int) -> tuple[np.ndarray, list[dict]]:
    """Connected components of the continuation region in the (c, x) grid.

    The maximum rate is excluded (no action exists there). Cells are 8-connected, so
    two regions touching at a corner count as one. A component is ``enclosed`` when it
    touches neither the ruin side, the right boundary, nor the lowest or highest
    examined rate, i.e. all its neighbours are action cells.
    """
    mask = solution.continuation[:-1, :, regime]
    labels, count = label(mask, structure=generate_binary_structure(2, 2))
    components = []
    for index, (rows, cols) in enumerate(find_objects(labels, count), start=1):
        touches = {
            "touches_ruin": cols.start <= 1,
            "touches_right_boundary": cols.stop >= mask.shape[1],
            "touches_lowest_rate": rows.start == 0,
            "touches_highest_rate": rows.stop == mask.shape[0],
        }
        components.append(
            {
                "label": index,
                "cells": int(np.count_nonzero(labels[rows, cols] == index)),
                "x_min": float(cols.start * solution.dx),
                "x_max": float((cols.stop - 1) * solution.dx),
                "c_min": float(solution.rates[rows.start]),
                "c_max": float(solution.rates[rows.stop - 1]),
                **touches,
                "enclosed": not any(touches.values()),
            }
        )
    components.sort(key=lambda item: -item["cells"])
    return labels, components


def rate_interval_at(solution: RatchetSolution, x: float, regime: int) -> list[tuple[float, float]]:
    """Intervals of rates (below the maximum) that continue at surplus ``x``."""
    node = int(round(x / solution.dx))
    if node >= solution.continuation.shape[1]:
        return []
    mask = solution.continuation[:-1, node, regime]
    return [
        (float(solution.rates[int(round(a))]), float(solution.rates[int(round(b))]))
        for a, b in continuation_bands(mask, 1.0, min_nodes=1)
    ]


def region_summary(solution: RatchetSolution) -> dict[str, float]:
    """Solver diagnostics reported by every experiment."""
    return {
        "right_boundary": solution.right_boundary,
        "policy_iterations": solution.policy_iterations,
        "levels_inherited": solution.inherited_levels,
        "max_complementarity_residual": solution.max_residual,
        "min_value_increment": solution.min_increment,
        "max_first_omitted_node_gap": solution.max_boundary_gap,
    }
