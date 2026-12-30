"""Dyadic rate grids: monotone uniform convergence and surplus regularity (Propositions 7.1, 7.2).

Run from the repository root: ``python -m exp.exp5``.
"""

import numpy as np

from exp.exp2 import figure_8_1_model
from src import config
from src.dyadic import dyadic_study
from src.plotting import plot_dyadic_convergence
from src.report import results_path, save_metrics, save_table


def increment_orders(rows: list[dict]) -> list[float]:
    """log2 ratios of successive sup |V_{n+1} - V_n|, which need no reference value.

    Only increments between consecutive levels are used; the last row is compared with
    the reference level and is left out.
    """
    increments = [
        row["sup_next_minus_this"]
        for row, following in zip(rows, rows[1:])
        if following["n"] == row["n"] + 1
    ]
    return [float(np.log2(a / b)) for a, b in zip(increments, increments[1:])]


def checks(rows: list[dict], constants: dict[str, float]) -> dict:
    """Whether each claim of Propositions 7.1 and 7.2 holds on the computed levels."""
    tol = config.EXP5_MONOTONE_TOL
    kappas = [row["kappa"] for row in rows] + [constants["reference_kappa"]]
    slope_errors = [row["sup_slope_error"] for row in rows]
    jumps = [row["slope_jump_between_adjacent_rates"] for row in rows]
    orders = increment_orders(rows)
    return {
        "monotone_in_n": bool(min(row["min_next_minus_this"] for row in rows) >= -tol),
        "below_reference_value": bool(min(row["min_error"] for row in rows) >= -tol),
        "error_below_bound_appendix_A": bool(
            all(row["sup_error"] <= row["bound_appendix_A"] for row in rows)
        ),
        "error_below_bound_estimated_L": bool(
            all(row["sup_error"] <= row["bound_estimated_L"] for row in rows)
        ),
        "error_decreasing": bool(np.all(np.diff([row["sup_error"] for row in rows]) < 0)),
        "largest_error_over_delta": max(row["sup_error"] / row["delta_n"] for row in rows),
        "increment_orders": orders,
        "kappa_min": min(kappas),
        "kappa_max": max(kappas),
        "slope_error_decreasing": bool(np.all(np.diff(slope_errors) < 0)),
        "slope_error_below_prop72_bound": bool(
            all(row["sup_slope_error"] <= row["bound_slope_prop72"] for row in rows)
        ),
        "slope_jump_between_adjacent_rates_first": jumps[0],
        "slope_jump_between_adjacent_rates_last": jumps[-1],
    }


def run(
    levels: tuple[int, ...] = config.EXP5_LEVELS,
    reference_level: int = config.EXP5_REFERENCE_LEVEL,
    dx: float = config.EXP5_DX,
) -> dict:
    """Solve on every dyadic grid and evaluate the claims."""
    rows, constants = dyadic_study(
        figure_8_1_model(),
        config.EXP2_C_MIN,
        config.EXP2_C_MAX,
        levels,
        reference_level,
        dx,
        config.EXP5_X_MAX,
    )
    metrics = {
        "dx": dx,
        "reference_level": reference_level,
        "x_max": config.EXP5_X_MAX,
        "constants": constants,
        "checks": checks(rows, constants),
    }
    return {"table": rows, "metrics": metrics}


def main() -> None:
    """Run the experiment and write its files to results/."""
    output = run()
    save_table(output["table"], "exp5_convergence")
    save_metrics(output["metrics"], "exp5_metrics")
    plot_dyadic_convergence(output["table"], results_path("exp5_convergence.png"))
    for row in output["table"]:
        print(
            f"n={row['n']} delta={row['delta_n']:.4f} err={row['sup_error']:.6g} "
            f"slope_err={row['sup_slope_error']:.6g} kappa={row['kappa']:.6g}"
        )
    print(output["metrics"]["constants"])
    print(output["metrics"]["checks"])


if __name__ == "__main__":
    main()
