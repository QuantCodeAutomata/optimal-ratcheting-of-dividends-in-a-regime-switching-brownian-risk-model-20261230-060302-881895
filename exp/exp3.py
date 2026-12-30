"""Second-derivative mismatch at a switching boundary (Figure 8.2, Table 8.1, Eq. (8.1)).

Run from the repository root: ``python -m exp.exp3``.
"""

import numpy as np

from exp.exp2 import figure_8_1_model
from src import config
from src.diagnostics import (
    curvature_jump,
    curvature_profile,
    identity_right_side,
    region_summary,
    second_difference,
)
from src.plotting import plot_curvature
from src.ratchet import RatchetSolution, solve_ratchet
from src.report import results_path, save_metrics, save_table, verdict

ROUNDING = 5e-6  # half a unit of the fifth decimal printed in Table 8.1


def table_row(solution: RatchetSolution, paper: tuple[float, float, float] | None) -> dict:
    """One row of Table 8.1 plus the right side of Eq. (8.1) at this grid's boundary."""
    jump = curvature_jump(
        solution, config.EXP3_RATE, config.EXP3_REGIME - 1, config.EXP3_BOUNDARY_GUESS
    )
    identity = identity_right_side(solution, jump.boundary)
    row = {
        "dx": solution.dx,
        "dc": solution.dc,
        "boundary": jump.boundary,
        "curvature_continuation": jump.continuation_side,
        "curvature_action": jump.action_side,
        "curvature_difference": jump.difference,
        "identity_right_side_over_half_sigma2": identity["right_side_over_half_sigma2"],
        **region_summary(solution),
    }
    if paper is not None:
        names = ("boundary", "curvature_continuation", "curvature_action")
        for name, value in zip(names, paper):
            row[f"{name}_paper"] = value
            row[f"{name}_verdict"] = verdict(row[name], value, ROUNDING)
    return row


def figure_points(solution: RatchetSolution) -> list[dict]:
    """Second differences at the surplus points read from the curves of Figure 8.2."""
    level = solution.rate_index(config.EXP3_RATE)
    rows = []
    for x, paper in config.EXP3_PAPER_FIGURE_POINTS:
        node = int(round(x / solution.dx))
        value = float(second_difference(solution, level, config.EXP3_REGIME - 1, [node])[0])
        rows.append(
            {"x": x, "curvature": value, "paper": paper, "verdict": verdict(value, paper, 1e-5)}
        )
    return rows


def identity_check(solution: RatchetSolution, row: dict) -> dict:
    """Both sides of Eq. (8.1), divided by sigma_2^2 / 2, at the boundary of ``row``."""
    identity = identity_right_side(solution, row["boundary"])
    right = identity["right_side_over_half_sigma2"]
    return {
        "dx": solution.dx,
        "dc": solution.dc,
        "boundary": row["boundary"],
        **identity,
        "curvature_difference": row["curvature_difference"],
        "relative_gap_left_vs_right": abs(row["curvature_difference"] - right) / abs(right),
        "paper_value": config.EXP3_PAPER_IDENTITY,
        "verdict": verdict(right, config.EXP3_PAPER_IDENTITY, ROUNDING),
    }


def run(grids: tuple[tuple[float, float], ...] = config.EXP3_GRIDS) -> dict:
    """Solve every (dx, dc) pair; Figure 8.2 uses the first grid and Eq. (8.1) the last."""
    model = figure_8_1_model()
    paper_rows = list(
        zip(
            config.EXP3_PAPER_BOUNDARY,
            config.EXP3_PAPER_CURV_CONT,
            config.EXP3_PAPER_CURV_ACT,
        )
    )
    table, figure = [], None
    for dx, dc in grids:
        solution = solve_ratchet(model, config.EXP2_C_MIN, config.EXP2_C_MAX, dx, dc)
        paper = (
            paper_rows[config.EXP3_GRIDS.index((dx, dc))] if (dx, dc) in config.EXP3_GRIDS else None
        )
        table.append(table_row(solution, paper))
        if figure is None:
            boundary = table[0]["boundary"]
            x, values = curvature_profile(
                solution,
                config.EXP3_RATE,
                config.EXP3_REGIME - 1,
                boundary,
                *config.EXP3_FIGURE_X_RANGE,
            )
            offset = config.EXP3_SAMPLE_OFFSET_CELLS * dx
            figure = {
                "x": x,
                "values": values,
                "boundary": boundary,
                "marks": (
                    (boundary - offset, table[0]["curvature_continuation"]),
                    (boundary + offset, table[0]["curvature_action"]),
                ),
                "points": figure_points(solution),
            }
    identity = identity_check(solution, table[-1])
    differences = np.array([row["curvature_difference"] for row in table])
    metrics = {
        "identity_8_1": identity,
        "curvature_difference_min": float(differences.min()),
        "curvature_difference_max": float(differences.max()),
        "curvature_difference_paper": config.EXP3_PAPER_CURV_GAP,
        "max_complementarity_residual": max(row["max_complementarity_residual"] for row in table),
        "largest_right_boundary": max(row["right_boundary"] for row in table),
    }
    return {"table": table, "figure": figure, "metrics": metrics}


def main() -> None:
    """Run the experiment and write its files to results/."""
    output = run()
    figure = output["figure"]
    save_table(output["table"], "exp3_table_8_1")
    save_table(figure["points"], "exp3_figure_8_2_points")
    save_metrics(output["metrics"], "exp3_metrics")
    plot_curvature(
        figure["x"],
        figure["values"],
        figure["boundary"],
        figure["marks"],
        "Second differences of $V_2(x, 11.5)$ across the switching boundary",
        results_path("exp3_curvature.png"),
    )
    for row in output["table"]:
        print(
            f"dx={row['dx']} dc={row['dc']} b={row['boundary']:.5f} "
            f"cont={row['curvature_continuation']:.6f} act={row['curvature_action']:.6f}"
        )
    print(figure["points"])
    print(output["metrics"])


if __name__ == "__main__":
    main()
