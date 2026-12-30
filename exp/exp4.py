"""Isolated continuation region in the joint (surplus, rate) space (paper Section 8, Figure 8.3).

Run from the repository root: ``python -m exp.exp4``.
"""

from src import config
from src.diagnostics import (
    bands_at_rate,
    joint_components,
    policy_pattern,
    rate_interval_at,
    region_summary,
)
from src.model import RegimeModel, two_regime_model
from src.plotting import plot_components, plot_regions
from src.ratchet import RatchetSolution, solve_ratchet
from src.report import (
    format_intervals,
    interval_verdict,
    results_path,
    save_metrics,
    save_table,
    verdict,
)


def figure_8_3_model() -> RegimeModel:
    """Two-regime model of Figure 8.3."""
    return two_regime_model(
        config.EXP4_MU, config.EXP4_SIGMA, config.EXP4_R, config.EXP4_Q12, config.EXP4_Q21
    )


def island_table(solution: RatchetSolution) -> list[dict]:
    """Regime 2 continuation rates at fixed surplus next to Figure 8.3(b)."""
    rows = []
    for x, paper in config.EXP4_PAPER_ISLAND:
        intervals = rate_interval_at(solution, x, 1)
        paper_intervals = (paper,) if paper else ()
        rows.append(
            {
                "x": x,
                "continuation_rates": format_intervals(intervals),
                "paper_continuation_rates": format_intervals(paper_intervals),
                "verdict": interval_verdict(intervals, paper_intervals, config.EXP4_READING_TOL),
            }
        )
    return rows


def section_table(solution: RatchetSolution) -> list[dict]:
    """Regime 2 continuation intervals in surplus at fixed rates (horizontal sections)."""
    rows = []
    for rate, paper in config.EXP4_PAPER_SECTIONS:
        bands = bands_at_rate(solution, rate, 1)
        rows.append(
            {
                "rate": rate,
                "continuation": format_intervals(bands),
                "pattern": policy_pattern(bands, solution.dx),
                "paper_continuation": format_intervals(paper),
                "verdict": interval_verdict(bands, paper, config.EXP4_READING_TOL),
            }
        )
    return rows


def regime1_table(solution: RatchetSolution) -> list[dict]:
    """Regime 1 boundaries next to Figure 8.3(a), read at fixed surplus and at fixed rate."""
    rows = []
    for x, paper in config.EXP4_PAPER_REGIME1_X:
        intervals = rate_interval_at(solution, x, 0)
        lowest = intervals[0][0]
        rows.append(
            {
                "quantity": "lowest continuation rate at surplus",
                "at": x,
                "value": lowest,
                "intervals": len(intervals),
                "paper": paper,
                "verdict": verdict(lowest, paper, config.EXP4_READING_TOL)
                if len(intervals) == 1
                else "not reproduced",
            }
        )
    for rate, paper in config.EXP4_PAPER_REGIME1_THRESHOLDS:
        bands = bands_at_rate(solution, rate, 0)
        threshold = bands[-1][1]
        rows.append(
            {
                "quantity": "surplus threshold at rate",
                "at": rate,
                "value": threshold,
                "intervals": len(bands),
                "paper": paper,
                "verdict": verdict(threshold, paper, config.EXP4_READING_TOL)
                if len(bands) == 1
                else "not reproduced",
            }
        )
    return rows


def regime1_structure(solution: RatchetSolution) -> dict:
    """Whether Regime 1 keeps one threshold per rate and where it stops continuing."""
    last_surplus, single = 0.0, True
    for rate in solution.rates[:-1]:
        bands = bands_at_rate(solution, rate, 0)
        single &= policy_pattern(bands, solution.dx) == "C-A"
        if bands:
            last_surplus = max(last_surplus, bands[-1][1])
    return {
        "single_threshold_at_every_rate": bool(single),
        "largest_continuation_surplus": last_surplus,
        "paper_all_action_from": config.EXP4_PAPER_REGIME1_ALL_ACTION_X,
        "acts_everywhere_above_paper_surplus": bool(
            last_surplus < config.EXP4_PAPER_REGIME1_ALL_ACTION_X
        ),
    }


def geometry(solution: RatchetSolution) -> dict:
    """Connected components of both continuation regions and section patterns."""
    output = {}
    for regime in range(2):
        _, components = joint_components(solution, regime)
        patterns = [
            (float(rate), policy_pattern(bands_at_rate(solution, rate, regime), solution.dx))
            for rate in solution.rates[:-1]
        ]
        alternating = [rate for rate, pattern in patterns if pattern == "C-A-C-A"]
        output[f"regime{regime + 1}"] = {
            "n_components": len(components),
            "n_enclosed_components": sum(item["enclosed"] for item in components),
            "components": components,
            "alternating_rate_min": min(alternating) if alternating else None,
            "alternating_rate_max": max(alternating) if alternating else None,
            "alternating_rate_count": len(alternating),
        }
    return output


def run(dx: float = config.EXP4_DX, dc: float = config.EXP4_DC) -> dict:
    """Solve the problem on S = [8, 13] and collect the comparison with Figure 8.3."""
    solution = solve_ratchet(figure_8_3_model(), config.EXP4_C_MIN, config.EXP4_C_MAX, dx, dc)
    metrics = {
        "dx": dx,
        "dc": dc,
        **region_summary(solution),
        "geometry": geometry(solution),
        "regime1_structure": regime1_structure(solution),
    }
    return {
        "solution": solution,
        "island": island_table(solution),
        "sections": section_table(solution),
        "regime1": regime1_table(solution),
        "metrics": metrics,
    }


def refinement_row(output: dict) -> dict:
    """Geometry counts of one grid, for the grid-sensitivity table."""
    metrics = output["metrics"]
    regime2 = metrics["geometry"]["regime2"]
    island = next((item for item in regime2["components"] if item["enclosed"]), None)
    row = {
        "dx": metrics["dx"],
        "dc": metrics["dc"],
        "regime1_components": metrics["geometry"]["regime1"]["n_components"],
        "regime2_components": regime2["n_components"],
        "regime2_enclosed": regime2["n_enclosed_components"],
        "max_complementarity_residual": metrics["max_complementarity_residual"],
        "right_boundary": metrics["right_boundary"],
    }
    for key in ("x_min", "x_max", "c_min", "c_max"):
        row[f"island_{key}"] = island[key] if island else None
    return row


def main(refine: bool = True) -> None:
    """Run the experiment, optionally repeat it on the refined grid, and write results/."""
    output = run()
    rows = [refinement_row(output)]
    if refine:
        rows.append(refinement_row(run(config.EXP4_REFINED_DX, config.EXP4_REFINED_DC)))
    save_table(output["island"], "exp4_island_boundaries")
    save_table(output["sections"], "exp4_sections")
    save_table(output["regime1"], "exp4_regime1")
    save_table(rows, "exp4_grid_refinement")
    save_metrics(output["metrics"], "exp4_metrics")
    solution = output["solution"]
    plot_regions(
        solution,
        config.EXP4_PLOT_X_MAX,
        "Continuation (grey) and action (white) regions, S = [8, 13]",
        results_path("exp4_regions.png"),
    )
    labels, components = joint_components(solution, 1)
    plot_components(
        solution,
        labels,
        components,
        config.EXP4_PLOT_X_MAX[1],
        "Regime 2: connected components of the continuation region",
        results_path("exp4_components.png"),
    )
    for key in ("island", "sections", "regime1"):
        for row in output[key]:
            print(row)
    for row in rows:
        print(row)
    print(output["metrics"]["regime1_structure"])


if __name__ == "__main__":
    main()
