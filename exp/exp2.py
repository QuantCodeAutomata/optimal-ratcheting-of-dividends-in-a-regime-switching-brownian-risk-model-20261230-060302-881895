"""Continuation and action regions of the finite-rate problem (paper Section 8, Figure 8.1).

Run from the repository root: ``python -m exp.exp2``.
"""

from src import config
from src.diagnostics import bands_at_rate, policy_pattern, region_summary
from src.model import RegimeModel, two_regime_model
from src.plotting import plot_regions
from src.ratchet import RatchetSolution, solve_ratchet
from src.report import (
    format_intervals,
    interval_verdict,
    results_path,
    save_metrics,
    save_table,
    verdict,
)


def figure_8_1_model() -> RegimeModel:
    """Two-regime model of Figure 8.1."""
    return two_regime_model(
        config.EXP2_MU, config.EXP2_SIGMA, config.EXP2_R, config.EXP2_Q12, config.EXP2_Q21
    )


def band_table(solution: RatchetSolution) -> list[dict]:
    """Continuation intervals per rate and regime next to those read from Figure 8.1."""
    rows = []
    for rate, *paper_by_regime in config.EXP2_PAPER_BANDS:
        if rate >= solution.rates[-1]:
            continue
        for regime, paper in enumerate(paper_by_regime):
            bands = bands_at_rate(solution, rate, regime)
            rows.append(
                {
                    "rate": rate,
                    "regime": regime + 1,
                    "continuation": format_intervals(bands),
                    "pattern": policy_pattern(bands, solution.dx),
                    "paper_continuation": format_intervals(paper) if paper else "not read",
                    "verdict": interval_verdict(bands, paper, config.EXP2_READING_TOL)
                    if paper
                    else "not compared",
                }
            )
    return rows


def pattern_counts(solution: RatchetSolution) -> dict[str, dict[str, int]]:
    """How many rate levels below the maximum show each policy pattern, per regime."""
    counts: dict[str, dict[str, int]] = {}
    for regime in range(solution.model.n_regimes):
        tally: dict[str, int] = {}
        for rate in solution.rates[:-1]:
            pattern = policy_pattern(bands_at_rate(solution, rate, regime), solution.dx)
            tally[pattern] = tally.get(pattern, 0) + 1
        counts[f"regime{regime + 1}"] = tally
    return counts


def summarise(solution: RatchetSolution) -> dict:
    """Headline numbers of Section 8 and the solver diagnostics."""
    summary = region_summary(solution)
    bands = bands_at_rate(solution, solution.rates[0], 1)
    metrics = {
        "dx": solution.dx,
        "dc": solution.dc,
        "rate_levels": int(solution.rates.size),
        **summary,
        "paper_max_right_boundary": config.PAPER_MAX_RIGHT_BOUNDARY,
        "right_boundary_within_paper": bool(
            summary["right_boundary"] <= config.PAPER_MAX_RIGHT_BOUNDARY + 1e-9
        ),
        "residual_bound": config.RESIDUAL_BOUND,
        "residual_below_bound": bool(
            summary["max_complementarity_residual"] < config.RESIDUAL_BOUND
        ),
        "regime2_lowest_rate_pattern": policy_pattern(bands, solution.dx),
        "pattern_counts": pattern_counts(solution),
    }
    if len(bands) == 2:
        for name, value, paper in zip(
            ("second_band_left", "second_band_right"),
            bands[1],
            config.EXP2_PAPER_ALTERNATION_POINTS,
        ):
            metrics[name] = value
            metrics[f"{name}_paper"] = paper
            metrics[f"{name}_verdict"] = verdict(value, paper, config.EXP2_READING_TOL)
    return metrics


def run(dx: float = config.EXP2_DX, dc: float = config.EXP2_DC) -> dict:
    """Solve the problem on S = [c_1, c_bar] and collect the comparison with Figure 8.1."""
    solution = solve_ratchet(figure_8_1_model(), config.EXP2_C_MIN, config.EXP2_C_MAX, dx, dc)
    return {"solution": solution, "bands": band_table(solution), "metrics": summarise(solution)}


def main() -> None:
    """Run the experiment and write its files to results/."""
    output = run()
    save_table(output["bands"], "exp2_bands")
    save_metrics(output["metrics"], "exp2_metrics")
    plot_regions(
        output["solution"],
        config.EXP2_PLOT_X_MAX,
        "Continuation (grey) and action (white) regions, S = [11.5, 20]",
        results_path("exp2_regions.png"),
    )
    for row in output["bands"]:
        print(row)
    print(output["metrics"])


if __name__ == "__main__":
    main()
