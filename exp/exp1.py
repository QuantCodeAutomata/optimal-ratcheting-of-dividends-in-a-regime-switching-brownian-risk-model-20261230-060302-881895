"""Constant-rate value function of the Markov-modulated Brownian model (paper Section 3).

Run from the repository root: ``python -m exp.exp1``.
"""

import numpy as np

from src import config
from src.constant_rate import (
    characteristic_roots,
    lambda_minus,
    ode_residual,
    spectral_value,
    value_boundary_value_problem,
    value_matrix_exponential,
)
from src.model import RegimeModel, two_regime_model
from src.plotting import plot_value_functions
from src.report import results_path, save_metrics, save_table


def parameter_sets() -> dict[str, tuple[RegimeModel, float]]:
    """The two parameter sets of Figures 8.1 and 8.3 with their maximum rates."""
    return {
        "figure_8_1": (
            two_regime_model(
                config.EXP1_SET1_MU,
                config.EXP1_SET1_SIGMA,
                config.EXP1_SET1_R,
                config.EXP1_SET1_Q12,
                config.EXP1_SET1_Q21,
            ),
            config.EXP1_SET1_C_BAR,
        ),
        "figure_8_3": (
            two_regime_model(
                config.EXP1_SET2_MU,
                config.EXP1_SET2_SIGMA,
                config.EXP1_SET2_R,
                config.EXP1_SET2_Q12,
                config.EXP1_SET2_Q21,
            ),
            config.EXP1_SET2_C_BAR,
        ),
    }


def check_parameter_set(model: RegimeModel, c: float, x: np.ndarray) -> tuple[dict, np.ndarray]:
    """Solve Eq. (3.3) three ways on the grid ``x`` and measure the boundary properties."""
    spectral = spectral_value(model, c)
    values = spectral.value(x)
    exponential = value_matrix_exponential(model, c, x)
    boundary_value = value_boundary_value_problem(
        model, c, x, config.EXP1_BVP_X_MAX, config.EXP1_BVP_TOL
    )
    limit = c * model.rho
    slopes = spectral.derivative(x)
    roots = characteristic_roots(model, c)
    metrics = {
        "c": c,
        "rho": model.rho,
        "limit_c_rho": limit,
        "zeros_of_det_F_real": roots.real,
        "zeros_of_det_F_max_abs_imag": float(np.abs(roots.imag).max()),
        "negative_zeros": int(np.sum(roots.real < 0)),
        "positive_zeros": int(np.sum(roots.real > 0)),
        "lambda_minus": lambda_minus(model, c),
        "max_abs_spectral_minus_expm": float(np.abs(values - exponential).max()),
        "max_abs_spectral_minus_bvp": float(np.abs(values - boundary_value).max()),
        "max_abs_ode_residual": float(np.abs(ode_residual(model, spectral, x)).max()),
        "max_abs_value_at_zero": float(np.abs(values[0]).max()),
        "min_increment_on_grid": float(np.diff(values, axis=0).min()),
        "max_abs_gap_to_limit_at_x_max": float(np.abs(values[-1] - limit).max()),
        "limit_check_x": config.EXP1_X_LIMIT_CHECK,
        "max_abs_gap_to_limit_at_limit_check_x": float(
            np.abs(spectral.value(np.array([config.EXP1_X_LIMIT_CHECK]))[0] - limit).max()
        ),
        "slope_at_zero": slopes[0],
        "max_slope": float(slopes.max()),
        "max_slope_at_x_max": float(slopes[-1].max()),
    }
    return metrics, values


def run(x_max: float = config.EXP1_X_MAX, x_step: float = config.EXP1_X_STEP) -> dict:
    """Metrics, a value table and one (x, values) panel per parameter set."""
    x = np.linspace(0.0, x_max, int(round(x_max / x_step)) + 1)
    metrics, table, panels = {}, [], {}
    for name, (model, c) in parameter_sets().items():
        metrics[name], values = check_parameter_set(model, c, x)
        panels[f"{name}: c = {c:g}"] = (x, values)
        spectral = spectral_value(model, c)
        for point in config.EXP1_REPORT_X:
            if point > x_max:
                continue
            at_point = spectral.value(np.array([point]))[0]
            slope = spectral.derivative(np.array([point]))[0]
            table.append(
                {
                    "parameter_set": name,
                    "x": point,
                    "V_regime1": at_point[0],
                    "V_regime2": at_point[1],
                    "dV_regime1": slope[0],
                    "dV_regime2": slope[1],
                }
            )
    return {"metrics": metrics, "table": table, "panels": panels}


def main() -> None:
    """Run the experiment and write its files to results/."""
    output = run()
    save_metrics(output["metrics"], "exp1_metrics")
    save_table(output["table"], "exp1_values")
    plot_value_functions(output["panels"], results_path("exp1_value_functions.png"))
    for name, metrics in output["metrics"].items():
        print(
            f"{name}: |spectral-expm| {metrics['max_abs_spectral_minus_expm']:.2e}, "
            f"|spectral-bvp| {metrics['max_abs_spectral_minus_bvp']:.2e}, "
            f"min increment {metrics['min_increment_on_grid']:.2e}"
        )


if __name__ == "__main__":
    main()
