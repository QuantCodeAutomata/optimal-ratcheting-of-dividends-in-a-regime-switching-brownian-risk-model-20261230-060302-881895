"""Experiment workflows on reduced grids, checked against properties stated in the paper."""

import pytest

from exp import exp1, exp2, exp3, exp4, exp5


def test_exp1_solution_routes_agree_and_limit_is_c_rho():
    output = exp1.run(x_max=20.0, x_step=0.5)
    assert set(output["panels"]) == {"figure_8_1: c = 20", "figure_8_3: c = 13"}
    for metrics in output["metrics"].values():
        assert metrics["max_abs_spectral_minus_expm"] < 1e-8
        assert metrics["max_abs_spectral_minus_bvp"] < 1e-6
        assert metrics["max_abs_value_at_zero"] < 1e-9
        assert metrics["min_increment_on_grid"] >= 0
        assert metrics["negative_zeros"] == metrics["positive_zeros"] == 2
        assert metrics["max_abs_gap_to_limit_at_limit_check_x"] < 1e-6


@pytest.fixture(scope="module")
def figure_8_1():
    return exp2.run(dx=0.05)


def test_exp2_band_structure(figure_8_1):
    metrics = figure_8_1["metrics"]
    assert metrics["pattern_counts"]["regime1"] == {"C-A": 340}
    assert metrics["regime2_lowest_rate_pattern"] == "C-A-C-A"
    assert metrics["residual_below_bound"]
    assert metrics["min_value_increment"] >= 0
    assert metrics["second_band_left"] == pytest.approx(1.6, abs=0.1)
    assert metrics["second_band_right"] == pytest.approx(13.1, abs=0.1)


def test_exp3_curvature_jump_and_identity_converge_under_refinement():
    output = exp3.run(grids=((0.025, 0.025), (0.0125, 0.025)))
    for row in output["table"]:
        assert row["curvature_action"] < row["curvature_continuation"] < 0
        assert row["curvature_difference"] == pytest.approx(0.0065, rel=0.05)
    # the right side of Eq. (8.1) is sensitive to b and approaches the jump as b is refined
    coarse, fine = (
        abs(row["identity_right_side_over_half_sigma2"] - row["curvature_difference"])
        for row in output["table"]
    )
    assert fine < 0.25 * coarse
    assert output["metrics"]["identity_8_1"]["value_gap_regime1"] > 0


def test_exp4_regime2_has_an_enclosed_component():
    output = exp4.run(dx=0.05)
    geometry = output["metrics"]["geometry"]
    assert geometry["regime2"]["n_components"] == 2
    assert geometry["regime2"]["n_enclosed_components"] == 1
    assert geometry["regime1"]["n_components"] == 1
    assert output["metrics"]["regime1_structure"]["single_threshold_at_every_rate"]
    assert all(row["pattern"] == "C-A-C-A" for row in output["sections"])


def test_exp5_claims_hold_on_coarse_grids():
    output = exp5.run(levels=(1, 2, 3, 4), reference_level=6, dx=0.1)
    checks = output["metrics"]["checks"]
    assert checks["monotone_in_n"] and checks["below_reference_value"]
    assert checks["error_below_bound_estimated_L"] and checks["error_decreasing"]
    assert checks["slope_error_decreasing"] and checks["slope_error_below_prop72_bound"]
    assert len(checks["increment_orders"]) == 2
    assert checks["kappa_max"] / checks["kappa_min"] < 1.01
