"""Band extraction, region geometry, dyadic helpers, comparison rules and result files."""

import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.constant_rate import spectral_value
from src.diagnostics import (
    continuation_bands,
    curvature_jump,
    joint_components,
    policy_pattern,
    second_difference,
)
from src.dyadic import dyadic_study, lipschitz_constants, upper_rate_index
from src.model import two_regime_model
from src.ratchet import RatchetSolution
from src.report import (
    NOT_REPRODUCED,
    PARTIAL,
    REPRODUCED,
    format_intervals,
    interval_verdict,
    save_metrics,
    save_table,
    verdict,
)


@pytest.fixture(scope="module")
def model():
    return two_regime_model((11.0, 38.0), (4.0, 1.5), (0.04, 0.04), 0.30, 0.023)


def synthetic_solution(model, continuation, premium=None):
    """A solution object with prescribed region masks on unit grid spacings."""
    levels, nodes, regimes = continuation.shape
    return RatchetSolution(
        model=model,
        rates=np.arange(levels, dtype=float),
        dx=0.1,
        dc=1.0,
        top=spectral_value(model, 20.0),
        continuation=continuation,
        premium=np.zeros((levels, nodes, regimes)) if premium is None else premium,
        right_boundary=(nodes - 1) * 0.1,
        policy_iterations=0,
        inherited_levels=0,
        max_residual=0.0,
        min_increment=0.0,
        max_boundary_gap=0.0,
    )


def test_bands_and_patterns():
    mask = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    bands = continuation_bands(mask, 0.5, min_nodes=2)
    assert bands == [(0.5, 1.0), (2.5, 3.5)]
    assert policy_pattern(bands, 0.5) == "C-A-C-A"
    assert policy_pattern([(2.0, 3.0)], 0.5) == "A-C-A"
    assert policy_pattern([], 0.5) == "A"
    assert continuation_bands(np.zeros(4, dtype=bool), 0.5) == []
    assert continuation_bands(np.ones(1, dtype=bool), 0.5, min_nodes=1) == [(0.0, 0.0)]


def test_island_is_labelled_as_enclosed(model):
    continuation = np.zeros((8, 30, 2), dtype=bool)
    continuation[-1] = True
    continuation[:, 1:3, 1] = True  # strip next to ruin
    continuation[2:5, 10:15, 1] = True  # island
    labels, components = joint_components(synthetic_solution(model, continuation), 1)
    assert len(components) == 2 and labels.max() == 2
    island = [item for item in components if item["enclosed"]]
    assert len(island) == 1
    assert island[0]["x_min"] == pytest.approx(1.0) and island[0]["c_max"] == 4.0


def test_curvature_jump_recovers_known_second_derivatives(model):
    """Premium with second derivative 2 left of the switching point and 0 right of it."""
    nodes, boundary = 80, 4.05
    x = np.arange(nodes) * 0.1
    premium = np.zeros((2, nodes, 2))
    premium[0, :, 1] = np.where(x < boundary, (x - boundary) ** 2, 0.0)
    continuation = np.zeros((2, nodes, 2), dtype=bool)
    continuation[-1] = True
    continuation[0, 1:41, 1] = True
    solution = synthetic_solution(model, continuation, premium)
    jump = curvature_jump(solution, 0.0, 1, 4.0)
    assert jump.boundary == pytest.approx(boundary)
    top = solution.top.derivative(np.array([3.9, 4.2]), order=2)[:, 1]
    assert jump.continuation_side == pytest.approx(2.0 + top[0], rel=1e-3)
    assert jump.action_side == pytest.approx(top[1], rel=1e-3)
    with pytest.raises(ValueError):
        second_difference(solution, 0, 1, np.array([0]))


def test_upper_rate_map():
    grid = np.array([11.5, 15.75, 20.0])
    rates = np.array([11.5, 11.6, 15.75, 15.8, 20.0])
    assert upper_rate_index(grid, rates).tolist() == [0, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        upper_rate_index(grid, np.array([21.0]))


def test_appendix_constants_satisfy_their_defining_inequality(model):
    constants = lipschitz_constants(model, 20.0)
    beta = constants["beta"]
    left = 0.5 * model.sigma**2 * beta**2 - model.mu * beta - model.r
    assert np.all(left >= -1e-9) and np.min(np.abs(left)) < 1e-9
    assert constants["L_x"] == pytest.approx(20.0 * beta / 0.04)
    assert constants["L_c"] == pytest.approx(constants["L_x"] / (np.e * 0.04))


def test_dyadic_grids_converge_monotonically(model):
    rows, constants = dyadic_study(model, 11.5, 20.0, (1, 2, 3), 5, 0.1)
    errors = [row["sup_error"] for row in rows]
    assert errors == sorted(errors, reverse=True) and errors[-1] > 0
    for row in rows:
        assert row["min_error"] >= -1e-8 and row["min_next_minus_this"] >= -1e-8
        assert row["sup_error"] <= row["bound_estimated_L"] <= row["bound_appendix_A"]
    with pytest.raises(ValueError):
        dyadic_study(model, 11.5, 20.0, (1, 2), 2, 0.1)


@pytest.mark.parametrize(
    "value, paper, tolerance, expected",
    [
        (1.05, 1.0, 0.0, REPRODUCED),
        (1.3, 1.0, 0.0, PARTIAL),
        (1.6, 1.0, 0.0, NOT_REPRODUCED),
        (-0.001, 0.001, 0.0, NOT_REPRODUCED),
        (0.6, 0.55, 0.06, REPRODUCED),
        (0.02, 0.0, 0.05, REPRODUCED),
    ],
)
def test_verdict_thresholds(value, paper, tolerance, expected):
    assert verdict(value, paper, tolerance) == expected


def test_interval_verdict_and_formatting():
    assert interval_verdict([(0.0, 1.0)], ((0.0, 1.0),), 0.0) == REPRODUCED
    assert interval_verdict([(0.0, 1.3)], ((0.0, 1.0),), 0.0) == PARTIAL
    assert interval_verdict([], ((0.0, 1.0),), 0.0) == NOT_REPRODUCED
    assert format_intervals([(0.0, 0.5), (1.0, 2.0)], 1) == "[0.0, 0.5] U [1.0, 2.0]"
    assert format_intervals([]) == "none"


def test_result_files_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    table = save_table([{"dx": 0.025, "value": 1.5}], "table")
    metrics = save_metrics({"array": np.arange(3), "flag": np.bool_(True)}, "metrics")
    assert pd.read_csv(table).value.tolist() == [1.5]
    assert json.loads(metrics.read_text()) == {"array": [0, 1, 2], "flag": True}
    with pytest.raises(ValueError):
        save_table([], "empty")
    with pytest.raises(ValueError):
        save_metrics({"bad": float("nan")}, "bad")
