"""Result files and the comparison rules applied to reported values."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"


def verdict(value: float, paper: float, abs_tol: float = 0.0) -> str:
    """Verdict for one number against the paper's value.

    Reproduced: within ``abs_tol`` (rounding or reading precision of the paper's
    number) or within 10% with the same sign. Not reproduced: opposite sign or
    more than 50% apart. Partially reproduced otherwise.
    """
    gap = abs(value - paper)
    if gap <= abs_tol:
        return REPRODUCED
    if value * paper < 0 or gap > config.VERDICT_MATERIAL * abs(paper):
        return NOT_REPRODUCED
    return REPRODUCED if gap <= config.VERDICT_CLOSE * abs(paper) else PARTIAL


def interval_verdict(
    intervals: list[tuple[float, float]], paper: tuple, abs_tol: float
) -> str:
    """Verdict for a list of intervals: the count must match, then every end point."""
    if len(intervals) != len(paper):
        return NOT_REPRODUCED
    worst = REPRODUCED
    order = (REPRODUCED, PARTIAL, NOT_REPRODUCED)
    for ours, theirs in zip(intervals, paper):
        for value, reported in zip(ours, theirs):
            worst = max(worst, verdict(value, reported, abs_tol), key=order.index)
    return worst


def format_intervals(intervals: list[tuple[float, float]] | tuple, digits: int = 3) -> str:
    """'[a, b] U [c, d]' text of a list of intervals, 'none' when empty."""
    if not intervals:
        return "none"
    return " U ".join(f"[{a:.{digits}f}, {b:.{digits}f}]" for a, b in intervals)


def save_table(rows: list[dict], name: str) -> Path:
    """Write ``rows`` to results/<name>.csv."""
    if not rows:
        raise ValueError(f"no rows to write for {name}")
    path = results_path(f"{name}.csv")
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.10g")
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write ``metrics`` to results/<name>.json."""

    def convert(value: object) -> object:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"cannot serialise {type(value)}")

    path = results_path(f"{name}.json")
    path.write_text(json.dumps(metrics, indent=2, default=convert, allow_nan=False) + "\n")
    return path


def results_path(filename: str) -> Path:
    """Path inside the results directory, which is created when missing."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return config.RESULTS_DIR / filename
