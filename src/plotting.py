"""Static figures of the experiments (matplotlib)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.ratchet import RatchetSolution

CONTINUATION_GREY = "0.75"


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_value_functions(panels: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    """One panel per parameter set with V(x, i) for every regime.

    ``panels`` maps a title to (x, values) with values of shape (len(x), N).
    """
    figure, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for axis, (title, (x, values)) in zip(axes[0], panels.items()):
        for regime in range(values.shape[1]):
            axis.plot(x, values[:, regime], label=f"Regime {regime + 1}")
        axis.set_title(title)
        axis.set_xlabel("surplus x")
        axis.set_ylabel("$V^{c}(x, i)$")
        axis.legend()
    _save(figure, path)


def _region_image(
    axis: plt.Axes, image: np.ndarray, solution: RatchetSolution, x_max: float, cmap, vmax: int
) -> None:
    """Draw an integer (rate level, surplus node) array as a region plot."""
    nodes = min(image.shape[1], int(round(x_max / solution.dx)) + 1)
    dx, dc = solution.dx, solution.dc
    extent = (
        -dx / 2,
        (nodes - 0.5) * dx,
        float(solution.rates[0]) - dc / 2,
        float(solution.rates[image.shape[0] - 1]) + dc / 2,
    )
    axis.imshow(
        image[:, :nodes],
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
    )
    axis.set_xlim(0, x_max)
    axis.set_xlabel("surplus x")
    axis.set_ylabel("dividend rate c")


def plot_regions(
    solution: RatchetSolution, x_max: tuple[float, ...], title: str, path: Path
) -> None:
    """Continuation (grey) and action (white) regions in the (x, c) plane per regime."""
    n = solution.model.n_regimes
    figure, axes = plt.subplots(1, n, figsize=(5.5 * n, 4), squeeze=False)
    cmap = ListedColormap(["white", CONTINUATION_GREY])
    for regime, axis in enumerate(axes[0]):
        image = solution.continuation[:-1, :, regime].astype(int)
        _region_image(axis, image, solution, x_max[regime], cmap, 1)
        axis.set_title(f"Regime {regime + 1}: continuation (grey), action (white)")
    figure.suptitle(title)
    figure.tight_layout()
    _save(figure, path)


def plot_components(
    solution: RatchetSolution,
    labels: np.ndarray,
    components: list[dict],
    x_max: float,
    title: str,
    path: Path,
) -> None:
    """Connected components of one regime's continuation region, one colour each.

    ``components`` is ordered by size; components after the third share a colour.
    """
    colours = ["tab:blue", "tab:orange", "tab:green"]
    image = np.zeros_like(labels)
    for rank, component in enumerate(components):
        image[labels == component["label"]] = min(rank, len(colours)) + 1
    figure, axis = plt.subplots(figsize=(6, 4.5))
    cmap = ListedColormap(["white", *colours, "tab:red"])
    _region_image(axis, image, solution, x_max, cmap, len(colours) + 1)
    for rank, component in enumerate(components[: len(colours)]):
        kind = "enclosed island" if component["enclosed"] else "reaches the domain edge"
        axis.plot([], [], "s", color=colours[rank], label=f"component {rank + 1}: {kind}")
    axis.plot([], [], "s", markerfacecolor="white", markeredgecolor="0.5", label="action")
    axis.legend(loc="upper right", fontsize=8)
    axis.set_title(title)
    _save(figure, path)


def plot_curvature(
    x: np.ndarray,
    values: np.ndarray,
    boundary: float,
    marks: tuple[tuple[float, float], ...],
    title: str,
    path: Path,
) -> None:
    """Figure 8.2 analogue: second difference on both sides of the switching boundary."""
    figure, axis = plt.subplots(figsize=(8, 3))
    for side, label in ((x < boundary, "continuation side"), (x > boundary, "action side")):
        axis.plot(x[side], 100 * values[side], color="black" if "cont" in label else "tab:blue", label=label)
    axis.plot(
        [m[0] for m in marks], [100 * m[1] for m in marks], "o", color="black", fillstyle="none",
        label=r"estimates at $3\Delta x/2$",
    )
    axis.axvline(boundary, color="0.5", linestyle="--", label="switching boundary")
    axis.set_xlabel("surplus x")
    axis.set_ylabel(r"$\partial_{xx}V_2(x, c)\cdot 10^{2}$")
    axis.set_title(title)
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_dyadic_convergence(rows: list[dict], path: Path) -> None:
    """Value and slope errors of the dyadic grids against delta_n."""
    delta = np.array([row["delta_n"] for row in rows])
    error = np.array([row["sup_error"] for row in rows])
    slope = np.array([row["sup_slope_error"] for row in rows])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].loglog(delta, error, "o-", label=r"$\sup\,(V_{ref}-\tilde V_n)$")
    axes[0].loglog(delta, [row["bound_estimated_L"] for row in rows], "--", label=r"$(\hat L+1/r)\delta_n$")
    axes[0].loglog(delta, error[-1] * delta / delta[-1], ":", color="0.5", label=r"slope 1")
    axes[0].set_title("value error")
    axes[1].loglog(delta, slope, "o-", label=r"$\sup|\partial_x V_{ref}-\partial_x \tilde V_n|$")
    axes[1].loglog(
        delta, [row["bound_slope_prop72"] for row in rows], "--",
        label=r"$2\sqrt{\kappa(\hat L+1/r)\delta_n}$",
    )
    axes[1].set_title("surplus-derivative error")
    for axis in axes:
        axis.set_xlabel(r"$\delta_n$")
        axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)
