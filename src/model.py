"""Markov-modulated Brownian surplus model (paper Section 2)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class RegimeModel:
    """Regime-switching surplus with drift mu_i, volatility sigma_i and discount rate r_i.

    ``Q`` is the generator of the regime chain (off-diagonal intensities q_ij >= 0,
    zero row sums).
    """

    mu: np.ndarray
    sigma: np.ndarray
    r: np.ndarray
    Q: np.ndarray

    @property
    def n_regimes(self) -> int:
        """Number of regimes N."""
        return self.mu.size

    @property
    def exit_rates(self) -> np.ndarray:
        """Total switching intensity q_i = sum_{j != i} q_ij of every regime."""
        return -np.diag(self.Q)

    @property
    def rho(self) -> np.ndarray:
        """rho = (R - Q)^{-1} 1, the value of a unit dividend stream (Lemma 2.2)."""
        return np.linalg.solve(np.diag(self.r) - self.Q, np.ones(self.n_regimes))


def make_model(mu: tuple, sigma: tuple, r: tuple, Q: np.ndarray) -> RegimeModel:
    """Validate the parameters and build a :class:`RegimeModel`."""
    mu_a, sigma_a, r_a = (np.array(v, dtype=float) for v in (mu, sigma, r))
    q = np.array(Q, dtype=float)
    n = mu_a.size
    if n < 1 or sigma_a.shape != (n,) or r_a.shape != (n,) or q.shape != (n, n):
        raise ValueError("mu, sigma, r need length N and Q shape (N, N)")
    if not all(np.all(np.isfinite(a)) for a in (mu_a, sigma_a, r_a, q)):
        raise ValueError("model parameters must be finite")
    if np.any(mu_a <= 0) or np.any(sigma_a <= 0) or np.any(r_a <= 0):
        raise ValueError("drifts, volatilities and discount rates must be positive")
    off = q - np.diag(np.diag(q))
    if np.any(off < 0) or np.any(np.abs(q.sum(axis=1)) > 1e-12):
        raise ValueError("Q must have non-negative off-diagonal entries and zero row sums")
    n_classes, _ = connected_components(off > 0, directed=True, connection="strong")
    if n_classes != 1:
        raise ValueError("Q must be irreducible")
    return RegimeModel(mu_a, sigma_a, r_a, q)


def two_regime_model(mu: tuple, sigma: tuple, r: tuple, q12: float, q21: float) -> RegimeModel:
    """Two-regime model with switching intensities q12 (1 -> 2) and q21 (2 -> 1)."""
    return make_model(mu, sigma, r, np.array([[-q12, q12], [q21, -q21]]))
