# Results

> Hansjörg Albrecher, Bernardo D'Auria and Nora Muler (2026).
> *Optimal ratcheting of dividends in a regime-switching Brownian risk model.*
> [arXiv:2612.46208v1](https://arxiv.org/abs/2612.46208) [q-fin.MF].

All inputs are the model parameters of Figures 8.1 and 8.3; no external data is used.

Verdicts: **reproduced** means within the precision of the paper's number (rounding of a
printed value, or 0.05 surplus or rate units for a value read from a figure) or within
10% with the same sign; **not reproduced** means an opposite sign, a gap above 50% or a
failed qualitative property; anything else is **partially reproduced**. Values of
Figures 8.1-8.3 were read from the vector graphics of the figures.

| Experiment | Paper result | Verdict |
|---|---|---|
| Constant-rate value function | Section 3 properties (no printed numbers) | reproduced |
| Band structure | Figure 8.1, residual and right boundary of Section 8 | reproduced |
| Second-derivative mismatch | Figure 8.2, Table 8.1, Eq. (8.1) | reproduced |
| Island continuation region | Figure 8.3 | reproduced |
| Dyadic rate grids | Propositions 7.1 and 7.2 (no printed numbers) | reproduced |

## Computation of the constant-rate value function for a Markov-modulated Brownian risk model

Value of paying the constant rate c until ruin (Section 3, Eqs. (3.3)-(3.5)), computed
in three ways: from the zeros of det F with negative real part, from
c (I - exp(Λ⁻x)) ρ, and with a boundary-value solver. The paper prints no values of this
function; the comparison is with its stated properties. Run: `python -m exp.exp1`
(files `exp1_metrics.json`, `exp1_values.csv`, `exp1_value_functions.png`).

| Quantity | Figure 8.1 parameters, c = 20 | Figure 8.3 parameters, c = 13 | Verdict |
|---|---|---|---|
| Zeros of det F (negative / positive) | 2 / 2 | 2 / 2 | reproduced |
| Zeros of det F | -16.0035, -0.035561, 0.0024405, 1.1616 | -93.0565, -0.13762, 0.0006385, 0.7296 | no paper value |
| V(0) | 0 | 0 | reproduced |
| Smallest increment on the grid (monotonicity) | 2.8e-4 | 1.2e-11 | reproduced |
| Limit c ρ | 500 | 325 | reproduced |
| Gap to the limit at x = 2000 | 1.1e-13 | 5.7e-14 | reproduced |
| Spectral vs. matrix exponential, max difference | 3.8e-12 | 3.2e-12 | reproduced |
| Spectral vs. boundary-value solver, max difference | 9.2e-10 | 1.1e-9 | reproduced |

The discount rate does not depend on the regime, so the limit is c/r = 25 c. The slope
is bounded and decays: its maximum is 7.7e3 (Figure 8.1 parameters) and 3.0e4
(Figure 8.3 parameters), both in a thin layer next to ruin in Regime 2, and at x = 150
it is at most 0.086 and 4.8e-8. The slowest mode of the first parameter set
(exponent -0.0356) leaves a gap of 2.41 to the limit at x = 150.

## Numerical solution of the finite-grid ratcheting problem: band structure of continuation and action regions (reproduction of Figure 8.1)

Eq. (5.1) with the parameters of Figure 8.1, S = [11.5, 20], Δx = Δc = 0.025 (341 rate
levels). Run: `python -m exp.exp2` (files `exp2_bands.csv`, `exp2_metrics.json`,
`exp2_regions.png`). Continuation intervals in surplus units:

| Rate | Regime | Computed | Figure 8.1 | Verdict |
|---|---|---|---|---|
| 11.5 | 1 | [0.025, 36.525] | [0, 36.56] | reproduced |
| 11.5 | 2 | [0.025, 0.600] ∪ [1.575, 13.050] | [0, 0.60] ∪ [1.55, 13.06] | reproduced |
| 12 | 1 | [0.025, 41.050] | [0, 41.08] | reproduced |
| 12 | 2 | [0.025, 0.600] ∪ [3.325, 12.625] | [0, 0.60] ∪ [3.30, 12.64] | reproduced |
| 12.5 | 1 | [0.025, 45.875] | [0, 45.91] | reproduced |
| 12.5 | 2 | [0.025, 0.600] ∪ [7.525, 10.825] | [0, 0.60] ∪ [7.51, 10.84] | reproduced |
| 14 | 1 | [0.025, 61.425] | [0, 61.46] | reproduced |
| 14 | 2 | [0.025, 0.600] | [0, 0.60] | reproduced |
| 16 | 1 | [0.025, 82.500] | [0, 82.26] | reproduced |
| 16 | 2 | [0.025, 0.625] | [0, 0.63] | reproduced |
| 18 | 1 | [0.025, 102.550] | [0, 102.37] | reproduced |
| 18 | 2 | [0.025, 0.675] | [0, 0.68] | reproduced |
| 19.975 | 1 | [0.025, 121.125] | [0, 120.95] | reproduced |
| 19.975 | 2 | [0.025, 0.750] | [0, 0.75] | reproduced |

Computed intervals start at the first node next to ruin, x = Δx.

| Statement of Section 8 | Computed | Paper | Verdict |
|---|---|---|---|
| Regime 1: one surplus threshold at each rate below 20 | 340 of 340 rates | all rates | reproduced |
| Regime 2 at c = 11.5: continuation, action, continuation, action | C-A-C-A | C-A-C-A | reproduced |
| Second band, left end | 1.575 | about 1.6 | reproduced |
| Second band, right end | 13.05 | about 13.1 | reproduced |
| Largest discrete complementarity residual | 9.9e-12 | below 1e-9 | reproduced |
| Right computational boundary | 126.45 | at most 126.45 | reproduced |

## Failure of C² regularity: second-derivative mismatch across the switching boundary in Regime 2 (reproduction of Figure 8.2 and Table 8.1, and verification of identity (8.1))

Regime 2 at c = 11.5. The boundary b is the midpoint of the last continuation node and
the first action node; centred second differences are taken at distance 3Δx/2 on either
side. Run: `python -m exp.exp3` (files `exp3_table_8_1.csv`,
`exp3_figure_8_2_points.csv`, `exp3_metrics.json`, `exp3_curvature.png`).

| Δx | Δc | b (paper) | Continuation side (paper) | Action side (paper) | Difference | Verdict |
|---|---|---|---|---|---|---|
| 0.025 | 0.025 | 13.06250 (13.06250) | -0.006509 (-0.00651) | -0.013009 (-0.01301) | 0.006500 | reproduced |
| 0.0125 | 0.025 | 13.08125 (13.08125) | -0.006462 (-0.00646) | -0.013009 (-0.01301) | 0.006548 | reproduced |
| 0.0125 | 0.0125 | 13.08125 (13.08125) | -0.006462 (-0.00646) | -0.013009 (-0.01301) | 0.006548 | reproduced |
| 0.00625 | 0.0125 | 13.08438 (13.08438) | -0.006446 (-0.00645) | -0.013012 (-0.01301) | 0.006566 | reproduced |
| 0.00625 | 0.00625 | 13.08438 (13.08438) | -0.006446 (-0.00645) | -0.013012 (-0.01301) | 0.006566 | reproduced |

The difference of the two curvatures stays between 0.006500 and 0.006566 (paper: about
0.0065, reproduced), so the mismatch does not vanish under refinement. The largest
residual on the five grids is 7.2e-11 and the largest right boundary 126.45
(reproduced).

**Identity (8.1)** at the finest-grid boundary b = 13.084375:

| Quantity | Value |
|---|---|
| (V₂^c̄)'(b) | 0.36603 |
| V₁¹(b) - V₁^c̄(b) | 233.97 |
| Right side of (8.1) / (σ₂²/2) | 0.006506 (paper 0.00651, reproduced) |
| Curvature difference on the same grid | 0.006566 (0.93% above the right side) |

The right side is a small difference of two terms of size about 5.4 and is therefore
sensitive to b: evaluated at the boundary estimates of the coarser grids it equals
0.003094 (b = 13.0625) and 0.006018 (b = 13.08125), see
`exp3_table_8_1.csv`. The paper evaluates it at the finest-grid estimate.

**Figure 8.2** (Δx = Δc = 0.025):

| x | Computed | Figure 8.2 | Verdict |
|---|---|---|---|
| 12.7 | -0.006927 | -0.006927 | reproduced |
| 13.025 | -0.006509 | -0.006509 | reproduced |
| 13.1 | -0.013009 | -0.013009 | reproduced |
| 13.4 | -0.012871 | -0.012871 | reproduced |

## Isolated (island) continuation region in the joint (x, c) state space (reproduction of Figure 8.3)

Parameters of Figure 8.3, S = [8, 13], Δx = Δc = 0.025. Components of the continuation
region are 8-connected sets of grid cells at rates below 13. Run: `python -m exp.exp4`
(files `exp4_metrics.json`, `exp4_island_boundaries.csv`, `exp4_sections.csv`,
`exp4_regime1.csv`, `exp4_grid_refinement.csv`, `exp4_regions.png`,
`exp4_components.png`).

| Property | Computed | Verdict |
|---|---|---|
| Regime 2: two components | 2 | reproduced |
| Regime 2: one component bounded and surrounded by the action region | x in [0.375, 7.575], c in [9.125, 12.425] | reproduced |
| Regime 1: one component with a single threshold at every rate | yes | reproduced |
| Regime 1: action at every rate from x = 40 on | largest continuation surplus 39.625 | reproduced |

Continuation rates in Regime 2 at fixed surplus:

| x | Computed | Figure 8.3(b) | Verdict |
|---|---|---|---|
| 0.5 | [9.475, 10.550] | [9.48, 10.58] | reproduced |
| 1 | [9.175, 11.250] | [9.18, 11.28] | reproduced |
| 2 | [9.350, 11.825] | [9.35, 11.85] | reproduced |
| 4 | [10.325, 12.300] | [10.33, 12.33] | reproduced |
| 6 | [11.100, 12.425] | [11.10, 12.45] | reproduced |
| 7 | [11.500, 12.325] | [11.50, 12.35] | reproduced |
| 8 | none | none | reproduced |

Continuation intervals in surplus in Regime 2 at rates crossing the island (the policy
is continuation, action, continuation, action; 133 grid rates from 9.125 to 12.425 show
this pattern):

| Rate | Computed | Figure 8.3(b) | Verdict |
|---|---|---|---|
| 9.5 | [0.025, 0.125] ∪ [0.475, 2.275] | [0, 0.14] ∪ [0.49, 2.26] | reproduced |
| 10 | [0.025, 0.125] ∪ [0.400, 3.300] | [0, 0.14] ∪ [0.39, 3.26] | reproduced |
| 11 | [0.025, 0.125] ∪ [0.750, 5.775] | [0, 0.14] ∪ [0.71, 5.71] | reproduced |
| 12 | [0.025, 0.125] ∪ [2.500, 7.525] | [0, 0.14] ∪ [2.39, 7.56] | reproduced |

Regime 1 (lowest rate that continues at a surplus; surplus threshold at a rate):

| Quantity | At | Computed | Figure 8.3(a) | Verdict |
|---|---|---|---|---|
| Lowest continuation rate | x = 10 | 8.775 | 8.78 | reproduced |
| Lowest continuation rate | x = 20 | 10.95 | 10.95 | reproduced |
| Lowest continuation rate | x = 30 | 12.075 | 12.08 | reproduced |
| Surplus threshold | c = 8 | 8.35 | 8.37 | reproduced |
| Surplus threshold | c = 9 | 10.60 | 10.54 | reproduced |
| Surplus threshold | c = 10 | 14.325 | 14.22 | reproduced |
| Surplus threshold | c = 11 | 20.525 | 20.34 | reproduced |
| Surplus threshold | c = 12 | 29.475 | 29.23 | reproduced |
| Surplus threshold | c = 12.975 | 39.625 | 39.35 | reproduced |

Halving both spacings to 0.0125 keeps the component counts (1 in Regime 1, 2 in
Regime 2 with 1 enclosed); the island then spans x in [0.375, 7.5875] and c in
[9.1125, 12.4375]. The largest residual is 8.7e-12.

## Uniform finite-grid approximation of the continuous-rate ratcheting value (validation of Proposition 7.1 and spatial C^{1,1} regularity of Proposition 7.2)

Parameters of Figure 8.1, dyadic grids S_n with δ_n = 8.5 / 2ⁿ for n = 1, ..., 8,
Δx = 0.025; the grid value at n = 10 stands in for the continuous-rate value. Sup norms
are over x in [0, 150], both regimes and all rates. The paper prints no numbers for
these propositions. Run: `python -m exp.exp5` (files `exp5_convergence.csv`,
`exp5_metrics.json`, `exp5_convergence.png`).

| n | δ_n | sup error | (L̂ + 1/r) δ_n | sup error of ∂x | 2√(κ(L̂ + 1/r)δ_n) | κ | order |
|---|---|---|---|---|---|---|---|
| 1 | 4.25 | 160.39 | 317.20 | 1165.3 | 13945 | 153259.95 | 0.767 |
| 2 | 2.125 | 94.23 | 158.60 | 595.20 | 9860 | 153260.10 | 0.908 |
| 3 | 1.0625 | 50.23 | 79.30 | 299.92 | 6972 | 153260.15 | 0.975 |
| 4 | 0.53125 | 25.54 | 39.65 | 149.66 | 4930 | 153260.16 | 1.010 |
| 5 | 0.265625 | 12.69 | 19.83 | 73.86 | 3486 | 153260.17 | 1.042 |
| 6 | 0.132813 | 6.161 | 9.913 | 35.79 | 2465 | 153260.17 | 1.097 |
| 7 | 0.066406 | 2.880 | 4.956 | 16.71 | 1743 | 153260.17 | 1.221 |
| 8 | 0.033203 | 1.235 | 2.478 | 7.166 | 1233 | 153260.17 | - |

The last column is log₂ of the ratio of the sup errors at n and n + 1. It drifts above 1
at high n because the reference grid n = 10 is itself finite. The successive differences
sup |V_{n+1} - V_n|, which need no reference, have orders 0.66, 0.86, 0.95, 0.98, 0.99,
1.00.

| Claim | Computed | Verdict |
|---|---|---|
| Ṽ_n ≤ Ṽ_{n+1} ≤ Ṽ_10 (Proposition 7.1) | holds up to round-off (at most 3.8e-12) | reproduced |
| Error ≤ (L + 1/r) δ_n with the estimated L̂ = 49.64 | holds at every level; largest error/δ_n is 48.08 | reproduced |
| Error ≤ (L + 1/r) δ_n with the constant of Appendix A, L = 1.55e5 | holds at every level (bound is loose) | reproduced |
| Error decays linearly in δ_n | increment orders tend to 1 | reproduced |
| Grid-independent Lipschitz constant κ of ∂x V (Proposition 7.2) | 153259.95 to 153260.17 over all grids | reproduced |
| ∂x Ṽ_n converges uniformly, within the bound of the proof | decreasing and below the bound at every level | reproduced |
| ∂x V continuous in c | largest jump between adjacent rates falls from 1167 (n = 1) to 9.55 (n = 8) and 2.39 (n = 10) | reproduced |

κ is large because of the thin layer next to ruin in Regime 2, where the drift exceeds
the variance by an order of magnitude.

## Deviations from the paper

- **Discretisation details.** Section 8 specifies exponentially fitted finite
  differences and policy iteration but not the stencil, the stopping rule or how a node
  is classified. Used here: Il'in/Allen-Southwell weights D B(∓z)/Δx² with
  B(z) = z/(e^z - 1), D = σ²/2 and z = (μ - c)Δx/D, applied to V^k - V^c̄; the right
  boundary is accepted when the obstacle inequality holds at the first omitted node and
  (V^c̄)' ≤ 1 - 1e-6 beyond it; a node continues when V^k - V^{k+1} exceeds
  max(3e-8 Δc, 3e-10); bands of a single node are not reported; the residual is
  max |min(w, Aw - f)| with w = V^k - V^{k+1}. Most of these choices follow the authors'
  [application](https://brdauria.github.io/RatchetingRegionPlot/) (`js/math/solver.js`).
- **Differences from the authors' application.** Policy iteration switches on the PDE
  residual divided by the matrix diagonal (tolerance 1e-15, against an undivided residual
  with 1e-11) and also stops once the residual is at most 1e-10. The linear systems are
  solved by banded LU, and V^c̄ is built from the zeros of the polynomial det F.
- **Λ⁻ and repeated zeros.** The paper gives no algorithm for Λ⁻; it is assembled from
  the zeros of det F with negative real part and their null vectors. The zeros are
  simple for both parameter sets; repeated zeros (Jordan chains) are not implemented.
- **Derivatives.** Second differences use the closed form for the increments of V^c̄. In
  Eq. (8.1), (V₂^c̄)' is analytic and V₁¹ - V₁^c̄ is interpolated linearly between nodes.
- **Figure 8.3 grid.** The paper does not state it; Δx = Δc = 0.025 is used and checked
  against 0.0125.
- **Orientation of the regions.** In Figures 8.1 and 8.3 the Regime 1 policy continues
  below the surplus threshold of a rate and raises the rate above it: at c = 12
  (Figure 8.1) continuation reaches 41.08, and at x = 10 (Figure 8.3(a)) it holds from
  rate 8.78 upward. At c = 11.5 the Regime 2 band next to ruin ends at 0.60 and the
  second band starts at 1.55.
- **Dyadic study.** The continuous-rate value is replaced by the grid value at n = 10;
  sup norms are taken over x in [0, 150]; derivatives are forward differences; κ is the
  largest absolute second difference; L̂ is the largest difference quotient between
  adjacent rates. The Appendix A constant is evaluated with β at the infimum of the
  values admitted by (A.1).

## Not reproduced

Nothing to report: the figures, the table and the numerical statements of Section 8 are
reproduced above.
