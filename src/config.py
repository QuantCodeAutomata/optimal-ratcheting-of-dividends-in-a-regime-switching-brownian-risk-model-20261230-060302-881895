"""Experiment parameters. Section, equation and figure numbers refer to the paper."""

from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"  # output directory of the experiments
VERDICT_CLOSE = 0.10  # relative gap up to which a value counts as reproduced (comparison rule)
VERDICT_MATERIAL = 0.50  # relative gap above which a value counts as not reproduced (comparison rule)

# --- Exp 1: constant-rate value function (paper Section 3, Eqs. (3.3)-(3.5)) ---
EXP1_SET1_MU = (11.0, 38.0)  # surplus drift per regime, surplus units per time (Figure 8.1)
EXP1_SET1_SIGMA = (4.0, 1.5)  # surplus volatility per regime (Figure 8.1)
EXP1_SET1_R = (0.04, 0.04)  # discount rate per regime, 1/time (Figure 8.1)
EXP1_SET1_Q12 = 0.30  # switching intensity regime 1 -> 2, 1/time (Figure 8.1)
EXP1_SET1_Q21 = 0.023  # switching intensity regime 2 -> 1, 1/time (Figure 8.1)
EXP1_SET1_C_BAR = 20.0  # maximum dividend rate, surplus units per time (Figure 8.1)
EXP1_SET2_MU = (11.0, 80.0)  # surplus drift per regime (Figure 8.3)
EXP1_SET2_SIGMA = (2.6, 1.2)  # surplus volatility per regime (Figure 8.3)
EXP1_SET2_R = (0.04, 0.04)  # discount rate per regime, 1/time (Figure 8.3)
EXP1_SET2_Q12 = 0.30  # switching intensity 1 -> 2, 1/time (Figure 8.3)
EXP1_SET2_Q21 = 0.023  # switching intensity 2 -> 1, 1/time (Figure 8.3)
EXP1_SET2_C_BAR = 13.0  # maximum dividend rate (Figure 8.3)
EXP1_X_MAX = 150.0  # right end of the evaluation grid, surplus units (not specified in the paper)
EXP1_X_STEP = 0.1  # evaluation grid spacing, surplus units (not specified in the paper)
EXP1_X_LIMIT_CHECK = 2000.0  # surplus at which the limit c rho is checked (not specified in the paper)
EXP1_BVP_X_MAX = 1000.0  # truncation point of the boundary-value solve (not specified in the paper)
EXP1_BVP_TOL = 1e-9  # relative residual tolerance of solve_bvp (not specified in the paper)
EXP1_REPORT_X = (0.0, 0.5, 1.0, 5.0, 10.0, 50.0, 150.0)  # surplus points listed in the value table

# --- Numerical scheme shared by Exps 2-5 (paper Section 8) ---
SURPLUS_BUDGET = 160.0  # largest admissible right boundary of the grid (not specified in the paper)
TAIL_SLOPE_MARGIN = 1e-6  # tail check requires (V^c_bar)' <= 1 - margin (not specified in the paper)
HORIZON_GROWTH = 0.16  # relative extension of the grid when the boundary check fails (not specified)
POLICY_SWITCH_TOL = 1e-15  # continue iff scaled PDE branch is below the obstacle branch by this (not specified)
POLICY_STOP_RESIDUAL = 1e-10  # complementarity residual accepted as converged (not specified in the paper)
POLICY_MIN_ITERATIONS = 600  # lower bound on the policy-iteration cap per rate level (not specified)
CONTACT_TOL_PER_DC = 3e-8  # continuation iff V^k - V^{k+1} > max(this * dc, floor) (not specified)
CONTACT_TOL_FLOOR = 3e-10  # floor of the contact tolerance, value units (not specified in the paper)
MIN_BAND_NODES = 2  # shortest run of continuation nodes reported as a band (not specified)
RESIDUAL_BOUND = 1e-9  # bound on the discrete complementarity residual (paper Section 8)
PAPER_MAX_RIGHT_BOUNDARY = 126.45  # largest right boundary reported for Figure 8.1 data (Section 8)

# --- Exp 2: continuation and action regions (paper Figure 8.1) ---
EXP2_MU = (11.0, 38.0)  # drift per regime (Figure 8.1)
EXP2_SIGMA = (4.0, 1.5)  # volatility per regime (Figure 8.1)
EXP2_R = (0.04, 0.04)  # discount rate per regime, 1/time (Figure 8.1)
EXP2_Q12 = 0.30  # switching intensity 1 -> 2, 1/time (Figure 8.1)
EXP2_Q21 = 0.023  # switching intensity 2 -> 1, 1/time (Figure 8.1)
EXP2_C_MIN = 11.5  # lowest dividend rate c_1 (Figure 8.1)
EXP2_C_MAX = 20.0  # highest dividend rate c_bar (Figure 8.1)
EXP2_DX = 0.025  # surplus spacing (Figure 8.1)
EXP2_DC = 0.025  # rate spacing (Figure 8.1)
EXP2_TABLE_RATES = (11.5, 12.0, 12.5, 14.0, 16.0, 18.0, 19.975)  # rates listed in the band table
EXP2_PLOT_X_MAX = (140.0, 14.0)  # surplus axis limit of the two panels (Figure 8.1)
EXP2_READING_TOL = 0.05  # precision of values read from the figures, surplus or rate units
EXP2_PAPER_ALTERNATION_POINTS = (1.6, 13.1)  # ends of the second Regime 2 band at c = 11.5 (Section 8)
# Continuation intervals read from the vector paths of Figure 8.1, surplus units:
# (rate, Regime 1 intervals, Regime 2 intervals), at the rates of EXP2_TABLE_RATES.
EXP2_PAPER_BANDS = (
    (11.5, ((0.0, 36.56),), ((0.0, 0.60), (1.55, 13.06))),
    (12.0, ((0.0, 41.08),), ((0.0, 0.60), (3.30, 12.64))),
    (12.5, ((0.0, 45.91),), ((0.0, 0.60), (7.51, 10.84))),
    (14.0, ((0.0, 61.46),), ((0.0, 0.60),)),
    (16.0, ((0.0, 82.26),), ((0.0, 0.63),)),
    (18.0, ((0.0, 102.37),), ((0.0, 0.68),)),
    (19.975, ((0.0, 120.95),), ((0.0, 0.75),)),
)

# --- Exp 3: second-derivative mismatch (paper Figure 8.2, Table 8.1, Eq. (8.1)) ---
EXP3_RATE = 11.5  # dividend rate at which the curvature is examined (Section 8)
EXP3_REGIME = 2  # regime (1-based) with the examined boundary (Section 8)
EXP3_BOUNDARY_GUESS = 13.08  # approximate right end of the second continuation band (Section 8)
EXP3_GRIDS = (  # (dx, dc) pairs (Table 8.1)
    (0.025, 0.025),
    (0.0125, 0.025),
    (0.0125, 0.0125),
    (0.00625, 0.0125),
    (0.00625, 0.00625),
)
EXP3_SAMPLE_OFFSET_CELLS = 1.5  # distance of the sampling points from the boundary, units of dx (Table 8.1)
EXP3_FIGURE_X_RANGE = (12.7, 13.4)  # surplus window of Figure 8.2
EXP3_PAPER_BOUNDARY = (13.06250, 13.08125, 13.08125, 13.08438, 13.08438)  # Table 8.1
EXP3_PAPER_CURV_CONT = (-0.00651, -0.00646, -0.00646, -0.00645, -0.00645)  # Table 8.1
EXP3_PAPER_CURV_ACT = (-0.01301, -0.01301, -0.01301, -0.01301, -0.01301)  # Table 8.1
EXP3_PAPER_IDENTITY = 0.00651  # right side of Eq. (8.1) divided by sigma_2^2 / 2 (Section 8)
EXP3_PAPER_CURV_GAP = 0.0065  # difference of the one-sided curvature estimates (Section 8)
# (x, second derivative) end points of the two curves, read from the vector paths of Figure 8.2.
EXP3_PAPER_FIGURE_POINTS = ((12.7, -0.006927), (13.025, -0.006509), (13.1, -0.013009), (13.4, -0.012871))

# --- Exp 4: island continuation region (paper Figure 8.3) ---
EXP4_MU = (11.0, 80.0)  # drift per regime (Figure 8.3)
EXP4_SIGMA = (2.6, 1.2)  # volatility per regime (Figure 8.3)
EXP4_R = (0.04, 0.04)  # discount rate per regime, 1/time (Figure 8.3)
EXP4_Q12 = 0.30  # switching intensity 1 -> 2, 1/time (Figure 8.3)
EXP4_Q21 = 0.023  # switching intensity 2 -> 1, 1/time (Figure 8.3)
EXP4_C_MIN = 8.0  # lowest dividend rate (Figure 8.3)
EXP4_C_MAX = 13.0  # highest dividend rate (Figure 8.3)
EXP4_DX = 0.025  # surplus spacing (not specified for Figure 8.3; value of the authors' application)
EXP4_DC = 0.025  # rate spacing (not specified for Figure 8.3; value of the authors' application)
EXP4_PLOT_X_MAX = (45.0, 9.0)  # surplus axis limit of the two panels (Figure 8.3)
EXP4_READING_TOL = 0.05  # precision of values read from the figures, surplus or rate units
EXP4_REFINED_DX = 0.0125  # surplus spacing of the grid-sensitivity run (not specified in the paper)
EXP4_REFINED_DC = 0.0125  # rate spacing of the grid-sensitivity run (not specified in the paper)
# Island read from the vector paths of Figure 8.3(b): (x, (lower c, upper c)); () = no continuation.
EXP4_PAPER_ISLAND = (
    (0.5, (9.48, 10.58)),
    (1.0, (9.18, 11.28)),
    (2.0, (9.35, 11.85)),
    (4.0, (10.33, 12.33)),
    (6.0, (11.10, 12.45)),
    (7.0, (11.50, 12.35)),
    (8.0, ()),
)
# Regime 2 continuation intervals at fixed rates, read from Figure 8.3(b).
EXP4_PAPER_SECTIONS = (
    (9.5, ((0.0, 0.14), (0.49, 2.26))),
    (10.0, ((0.0, 0.14), (0.39, 3.26))),
    (11.0, ((0.0, 0.14), (0.71, 5.71))),
    (12.0, ((0.0, 0.14), (2.39, 7.56))),
)
# Figure 8.3(a): (x, rate above which Regime 1 continues and below which it acts).
EXP4_PAPER_REGIME1_X = ((10.0, 8.78), (20.0, 10.95), (30.0, 12.08))
# Figure 8.3(a): (rate, surplus threshold of Regime 1).
EXP4_PAPER_REGIME1_THRESHOLDS = ((8.0, 8.37), (9.0, 10.54), (10.0, 14.22), (11.0, 20.34), (12.0, 29.23), (12.975, 39.35))
EXP4_PAPER_REGIME1_ALL_ACTION_X = 40.0  # Regime 1 acts at every rate from this surplus on (Figure 8.3(a))

# --- Exp 5: dyadic rate grids (paper Propositions 2.4, 7.1, 7.2 and Appendix A) ---
EXP5_LEVELS = (1, 2, 3, 4, 5, 6, 7, 8)  # dyadic levels n with delta_n = (c_bar - c_min) / 2^n
EXP5_REFERENCE_LEVEL = 10  # level used in place of the continuous-rate value (not specified)
EXP5_DX = 0.025  # surplus spacing (value of Figure 8.1)
EXP5_X_MAX = 150.0  # right end of the window of the sup norms, surplus units (not specified)
EXP5_MONOTONE_TOL = 1e-8  # tolerated round-off in V_n <= V_{n+1} (not specified in the paper)
