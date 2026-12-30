# Repository guide

## What this implements

The numerics of Albrecher, D'Auria and Muler (2026), *Optimal ratcheting of dividends
in a regime-switching Brownian risk model* (arXiv:2612.46208v1): the constant-rate
value function (Section 3), the finite rate-grid problem (Eq. (5.1)), Figures 8.1-8.3,
Table 8.1, identity (8.1) and the dyadic approximation of Propositions 7.1 and 7.2.

## Layout

- `src/` - flat library modules; `src/config.py` holds all experiment parameters
- `exp/` - `exp1.py` ... `exp5.py`, the experiment scripts
- `tests/` - pytest suite
- `results/` - aggregate tables, metric files, static figures and `RESULTS.md`
- `data/` - empty package: the paper uses no data set

Regimes are 0-based in the code (index 0 is the paper's Regime 1). Arrays over surplus
nodes have shape `(nodes, regimes)`, with node `j` at surplus `j * dx`.

## Commands

Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
./reproduce.sh
```

No test needs market data, so both pytest commands run the same suite. Each
experiment command runs the full configuration used in the results.

## Conventions

- Parameters only in `src/config.py`, each with its meaning and source in the paper.
- The paper uses no external data. Any data access would go through `data/`; API keys
  belong only in an uncommitted `.env`.
- Tests check properties stated in the paper (signs, limits, orderings, geometry) on
  small or coarse grids.
- No random numbers are used; reruns are deterministic.
- A rerun overwrites the files in `results/`. The numbers and verdicts in
  `results/RESULTS.md` are written by hand and must be checked against the new files.
