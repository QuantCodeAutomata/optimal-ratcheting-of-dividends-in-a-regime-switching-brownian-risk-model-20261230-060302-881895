# Optimal ratcheting of dividends in a regime-switching Brownian risk model

Numerical replication of

> Hansjörg Albrecher, Bernardo D'Auria and Nora Muler (2026).
> *Optimal ratcheting of dividends in a regime-switching Brownian risk model.*
> arXiv:2612.46208v1 [q-fin.MF].

The paper studies dividend payout from a Markov-modulated Brownian surplus when the
dividend rate may never decrease. The paper cites an interactive web application by
B. D'Auria, <https://brdauria.github.io/RatchetingRegionPlot/>, whose solver was
consulted for numerical details that the paper leaves open. No market or external data
is used: all inputs are the model parameters stated in the paper.

## Experiments

| Script | Content | Paper reference |
|---|---|---|
| `exp/exp1.py` | Value function of a constant dividend rate, three solution methods | Section 3, Eqs. (3.3)-(3.5) |
| `exp/exp2.py` | Continuation and action regions on a finite rate grid | Figure 8.1, Section 8 |
| `exp/exp3.py` | Mismatch of second surplus derivatives across a switching boundary | Figure 8.2, Table 8.1, Eq. (8.1) |
| `exp/exp4.py` | Isolated continuation region in the (surplus, rate) plane | Figure 8.3 |
| `exp/exp5.py` | Dyadic rate grids: monotonicity, convergence and derivative bounds | Propositions 7.1 and 7.2 |

Results, the comparison with the paper and all deviations are in
[`results/RESULTS.md`](results/RESULTS.md).

## Usage

Python 3.12, run from the repository root:

```bash
pip install -r requirements.txt
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
```

`./reproduce.sh` runs the same commands in this order. Every experiment runs in its
full configuration; there is no reduced mode. The experiments are deterministic
(no random numbers) and overwrite their files in `results/`.

## Layout

- `src/config.py` - all experiment parameters
- `src/model.py` - regime-switching model
- `src/constant_rate.py` - constant-rate value function
- `src/ratchet.py` - backward recursion over the rate grid (fitted differences, policy iteration)
- `src/diagnostics.py` - regions, bands, connected components, curvature and identity (8.1)
- `src/dyadic.py` - dyadic grids and their bounds
- `src/plotting.py`, `src/report.py` - figures and result files
- `exp/` - experiment scripts; `tests/` - pytest suite
- `data/` - empty package: the paper uses no data set
