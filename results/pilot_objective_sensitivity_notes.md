# Pilot: training-target sensitivity — feasibility notes (internal, NOT for manuscript)

Script: `src/pilot_objective_sensitivity.py`
Output: `results/pilot_objective_sensitivity.csv` (504 rows; 14 tasks × 3 folds × 3 objectives × 4 deep arms)
Protocol: B=3, 1 seed, 60 epochs, complete cases only. This is a noise-level probe,
not a reportable experiment. Numbers below must NOT be quoted in the paper.

## Objectives compared (same splits / features / architecture / seed)
- `full_event`: BCE on full-follow-up event indicator (current main protocol).
- `horizon_excl`: BCE on I(event in (t0, t0+h]); early-censored training samples dropped.
- `horizon_ipcw`: same horizon label; early-censored kept with weight 1/G(at) (KM, clipped [0.05, 1/10]).
Evaluation unchanged: IPCW cumulative dynamic AUC at at=t0+h.

## Early-censoring share (e=0, t<at), at-risk cohort
| Cohort | landmarks | early share |
|---|---|---|
| PBC2 | 0/1/2 | 0.3% / 2.8% / 4.0% |
| AIDS | 6/12 | 55.2% / 86.8% |
| HEART | 1/2/3 | 11.0% / 19.4% / 28.6% |
| CSL | 0/1/2 | 10.1% / 9.9% / 10.4% |
| EPI | 0/365/730 | 9.8% / 23.7% / 29.2% |

## Readout (56 task-model cells)
- Fold-level SD (median): full 0.061, excl 0.061, ipcw 0.072.
- Median |ΔAUC| vs full: excl 0.030, ipcw 0.044; ipcw vs excl 0.023.
- Cells with |Δ| > 2× fold noise: excl 8/56, ipcw 12/56, ipcw-vs-excl 6/56.
- Mean AUC across all cells: full 0.621, excl 0.588, ipcw 0.561.
- Ranks: a few cells move 2–3 places across objectives, but no consistent direction
  and no arm wins under one objective systematically. Most moves sit inside the noise band.

## Caveats / known artifacts in this pilot
- HEART t0=3 repeat=2: whole fold NA (risk set too few events for dynamic AUC).
- t0=0 sequence arms: no visit history inside the window → near-constant predictions
  (gru_d / gru_plain identical across objectives on CSL t0=0, EPI t0=0).
- Horizon-label drop mixes two effects: narrower time window (fewer, rarer events to
  learn) AND censoring handling; cannot attribute the AUC drop to censoring alone.
- AIDS t0=12: 87% early-censored; IPCW weights hit the 10× cap and are unstable.
- Single seed / 3 folds / 60 epochs: variance is larger than the main protocol
  (5 folds × 2 seeds × 100 epochs).

## Verdict
No strong, systematic rank flip. The axis currently reads as a robustness check, not
a stand-alone contribution. If reported, it must be re-run at main-protocol spec first;
do not cite pilot numbers.
