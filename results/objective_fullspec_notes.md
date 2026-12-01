# C-scheme: full-follow-up BCE vs horizon-aligned BCE — trace for manuscript

Script: `src/objective_fullspec.py`. Output: `results/objective_fullspec.csv`
(560 rows = 13 landmark tasks × B=5 splits × 2 objectives × 4 deep models;
two-seed prediction averaging, 100 epochs, hidden 32, dropout 0.3, main protocol).

## Contrast (single arm pair)
- `full_event`: BCE on the full-follow-up event indicator (current protocol).
- `horizon_excl`: BCE on I(event within (t0, at]); early-censored training
  samples (event=0, time<at) excluded. Evaluation unchanged: IPCW cumulative
  dynamic AUC at at=t0+horizon.
- Models: DeepSurv (tab), Transformer (tab), GRU-D (mask sequence),
  GRU-plain (value-only sequence). Complete cases only; the missingness axis
  is orthogonal. The reduced pilot (`pilot_objective_sensitivity.py`, B=3,
  one seed, 60 epochs) was a feasibility probe and its numbers are not cited.

## Results
- 560 rows; 28 undefined split cells: AIDS 12-month (all five splits, all four
  models; after excluding early-censored cases the within-horizon label is a
  single class) and HEART 3-year (two splits, all four models).
- 52 scorable task-model cells: median |ΔAUC| = 0.030, 36/52 within ±0.05;
  mean signed gap (horizon − full):
  DeepSurv −0.015, GRU-D −0.032, GRU-plain −0.045, Transformer −0.004.
- Within-task rank correlation between the two objectives: Spearman ρ=0.48.
  Family-level ordering is preserved on dense cohorts; the largest losses are
  recurrent models on sparse late-landmark cells (EPI 730-day: GRU-D −0.211,
  GRU-plain −0.375; EPI 365-day: GRU-D −0.120, GRU-plain −0.135).
- No objective produces a systematic winner; the horizon-aligned target tends
  to cost recurrent models more than tabular heads, consistent with their
  weak identification on small samples.

## Caveats
- Horizon-exclusion drops early-censored rows, so its training set is smaller
  on heavily censored cohorts; the gap mixes target definition with sample size.
- Only four deep BCE-head arms are compared; Cox/RSF/XGBoost use partial
  likelihood / survival trees and are not part of this target contrast.
- AIDS 12-month and HEART 3-year undefined cells are recorded n.d., not imputed.
