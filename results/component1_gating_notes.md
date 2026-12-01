# Component 1: pre-study power gating — trace for manuscript

Script: `src/regime_gating.py`. Outputs:
- `results/regime_gating_repeats.csv` (714 repeat-level rows: cox, rsf, gru, robust=max(cox,rsf), events)
- `results/regime_gating_cells.csv` (72 cells: B_valid, mean_events, robust, gru, mean_diff, diff_sd, 95% CI, gate)

## Design
Grid: 3 cohorts (PBC2 landmark 0, AIDS landmark 6, HEART landmark 1) ×
n ∈ {100, 150, 200, 250} × rate ∈ {0, 0.3, 0.4, 0.5, 0.6, 0.7} × B=10 repeats.
Per repeat: robust = max(Cox, RSF); DL arm = GRU-D; paired difference
d_r = robust − GRU-D.

## Gate definitions (pre-specified)
- **event-starved**: fewer than 3 valid repeats, or mean events < 15.
- **resolvable**: paired 95% t-based CI of mean d excludes 0 (a family-level
  recommendation is detectable at this sample size / missingness).
- **indeterminate**: CI includes 0; no robust-vs-recurrent preference can be
  claimed from this cell (low event count and/or small effect relative to
  split noise).

## Results (72 cells)
- 53 resolvable (73.6%), 19 indeterminate (26.4%), 0 event-starved.
- PBC2: 24/24 resolvable.
- HEART: 22/24 resolvable; the two indeterminate cells are n=100, rate 0 and 0.3
  (19.6 mean events, B_valid=9).
- AIDS: 7/24 resolvable; indeterminate cells concentrate at n=100 (6/6),
  n=250 (6/6), with mixed cells at n=150 and n=200. AIDS indeterminate gaps
  are small (mean d 0.001–0.100) and the CI crosses 0; this is a power/noise
  verdict, not evidence that GRU-D matches the robust baselines.
- Resolvable cells: median paired gap 0.248 AUC (range 0.063–0.357).
- No cell fell below the 15-event threshold; minimum mean events = 19.6.

## Caveats
- Gate compares best statistical/tree baseline against GRU-D only; XGBoost,
  DeepSurv, Transformer and DDH are not part of this pre-study contrast.
- Split noise within a repeat is the same 70/30 permutation protocol; the
  95% CI uses B=10 repeat-level differences.
- Indeterminate means "not resolvable in this grid", not "equivalent";
  equivalence would require a pre-specified margin test.
