# Reproducibility verification (v0.1.0, 2026-11-22)

Environment: Python 3.12, torch 2.14.0+cpu, scikit-survival, lifelines, xgboost 3.4.1.
Install verified from a clean virtual environment using the distributed source zip
(`pip install <repo>`) and the prebuilt wheel; `smartsurv list-models`,
`smartsurv list-cohorts`, single-cell runs and `pytest tests/test_smoke.py` all pass.

## Archive layout and environment lock

- `results/split_manifest.csv` exports the exact train/test membership for the 70
  main-grid task-repeat splits (23,255 patient rows), including row index, time and
  event indicator. An external implementation can therefore reuse the archived
  partitions without reconstructing the permutation code.
- `requirements-lock.txt` pins the full installed environment used for the fresh
  checks below.
- `results/benchmark_all9_lm.csv` remains the archived split-level AUC reference.
- `results/deep_repro_audit.csv` records the fresh-package rerun of the PBC2
  landmark-0 60% MNAR cell used for the three-arm deep tolerance check (Table S34).
  The current package reproduced DeepSurv and Transformer mean AUCs within 0.005,
  but GRU-D differed by −0.117 mean AUC (per-split maximum 0.225). This is the
  observed tolerance, not a bit-level guarantee.
- `results/gate_design_summary.csv` and `results/gate_replication_summary.csv`
  hold the design-stage MDD/repeat calculation and the independent-seed label
  comparison: 49 of 72 labels matched (68.1%), with 69.8% of originally
  resolvable and 63.2% of originally indeterminate cells retained.
- Targeted protocol sensitivities are separate independent batches, not
  replacements for the archived main-grid reference values:
  `results/imputation_trainfold_sensitivity.csv` (PBC2 train-fold refit, 270
  repeat-level rows), `results/imputation_trainfold_summary.csv` (54
  model-landmark cells), and `results/imputation_sensitivity_model_summary.csv`
  (Table S32 model-level aggregation);
  `results/mar_true_model_panel.csv` (covariate-dependent MAR_true, 300
  repeat-level rows), `results/mar_true_vs_pseudo_summary.csv` (60 cells), and
  `results/mar_true_model_summary.csv` (Table S14 model-level aggregation).
  `src/sensitivity_imputation_mar.py` generates the two panels, and
  `src/sensitivity_summary.py` merges them with archived baselines. The two
  panels are regenerated independently with
  `python src/sensitivity_imputation_mar.py --task impute` and
  `python src/sensitivity_imputation_mar.py --task mar_true`; the summary CSVs
  are regenerated with `python src/sensitivity_summary.py`.

## Verified cells

Deterministic tabular arms (`cox`, `cox_en`, `rsf`, `xgb`) were re-run over the full
main grid (5 cohorts × landmarks × full / MNAR 0.4 / MNAR 0.6 × 5 splits, 168 cells)
and compared split-by-split against the archived CSVs. Maximum |ΔAUC| across all
168 cells is **0.0000** (exact per-split reproduction). Representative cells:

| Cohort | Landmark | Setting | Model | Fresh mean AUC | Archived mean AUC | Match |
|---|---|---|---|---|---|---|
| PBC2 | 0 | full 0 | cox | 0.8905 | 0.8905 | exact per-split |
| PBC2 | 0 | missing 0.4 | cox | 0.8865 | 0.8865 | exact per-split |
| PBC2 | 0 | missing 0.6 | cox | 0.8622 | 0.8622 | exact per-split |
| PBC2 | 0 | missing 0.4 | rsf | 0.8643 | 0.8643 | exact per-split |
| PBC2 | 0 | missing 0.6 | rsf | 0.8567 | 0.8567 | exact per-split |
| CSL | 0 | full 0 | xgb | 0.6584 | 0.6584 | exact per-split |
| EPI | 0 | full 0 | cox_en | 0.5718 | 0.5718 | exact per-split |
| AIDS | 6 | missing 0.6 | cox | 0.7055 | 0.7055 | exact per-split |
| HEART | 1 | missing 0.6 | cox | 0.5386 | 0.5386 | exact per-split |
| CSL | 0 | missing 0.6 | cox | 0.7108 | 0.7108 | exact per-split |
| EPI | 0 | missing 0.6 | cox | 0.6672 | 0.6672 | exact per-split |

## Root cause and fix (MNAR 0.6 tabular masks)

The archived driver consumed one shared per-split `numpy.random.default_rng(2026+r)`
stream in the order: permutation split → tabular MNAR 0.4 mask → sequence MNAR 0.4 →
sequence MNAR 0.6 → tabular MNAR 0.6 mask. The packaged runner initially nested the
loop by setting (tabular 0.4 → sequence 0.4 → tabular 0.6 → sequence 0.6), so the
tabular 0.6 mask was drawn one sequence-stream earlier than in the archive; the 0.6
mask realization was shifted while the split itself and the 0.4 mask were unchanged.

The fix pre-generates every tabular pair and sequence tensor in the archived
consumption order inside the per-split context; models read the cached artifacts and
no longer draw from the shared stream. After the fix, all four deterministic tabular
arms reproduce the archived split-level values exactly.

## Remaining reproducibility limits

- **Fresh-package deep audit scope** (`deepsurv`, `trans`, `gru`) is limited to the
  PBC2 landmark-0 60% MNAR cell in `deep_repro_audit.csv`. GRU-plain and
  Dynamic-DeepHit were not rerun in this audit; their archived values remain in the
  archived CSVs but are not part of Table S34. The original
  `benchmark_all9_lm.csv` driver is not preserved in `src/`, and the archived deep
  driver re-drew the sequence tensor inside each of the two averaging seeds (extra
  shared-stream consumption), whereas the package caches one tensor per setting.
  Audited PBC2 landmark-0 MNAR 0.6 mean-AUC differences (fresh − archived):

  | Model | Archived | Fresh | Mean difference | Maximum absolute difference |
  |---|---|---|---|---|
  | deepsurv | 0.864 | 0.859 | −0.0046 | 0.0228 |
  | trans | 0.742 | 0.738 | −0.0041 | 0.0149 |
  | gru | 0.700 | 0.583 | −0.1172 | 0.2250 |

- Deep models average two initializations and are not bit-reproducible across BLAS /
  thread configurations; treat deep-arm agreement as within small-split training
  variance.
- The archived main-grid CSVs in `results/` remain the reference values cited for
  Tables 2-3 and the main-grid supplementary tables. The train-fold imputation
  (Table S32) and covariate-dependent MAR_true (Table S14) sensitivity CSVs are
  separate targeted batches and should be cited only for those supplementary checks.
  Before citing any other new
  numbers produced by this package, regenerate the full grid with
  `smartsurv run --role main --out results/run_main.csv` and use that file, not a mix
  of archived and regenerated tables.
