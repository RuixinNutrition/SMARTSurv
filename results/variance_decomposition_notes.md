# Variance decomposition — results for manuscript (internal trace)

Script: `src/variance_decomposition.py`; outputs in `results/`.
Zero retraining: uses existing 5-fold archives only. Fold = row position within
task–model–condition group.

## Main panel (`benchmark_all9_lm.csv`)
- 1,863 valid rows, 378 cells; grand mean AUC 0.642, overall SD 0.152.
- Within-cell fold-replicate SS = 30.5% of total SS; median cell SD 0.072 (mean 0.083).
- Between-cell SS (69.5%) split by Type-II SS:

| Term | % between | % total | p |
|---|---|---|---|
| Cohort | 84.73 | 34.25 | <0.001 |
| Model | 5.13 | 2.07 | <0.001 |
| Model × cohort | 4.07 | 1.65 | <0.001 |
| Landmark within cohort | 0.82 | 0.33 | 0.229 |
| Missingness condition (full / MNAR40 / MNAR60) | 0.19 | 0.08 | 0.0035 |
| Model × condition | 0.11 | 0.04 | 0.979 |
| Residual cell interaction | 4.95 | 2.00 | — |

## Mechanism panel (`benchmark_deep2_mech.csv`)
- 900 rows, 180 cells; grand mean 0.638, overall SD 0.132.
- Within-cell noise = 31.2% of total SS; median cell SD 0.064.
- Between-cell split:

| Term | % between | % total | p |
|---|---|---|---|
| Cohort | 56.47 | 7.77 | <0.001 |
| Model | 15.67 | 2.16 | <0.001 |
| Missingness mechanism (MCAR/MAR/MNAR) | 1.30 | 0.18 | 0.022 |
| Missingness rate (0.4/0.6) | 0.16 | 0.02 | 0.321 |
| Model × mechanism | 0.40 | 0.06 | 0.991 |
| Residual | 25.99 | 3.58 | — |

## Defensible talking points
1. Cohort heterogeneity is the dominant source of AUC variation; model choice is
   secondary; model × cohort interaction is material.
2. Missingness condition/mechanism explain <2% of between-cell SS; model rankings
   do not interact materially with missingness (model × condition p=0.98;
   model × mechanism p=0.99).
3. Fold-replicate noise accounts for ~30% of total SS (median within-cell SD 0.064–0.072),
   which motivates power-aware gating (component 1) and pairwise-corrected rank inference
   (component 2).

## Scope caveats (do not overclaim)
- Main panel condition axis: full vs MNAR 0.4/0.6 only; MCAR/MAR arms live in the
  mechanism panel (6 arms, one landmark per cohort).
- Fold index is reconstructed from archive row order; deep arms already average two seeds.
- Type-II SS on unbalanced cells (HEART t0=3 has 2 valid folds).
