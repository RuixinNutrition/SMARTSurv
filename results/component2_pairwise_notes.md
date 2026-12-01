# Component 2: pairwise Wilcoxon + Holm — trace for manuscript

Scripts: `src/rank_pairwise.py`, `src/plot_figure2_pairwise.py`.
Inputs: `results/benchmark_all9_lm.csv` (5-fold archive; task-level mean over folds).
Outputs:
- `results/pairwise_wilcoxon_complete.csv`, `results/pairwise_wilcoxon_mnar60.csv`
  (36 pairs each: mean AUC diff, raw Wilcoxon p, Holm p, significance flag)
- `results/pairwise_wilcoxon_summary.csv`
- `results/task_matrix_complete.csv`, `results/task_matrix_mnar60.csv`
- `results/Figure2_pairwise_heatmap.png` (promoted to root `Figure2_CD_diagram.png`)
- `results/Figure2_pairwise_linkage.png` (draft, cliques; not used in manuscript)

## Method (replaces Nemenyi post-hoc)
- Friedman omnibus retained: complete χ²=35.47, MNAR60 χ²=41.11, df=8, P<0.001 both.
- Post-hoc: pairwise Wilcoxon signed-rank over the 13 task-level AUCs per model pair,
  two-sided; Holm family-wise correction over 36 pairs.
- Rationale: Nemenyi CD depends on the evaluated pool and is not recommended for
  pairwise inference (Benavoli et al., JMLR 2016); paired Wilcoxon + Holm is the
  recommended conservative alternative.

## Significant pairs (Holm p<0.05)

### Complete data (5/36)
| Pair | mean AUC diff | p_raw | p_holm |
|---|---|---|---|
| Cox > DDH | +0.114 | 0.0002 | 0.0088 |
| RSF > XGBoost | +0.090 | 0.0002 | 0.0088 |
| DeepSurv > DDH | +0.106 | 0.0005 | 0.0166 |
| Cox > XGBoost | +0.107 | 0.0005 | 0.0166 |
| DeepSurv > XGBoost | +0.099 | 0.0005 | 0.0166 |

### 60% MNAR (8/36)
| Pair | mean AUC diff | p_raw | p_holm |
|---|---|---|---|
| Cox > XGBoost | +0.101 | 0.0002 | 0.0088 |
| RSF > XGBoost | +0.088 | 0.0005 | 0.0171 |
| DeepSurv > XGBoost | +0.090 | 0.0005 | 0.0171 |
| Cox-EN > XGBoost | +0.099 | 0.0005 | 0.0171 |
| DeepSurv > DDH | +0.110 | 0.0007 | 0.0234 |
| Cox-EN > DDH | +0.120 | 0.0012 | 0.0378 |
| Cox-EN > GRU-plain | +0.060 | 0.0012 | 0.0378 |
| Cox > DDH | +0.121 | 0.0017 | 0.0496 |

## Notes for text revision
- Top-4 clique {Cox, Cox-EN, DeepSurv, RSF} remains pairwise non-significant in
  both settings.
- The Transformer never reaches a Holm-significant contrast in either setting.
- GRU-D vs GRU-plain: p_holm = 1.000 both settings (rank gap 0.08), mask channel
  shows no detectable discrimination gain.
- Low power: n=13 tasks; most pairs remain unresolved. Report this as descriptive,
  same caveat as before (tasks share patients within cohorts).
- Old Nemenyi CD=3.33 language must be removed from Methods, Results, Table 4 note,
  Figure 2 caption, and Limitations.
