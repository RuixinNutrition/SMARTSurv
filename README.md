# SMARTSurv

Installable benchmark harness for **landmark dynamic survival prediction under
longitudinal missingness**, evaluated on five public cohorts (PBC2, AIDS ACTG 175,
cirrhosis CSL, epilepsy EPI, heart-valve HEART). The package fixes the protocol,
data adapters, model interface, metrics and CLI; third-party models register through
a single decorator and run under the identical evaluation setup.

## Install

```bash
pip install -e .            # editable local install (provides the `smartsurv` command)
# or without installing: PYTHONPATH=. python -m smartsurv.cli ...
```

Dependencies are listed in `pyproject.toml`; `SurvSet` is an optional fallback for
CSL/EPI (local CSVs are bundled under `data/` and `smartsurv/data/`).

## Quick start

```bash
# list registered models and loaded cohorts
smartsurv list-models
smartsurv list-cohorts

# one cell: PBC2, landmark 0, complete data, Cox, all five fixed splits
smartsurv run --cohort PBC2 --landmark 0 --setting full --model cox --out one.csv

# note: `--setting full` runs the complete-data cell only; `--setting missing`
# runs the injected-missingness cells at both rates. There is no implicit
# "all settings" default — always name the setting you want.

# main-model grid over all cohorts (complete + MNAR 0.4/0.6), split-level long table
smartsurv run --role main --out results/run_main.csv

# supplementary arms only, aggregated to cell-level mean AUC over splits
smartsurv run --role supp --aggregate --out results/run_supp.csv
```

## Layout

```
smartsurv/
  datasets.py    cohort adapters → long/idf protocol dict
  protocol.py    landmark cohort, missingness injection, split, imputation, scaling, seq tensors
  metrics.py     cumulative/dynamic AUC, Brier score, calibration ICI
  models/
    base.py      SurvivalModel interface + TaskContext
    registry.py  name → class registry (`@register`)
    tabular.py   Cox, Cox-EN, RSF, XGBoost, DeepSurv, Transformer + five supplementary arms
    sequence.py  GRU-D, GRU-plain, landmark-adapted Dynamic-DeepHit
  runner.py      grid evaluation, long-table output, repeat-level aggregation
  cli.py         `smartsurv` command-line interface
examples/
  new_model.py   template for submitting a tabular or sequence model
tests/
  test_smoke.py  one-cell smoke test
data/            bundled public cohort CSVs (five cohorts)
src/             archived analysis scripts, CHARLS cohort build and external-validation scripts
results/         archived fixed-seed tables, split manifest and sensitivity outputs
```

## Models

Main ranking arms (9): `cox`, `cox_en`, `rsf`, `xgb`, `deepsurv`, `trans`,
`gru` (GRU-D), `gru_plain`, `ddh` (Dynamic-DeepHit).

Supplementary arms (5, not in the main ranking): `aft_weibull`, `aft_lognormal`,
`aft_loglogistic`, `sksurv_gbm`, `extra_trees`.

## Fixed protocol

- `SEED = 2026`; split `r` uses `numpy.random.default_rng(2026+r)`, 70/30
  permutation; deep models average two initializations (`r*10 + s`, `s ∈ {0,1}`).
- Complete fold: train-median fill, `StandardScaler` fit on the train split.
- Missing fold: MNAR injection into last-value biomarkers, KNN (`k=3`) imputation,
  then a fresh scaler fit on the imputed train split; sequence models receive the
  value + observed-mask channels without imputation.
- Deep models: 100 epochs, hidden 32, dropout 0.3, Adam 1e-3 / weight decay 1e-4,
  BCE event loss; no inner tuning (small samples make inner-CV argmax unreliable).
- Metric: cumulative/dynamic AUC at the horizon, truncated to the 95th percentile of
  train-split event times; Brier and ICI available in `smartsurv.metrics`.

## Adding a model

Implement the interface and decorate the class — see `examples/new_model.py`:

```python
from smartsurv.models.registry import register
from smartsurv.models.base import SurvivalModel, TaskContext

@register("my_model", family="tabular", role="supp")
class MyModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext): ...
    def risk(self, Xte): ...
```

Then `smartsurv run --model my_model` picks it up automatically.

## Output schema

Split-level long table:

| column | meaning |
|---|---|
| `dataset` | cohort key |
| `landmark` | landmark time `t0` |
| `setting` | `full` or `missing` |
| `mechanism` | `-` / `MCAR` / `MAR` (legacy patient-heterogeneous arm) / `MNAR` |
| `rate` | missingness rate |
| `model` | registered model name |
| `repeat` | split index 0 … B-1 |
| `auc` | time-dependent AUC (NaN on failure) |

`smartsurv.runner.aggregate(df)` averages over `repeat` to the cell level reported in
the paper.

## Data and provenance

- `data/` bundles all five cohorts (PBC2, AIDS, HEART, CSL, EPI) as CSVs with the
  original patient identifiers removed and the original variable names preserved;
  `SurvSet>=0.2.11` is an optional fallback (`pip install -e .[survset]`).
  Provenance and citation obligations for each cohort are listed in `DATA_SOURCES.md`.
- CHARLS external replication: the cohort-build and frozen/refit/subsample/multi-wave
  scripts are in `src/` (`build_charls_cohort.py`, `benchmark_external_charls*.py`,
  `benchmark_charls_sensitivity.py`) and the aggregate results are in `results/`
  (`external_charls_*.csv`, `charls_*.csv`). The participant-level CHARLS CSVs are
  **not** bundled: CHARLS is distributed under its own data-use agreement (PKU), so
  obtain a registered copy and rebuild with `python src/build_charls_cohort.py`.
  `smartsurv list-cohorts` reports CHARLS as not bundled until those files are present.
- `src/` contains archived analysis scripts and targeted sensitivity scripts;
  `results/` contains the archived fixed-seed tables used in the manuscript. The
  PBC2 train-fold imputation and covariate-dependent MAR_true panels are separate
  supplementary batches (`imputation_trainfold_sensitivity.csv`,
  `mar_true_model_panel.csv` and their summary CSVs); see `REPRODUCIBILITY.md` for the
  cell-by-cell verification: deterministic tabular arms reproduce the archived
  split-level values exactly; sequence deep arms under missingness carry the limits
  noted there. The archived main-grid CSVs remain the reference values cited for the
  primary tables.

## License

Code: MIT (see `LICENSE`). Data: the bundled cohorts remain subject to the terms of
their original publications (R `JM`/`joineR` ecosystem; SurvSet); CHARLS is under its
own data-use agreement. See `DATA_SOURCES.md`.


## Reproducibility check

A single cell should finish in seconds to a few minutes. Deterministic tabular arms
reproduce the archived split-level values to machine precision; see
`REPRODUCIBILITY.md` for the deep-arm agreement bounds, including sequence arms under
missingness:

```bash
smartsurv run --cohort PBC2 --landmark 0 --setting full --model cox --out /tmp/one.csv
python -m pytest tests/test_smoke.py -q
```

## Citation

If you use this software, cite the article and the archived release. Machine-readable
metadata are in `CITATION.cff` (software) and `.zenodo.json` (archive record).

## License

MIT (see `LICENSE`). The bundled cohorts remain subject to the terms of their original
publications; see `DATA_SOURCES.md`.
