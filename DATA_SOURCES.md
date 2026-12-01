# Cohort provenance

All five cohorts are public, de-identified secondary data. No new patient data were
collected. The CSVs in `data/` keep the original variable names and the original
patient identifiers replaced by sequential integer ids.

| Cohort | Content | Source used here | Original publication / package |
|---|---|---|---|
| PBC2 | Primary biliary cholangitis, 312 patients, 140 events | `data_pbc2.csv`, `data_pbc2_id.csv` (long + baseline tables) | R package `joineRML` / `JMbayes` distributions of the PBC2 study data |
| AIDS | AIDS clinical trial (ACTG 175 subset), 467 patients, 188 events | `data_aids.csv`, `data_aids_id.csv` | R package `JM` (ACTG 175 data) |
| HEART | Heart-valve surgery cohort, 256 patients, 54 events | `data_heartvalve.csv` | R package `joineR` (`heart.valve`) |
| CSL | Cambridge cirrhosis cohort, 446 patients, 270 events | `data_csl.csv` | SurvSet / `joineR` cirrhosis data |
| EPI | Epilepsy cohort, 605 patients, 221 events | `data_epileptic.csv` | SurvSet / `joineR` epilepsy data |

The harmonized long/counting-process versions were obtained through the SurvSet
repository and re-checked against the original R distributions; interval-aggregation
rules are described in the Supplementary materials of the article.

| CHARLS | External replication cohort, Chinese middle-aged/older population, 14,947 eligible, 2,381 deaths | `smartsurv/data/data_charls.csv`, `data_charls_id.csv`, built by `src/build_charls_cohort.py` | China Health and Retirement Longitudinal Study (PKU), Waves 1–5 (2011–2020) |

## CHARLS construction notes

**Sources merged.** Harmonized D wide table (Wave 1–4 vital-status codes), the released
predictor long table, Wave 2 exit interview + verbal autopsy, Wave 3/4 sample rosters,
Wave 5 sample roster and exit module, and Wave 1 (2011) venous blood. Wave 3 (2015)
blood is retained for cross-wave auditing only; baseline features use the Wave 1 blood.

**Cohort flow.** Wave 1 respondents aged ≥45: 16,963. Code 9 (vital status unknown)
excluded from the primary analysis unless a death record exists in any roster or exit
source (344 such records override a transient earlier-wave "don't know" flag); final
analytic cohort N=14,947, deaths 2,381 (15.9%), censored 12,566 (11,774 alive at Wave 5,
792 lost after Wave 4).

**Endpoint.** Death is the union of four follow-up sources: Wave 2 exit interview, Wave 3
roster, Wave 4 roster, Wave 5 roster/exit module. Event time is the interval midpoint
between the last alive contact and the death-flagged wave over the full cohort; 457 events
with a recorded death year/month (19.2%) are flagged `date_available=1` for the exact-date
sensitivity analysis. Twenty-two events falling before the baseline interview month are floored
at one month. Censoring time is the last contact (Wave 5 roster date for retained
participants, last alive wave otherwise). Time scale: decimal years from the baseline
interview.

**Features.** 16 baseline blood analytes plus 43 demographic, disease, functional,
behavioral and physical-examination covariates (`smartsurv/datasets.py` lists them).
Blood, physical-performance and activity variables carry substantial missingness; this
cohort is deliberately used as the high-missingness small/medium external replication, not
as a large-cohort benchmark.

**Access and provenance.** CHARLS is distributed under its own data-use agreement through
the PKU study site; any submission must use copies obtained through registered access.
Three DUA-approved downloads were received on 2026-11-27 and audited against the local
working copies (`results/charls_official_audit.csv`): the harmonized D wide table
(`H_CHARLS_D_Data.dta`, 25,586 rows, 3,399 columns, MD5
`4ae09f051a8dce0e20b93f371d2de416`) is byte-identical to the local copy; the harmonized
Wave 2 exit table (`H_CHARLS_EOL_a.dta`, 408 rows) matches all 408 exit IDs inside the 431
Wave 2 exit records; the life-history table (`H_CHARLS_LH_a.dta`, 20,656 rows) overlaps
D_Data on 20,337 respondents with zero gender conflicts. Rerunning the cohort build against
these copies reproduces N=14,947, deaths 2,381, censored 12,566, dated events 457 with no
cell-level change. The three raw wave zips (2013/2015/2018, 18/17/14 dta) hash-match the
extracted roster/exit modules. Still pending official re-download: Wave 5 roster and exit
module, Wave 1/3 blood files, and the predictor long table (`CHARLS.csv`); these remain
working copies pending MD5/row-count recheck. The EOL harmonized death month/year
runs one month ahead of the raw exit record in most rows (cross-year carry); because the
primary endpoint uses the interval midpoint and exact dates enter only the sensitivity
subset, this coding difference is recorded for an owner decision rather than applied here.
Lunar-calendar death dates retain a calendar-source flag; day is imputed as the 15th when
only year/month are available.

**External validation (frozen arm, hierarchy A).** `src/benchmark_external_charls.py`
trains each source cohort once on its full development cohort using only the feature
subset shared with CHARLS; source median imputation and source standardization are
frozen, and nothing is refit on CHARLS. Generic arm: age + sex (male=1). Mapped arm:
PBC2 only, adds cholesterol and platelets with the source log1p scale retained (CHARLS
raw values are log1p-transformed to match). Six tabular main models are evaluated:
cox, cox_en, rsf, xgb, deepsurv, trans. Sequence models are excluded because CHARLS
supplies a single baseline wave. Sex codings were verified against the source manuals:
HEART sex 0 = male, 1 = female; CSL fac_sex 0 = female, 1 = male. CSL is excluded
because its age is a centered deviation (raw age unavailable), despite the verified sex
coding. Metrics: Harrell C-index, c/d AUC at 3
and 5 years; Brier and ICI at 3/5 years for Cox, enet-Cox and RSF. Results:
`results/external_charls_frozen.csv`.

**Internal refit arm (hierarchy B, supplement).** `src/benchmark_external_charls_refit.py`
refits the six tabular models (cox, cox_en, rsf, xgb, deepsurv, trans) on CHARLS 70/30
fixed-seed splits (B=5) with the full CHARLS feature set; this is an internal benchmark
on the external cohort, not frozen transfer. The transformer keeps its frozen-arm
architecture and optimizer but uses mini-batch training (batch 512, 30 epochs, two
seeds) instead of the full-batch 100-epoch schedule to fit the CPU budget; the
schedule deviation is recorded on each repeat row. Results: `results/external_charls_refit.csv`,
`results/external_charls_refit_summary.csv`; combined comparison:
`results/external_charls_comparison.csv`.

**Cohort-construction sensitivity variants (`src/benchmark_charls_sensitivity.py`).**
Two variants are refit under the same B=5 protocol for the supplement Tables S25-S26:
*dated* keeps only the 457 events with an exact death year-month as events; interval-only
deaths are right-censored at the interval left boundary (`time_left`); *code9* retains the
2,016 otherwise excluded unknown-status respondents as right-censored at their last contact
wave (event count unchanged). Variant id tables: `smartsurv/data/data_charls_id_dated.csv`,
`data_charls_id_code9.csv`; results: `results/external_charls_refit_dated.csv`
(`_summary.csv`), `results/external_charls_refit_code9.csv` (`_summary.csv`), and
`results/charls_sensitivity_comparison.csv`.

**Subsample sensitivity (`src/benchmark_external_charls_subsample.py`, supplement Table S24).**
The hierarchy B refit arm shrinks CHARLS to the benchmark-cohort scale (n in
{100, 150, 200, 250}), stratified on the event indicator to preserve the event rate, and
refits the same six tabular models under the identical 70/30 fixed-seed splits and
full-feature protocol. Sequence models are excluded (single baseline wave). Results:
`results/external_charls_refit_subsample.csv` (repeat-level) and
`results/external_charls_refit_subsample_summary.csv` (model × n mean/SD).

**Multi-wave frozen transfer (`src/build_charls_multitrace.py`,
`src/benchmark_external_charls_multitrace.py`, supplement Table S27).** Reuses the frozen
source models, source-side median imputation and source-side standardization from the frozen
arm, and scores each CHARLS landmark wave (2011, 2013, 2015, 2018) from the person-wave
table; no fitting, imputation or scaling on CHARLS, tabular models only. Results:
`results/external_charls_multitrace.csv` (source × arm × model × wave) and
`results/external_charls_multitrace_summary.csv`; audit:
`results/charls_multitrace_audit.csv`. The person-wave table
(`smartsurv/data/data_charls_multitrace.csv`) is DUA-restricted and is not bundled.
