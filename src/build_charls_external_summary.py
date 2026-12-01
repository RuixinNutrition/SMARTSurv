"""Aggregate the CHARLS frozen external validation and internal refit results.

Reads:
  results/external_charls_frozen.csv
  results/external_charls_refit_summary.csv

Writes:
  results/external_charls_comparison.csv
  <project>/CHARLS_external_validation.xlsx
"""
import os
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
PROJECT = os.path.dirname(REPO)

CORE = ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans"]
METRICS = ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]


def main():
    frozen = pd.read_csv(os.path.join(RESULTS, "external_charls_frozen.csv"))
    refit = pd.read_csv(os.path.join(RESULTS, "external_charls_refit_summary.csv"))

    # ---- frozen generic-arm range per model (mapped PBC2 kept as a separate column) ----
    generic = frozen[(frozen["arm"] == "generic") & frozen["cindex"].notna()]
    mapped = frozen[(frozen["arm"] == "mapped") & frozen["cindex"].notna()]

    rows = []
    for m in CORE:
        g = generic[generic["model"] == m]
        mp = mapped[mapped["model"] == m]
        r = refit[refit["model"] == m].iloc[0] if m in set(refit["model"]) else None
        row = {"model": m}
        for met in ["cindex", "auc3", "auc5"]:
            row[f"frozen_{met}_min"] = g[met].min()
            row[f"frozen_{met}_median"] = g[met].median()
            row[f"frozen_{met}_max"] = g[met].max()
            if r is not None:
                row[f"refit_{met}_mean"] = r[f"{met}_mean"]
                row[f"refit_{met}_std"] = r[f"{met}_std"]
        if len(mp):
            row["frozen_mapped_cindex_PBC2"] = mp["cindex"].iloc[0]
            row["frozen_mapped_auc3_PBC2"] = mp["auc3"].iloc[0]
            row["frozen_mapped_auc5_PBC2"] = mp["auc5"].iloc[0]
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(RESULTS, "external_charls_comparison.csv"), index=False)

    # ---- workbook ----
    xlsx = os.path.join(PROJECT, "CHARLS_external_validation.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        frozen_out = frozen.copy()
        for c in METRICS:
            if c in frozen_out.columns:
                frozen_out[c] = frozen_out[c].round(3)
        frozen_out.to_excel(w, sheet_name="Frozen", index=False)

        refit_out = refit.copy()
        for c in refit_out.columns:
            if c.endswith("_mean") or c.endswith("_std"):
                refit_out[c] = refit_out[c].round(3)
        refit_out.to_excel(w, sheet_name="Refit", index=False)

        comp_out = comparison.copy()
        for c in comp_out.columns:
            if comp_out[c].dtype == float:
                comp_out[c] = comp_out[c].round(3)
        comp_out.to_excel(w, sheet_name="Comparison", index=False)

        notes = [
            ["Frozen arm (hierarchy A, external replication)"],
            ["Source cohort trained once on its full development cohort, restricted to the feature subset shared with CHARLS; source median imputation and source standardization are frozen. No imputer, scaler or model is refit on CHARLS."],
            ["Generic arm: age + sex (male=1). Mapped arm: PBC2 only, adds cholesterol and platelets; source values retain the loader log1p scale and CHARLS raw values are log1p-transformed to match."],
            ["Models: cox, cox_en, rsf, xgb, deepsurv, trans. Sequence models (gru, gru_plain, ddh) are excluded: CHARLS has a single baseline wave, so a repeated-measure trajectory cannot be supplied; they remain internal benchmark baselines only."],
            ["Metrics: Harrell C-index; cumulative/dynamic AUC at 3 and 5 years; Brier score and ICI calibration at 3 and 5 years are reported for Cox, elastic-net Cox and RSF (native survival function). Risk-only XGBoost/DeepSurv/Transformer leave probability-level metrics blank."],
            ["CSL is excluded from the frozen arm: its age variable is a centered deviation (raw age unavailable); its sex coding (0=female, 1=male) was verified but no transferable common covariate remains. HEART sex was verified (0=male, 1=female) and enters the generic age-and-sex arm."],
            ["Refit arm (hierarchy B, supplement)"],
            ["Six tabular models (cox, cox_en, rsf, xgb, deepsurv, trans) refit on CHARLS 70/30 fixed-seed splits (B=5) using the full CHARLS feature set; reported as internal benchmark on the external cohort, not frozen transfer."],
            ["The transformer refit keeps the frozen-arm architecture and Adam optimizer, but on the ~10.5k-row CHARLS train split it uses mini-batch training (batch 512, 30 epochs, two seeds) instead of the framework full-batch 100-epoch schedule, to fit within CPU budget; this schedule deviation is flagged on each repeat row."],
            ["Implementation notes"],
            ["XGBoost reports the raw Cox margin as the risk score: ranking is identical to the exponentiated risk when finite, and avoids float overflow on the larger CHARLS cohort."],
            ["Deep models average two random initialisation seeds; small run-to-run variation is expected under CPU nondeterminism."],
            ["Compliance: before submission, local CHARLS copies must be replaced with files downloaded under the official registered DUA; see DATA_SOURCES.md for the cohort construction and endpoint rules."],
        ]
        pd.DataFrame(notes).to_excel(w, sheet_name="Notes", index=False, header=False)

    print("saved", xlsx)
    print(comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
