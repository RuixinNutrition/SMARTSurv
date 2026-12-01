# -*- coding: utf-8 -*-
"""Variance decomposition of benchmark AUC (zero retraining, existing archives).

Two-stage design:
  Stage A: within-cell fold replicate SS (noise) vs between-cell SS (signal).
  Stage B: decompose between-cell SS (cell means) by axis, Type-II SS.

Main panel: results/benchmark_all9_lm.csv
  5 cohorts x 14 landmark tasks x 9 models x 3 conditions (full / MNAR 0.4 / 0.6) x 5 folds.
Mechanism panel: results/benchmark_deep2_mech.csv
  3 cohorts x 3 landmarks x 6 models x {MCAR, MAR, MNAR} x {0.4, 0.6} x 5 folds.

Outputs: results/variance_decomposition_main.csv, results/variance_decomposition_mech.csv,
         results/variance_decomposition_noise.csv
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def add_fold(df):
    df = df.dropna(subset=["auc"]).copy()
    df["fold"] = df.groupby(
        ["dataset", "landmark", "setting", "mechanism", "rate", "model"]
    ).cumcount() + 1
    return df


def stage_decompose(df, cell_cols, formula, label):
    grand = df.auc.mean()
    total_ss = ((df.auc - grand) ** 2).sum()

    # Stage A: within-cell noise
    cell = df.groupby(cell_cols).auc.agg(["mean", "std", "count"]).reset_index()
    cell = cell.rename(columns={"mean": "auc"})
    within_ss = 0.0
    for _, c in cell.iterrows():
        vals = df[(df[cell_cols].eq(c[cell_cols]).all(axis=1))].auc.values
        within_ss += ((vals - c["auc"]) ** 2).sum()
    between_ss = total_ss - within_ss

    # Stage B: between-cell Type-II SS on cell means
    fit = smf.ols(formula, data=cell).fit()
    tab = anova_lm(fit, typ=2).reset_index().rename(columns={"index": "term"})
    tab["share_of_between_%"] = 100 * tab["sum_sq"] / tab["sum_sq"].sum()
    tab["share_of_total_%"] = 100 * tab["sum_sq"] / total_ss
    tab["panel"] = label
    tab = tab[["panel", "term", "df", "sum_sq", "share_of_between_%",
               "share_of_total_%", "F", "PR(>F)"]]

    noise = pd.DataFrame([{
        "panel": label, "n_rows": len(df), "n_cells": len(cell),
        "grand_mean": grand, "overall_sd": df.auc.std(ddof=1),
        "within_cell_within_ss": within_ss, "between_cell_ss": between_ss,
        "noise_share_of_total_%": 100 * within_ss / total_ss,
        "signal_share_of_total_%": 100 * between_ss / total_ss,
        "median_cell_sd": cell["std"].median(), "mean_cell_sd": cell["std"].mean(),
    }])
    return tab, noise


def main():
    main = add_fold(pd.read_csv(os.path.join(RES, "benchmark_all9_lm.csv")))
    main["condition"] = np.where(
        main["setting"] == "full", "full",
        main["mechanism"] + np.where(main["rate"] == 0.4, "40", "60"))
    cell_cols_m = ["dataset", "landmark", "condition", "model"]
    formula_m = ("auc ~ C(dataset) + C(dataset):C(landmark) + C(condition) + "
                 "C(model) + C(model):C(condition) + C(model):C(dataset)")
    tab_m, noise_m = stage_decompose(main, cell_cols_m, formula_m, "main")

    mech = add_fold(pd.read_csv(os.path.join(RES, "benchmark_deep2_mech.csv")))
    cell_cols_e = ["dataset", "landmark", "mechanism", "rate", "model"]
    formula_e = ("auc ~ C(dataset) + C(mechanism) + "
                 "C(rate) + C(model) + C(model):C(mechanism)")
    tab_e, noise_e = stage_decompose(mech, cell_cols_e, formula_e, "mechanism")

    print("=== MAIN panel ===")
    print(noise_m.round(4).to_string(index=False))
    print(tab_m.round(4).to_string(index=False))
    print("\n=== MECHANISM panel ===")
    print(noise_e.round(4).to_string(index=False))
    print(tab_e.round(4).to_string(index=False))

    tab_m.to_csv(os.path.join(RES, "variance_decomposition_main.csv"), index=False)
    tab_e.to_csv(os.path.join(RES, "variance_decomposition_mech.csv"), index=False)
    pd.concat([noise_m, noise_e], ignore_index=True).to_csv(
        os.path.join(RES, "variance_decomposition_noise.csv"), index=False)
    print("\nsaved.")


if __name__ == "__main__":
    main()
