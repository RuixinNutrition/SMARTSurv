# -*- coding: utf-8 -*-
"""Aggregate targeted sensitivity panels and merge archived baselines."""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"

IMPUTE_KEYS = ["dataset", "landmark", "setting", "mechanism", "rate", "model"]
MAR_KEYS = ["dataset", "landmark", "rate", "model"]


def rank_panel(df, group_cols, value_col="auc", rank_col="rank"):
    out = df.copy()
    out[rank_col] = out.groupby(group_cols)[value_col].rank(ascending=False, method="min")
    return out


def summarize_imputation():
    archived = pd.read_csv(RES / "benchmark_all9_lm.csv")
    new = pd.read_csv(RES / "imputation_trainfold_sensitivity.csv")

    a = archived.groupby(IMPUTE_KEYS, as_index=False).agg(
        archived_mean=("auc", "mean"), archived_sd=("auc", "std"), archived_n=("auc", "count")
    )
    n = new.groupby(IMPUTE_KEYS, as_index=False).agg(
        new_mean=("auc", "mean"), new_sd=("auc", "std"), new_n=("auc", "count")
    )
    out = a.merge(n, on=IMPUTE_KEYS, how="inner")
    out["delta"] = out["new_mean"] - out["archived_mean"]

    rank_groups = ["dataset", "landmark", "setting", "mechanism", "rate"]
    out = rank_panel(out, rank_groups, "archived_mean", "archived_rank")
    out = rank_panel(out, rank_groups, "new_mean", "new_rank")
    out["rank_change"] = out["new_rank"] - out["archived_rank"]
    out = out.sort_values(IMPUTE_KEYS).reset_index(drop=True)
    out.to_csv(RES / "imputation_trainfold_summary.csv", index=False)

    compact = out.groupby(["setting", "model"], as_index=False).agg(
        archived_mean=("archived_mean", "mean"),
        trainfold_mean=("new_mean", "mean"),
        median_delta=("delta", "median"),
        min_delta=("delta", "min"),
        max_delta=("delta", "max"),
        cells=("delta", "size"),
    )
    compact.to_csv(RES / "imputation_sensitivity_model_summary.csv", index=False)

    print("IMPUTATION sensitivity summary")
    print(f"cells: {len(out)}; median delta: {out.delta.median():.4f}; "
          f"range: [{out.delta.min():.4f}, {out.delta.max():.4f}]")
    print("rank changes:", int((out.rank_change != 0).sum()), "of", len(out))
    print(out.groupby(["setting", "model"]).agg(
        cells=("delta", "size"), median_delta=("delta", "median"),
        min_delta=("delta", "min"), max_delta=("delta", "max")
    ).round(4).to_string())
    return out


def summarize_mar():
    archived = pd.read_csv(RES / "benchmark_deep2_mech.csv")
    new = pd.read_csv(RES / "mar_true_model_panel.csv")

    a = archived[archived.mechanism == "MAR"].groupby(MAR_KEYS, as_index=False).agg(
        pseudo_mean=("auc", "mean"), pseudo_sd=("auc", "std"), pseudo_n=("auc", "count")
    )
    n = new[new.mechanism == "MAR_true"].groupby(MAR_KEYS, as_index=False).agg(
        true_mean=("auc", "mean"), true_sd=("auc", "std"), true_n=("auc", "count")
    )
    out = a.merge(n, on=MAR_KEYS, how="inner")
    out["delta_true_minus_pseudo"] = out["true_mean"] - out["pseudo_mean"]

    rank_groups = ["dataset", "landmark", "rate"]
    out = rank_panel(out, rank_groups, "pseudo_mean", "pseudo_rank")
    out = rank_panel(out, rank_groups, "true_mean", "true_rank")
    out["rank_change"] = out["true_rank"] - out["pseudo_rank"]
    out = out.sort_values(MAR_KEYS).reset_index(drop=True)
    out.to_csv(RES / "mar_true_vs_pseudo_summary.csv", index=False)

    compact = out.groupby(["rate", "model"], as_index=False).agg(
        pseudo_mean=("pseudo_mean", "mean"),
        true_mean=("true_mean", "mean"),
        median_delta=("delta_true_minus_pseudo", "median"),
        min_delta=("delta_true_minus_pseudo", "min"),
        max_delta=("delta_true_minus_pseudo", "max"),
        cells=("delta_true_minus_pseudo", "size"),
    )
    compact.to_csv(RES / "mar_true_model_summary.csv", index=False)

    print("\nTRUE MAR vs pseudo-MAR summary")
    print(f"cells: {len(out)}; median delta: {out.delta_true_minus_pseudo.median():.4f}; "
          f"range: [{out.delta_true_minus_pseudo.min():.4f}, {out.delta_true_minus_pseudo.max():.4f}]")
    print("rank changes:", int((out.rank_change != 0).sum()), "of", len(out))
    print(out.groupby(["rate", "model"]).agg(
        cells=("delta_true_minus_pseudo", "size"),
        median_delta=("delta_true_minus_pseudo", "median"),
        min_delta=("delta_true_minus_pseudo", "min"),
        max_delta=("delta_true_minus_pseudo", "max")
    ).round(4).to_string())
    return out


if __name__ == "__main__":
    summarize_imputation()
    summarize_mar()
