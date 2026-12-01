# -*- coding: utf-8 -*-
"""Score the independent-seed gate replication against the archived labels."""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats as sstats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
MIN_EVENTS = 15


def label_cell(g):
    g = g[np.isfinite(g["robust"]) & np.isfinite(g["gru"])].copy()
    bv = len(g)
    mean_events = float(g["events"].mean()) if bv else 0.0
    if bv < 3 or mean_events < MIN_EVENTS:
        return pd.Series(dict(B_valid=bv, mean_events=mean_events, gate="event-starved",
                              mean_diff=np.nan, diff_sd=np.nan, ci_lo=np.nan, ci_hi=np.nan))
    d = g["robust"].to_numpy() - g["gru"].to_numpy()
    md, sd = float(d.mean()), float(d.std(ddof=1))
    tc = float(sstats.t.ppf(0.975, bv - 1))
    lo, hi = md - tc * sd / np.sqrt(bv), md + tc * sd / np.sqrt(bv)
    gate = "resolvable" if (lo > 0 or hi < 0) else "indeterminate"
    return pd.Series(dict(B_valid=bv, mean_events=mean_events, gate=gate,
                          mean_diff=md, diff_sd=sd, ci_lo=lo, ci_hi=hi))


def main():
    rep = pd.read_csv(os.path.join(RES, "regime_gating_repeats_replication.csv"))
    orig = pd.read_csv(os.path.join(RES, "regime_gating_cells.csv"))
    cells = (rep.groupby(["dataset", "landmark", "n", "rate"], sort=False)
             .apply(label_cell, include_groups=False).reset_index())
    merged = orig[["dataset", "landmark", "n", "rate", "gate", "B_valid", "mean_events"]].merge(
        cells, on=["dataset", "landmark", "n", "rate"], suffixes=("_orig", "_rep"), how="left")
    merged = merged.rename(columns={"gate_orig": "gate_original", "gate_rep": "gate_replication",
                                    "B_valid_orig": "B_original", "B_valid_rep": "B_replication",
                                    "mean_events_orig": "events_original",
                                    "mean_events_rep": "events_replication"})
    merged["match"] = merged["gate_original"] == merged["gate_replication"]
    merged.to_csv(os.path.join(RES, "gate_replication_cells.csv"), index=False)

    rows = []
    for cohort, g in list(merged.groupby("dataset", sort=False)) + [("ALL", merged)]:
        rr = g[g.gate_original == "resolvable"]
        ii = g[g.gate_original == "indeterminate"]
        rows.append(dict(
            cohort=cohort, cells=len(g), exact_matches=int(g.match.sum()),
            agreement=float(g.match.mean()),
            resolvable_retained=float((rr.gate_replication == "resolvable").mean()) if len(rr) else np.nan,
            indeterminate_retained=float((ii.gate_replication == "indeterminate").mean()) if len(ii) else np.nan,
            new_resolvable=int((g.gate_replication == "resolvable").sum()),
            new_indeterminate=int((g.gate_replication == "indeterminate").sum()),
            new_event_starved=int((g.gate_replication == "event-starved").sum())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "gate_replication_summary.csv"), index=False)
    print(out.round(3).to_string(index=False))
    print("\nDisagreements:")
    print(merged[~merged.match][["dataset", "n", "rate", "gate_original", "gate_replication"]].to_string(index=False))


if __name__ == "__main__":
    main()
