# -*- coding: utf-8 -*-
"""Design-stage minimum detectable difference for the reliability gate.

For each archived cell, use the observed paired-difference SD as a
planning value and compute:
  - the absolute AUC difference detected with 80% power at B valid repeats;
  - the repeats required for 80% power at delta = 0.05 and 0.10 AUC.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats as sstats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
POWER = 0.80


def detection_probability(delta, sd, b):
    if b < 3 or not np.isfinite(sd) or sd <= 0:
        return np.nan
    tc = float(sstats.t.ppf(0.975, b - 1))
    ncp = delta / (sd / np.sqrt(b))
    return float(sstats.nct.sf(tc, b - 1, ncp) + sstats.nct.cdf(-tc, b - 1, ncp))


def mdd_for_power(sd, b, power=POWER):
    lo, hi = 1e-6, 0.5
    if detection_probability(hi, sd, b) < power:
        return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        if detection_probability(mid, sd, b) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def repeats_for_power(delta, sd, power=POWER, limit=500):
    if detection_probability(delta, sd, 3) >= power:
        return 3
    for b in range(4, limit + 1):
        if detection_probability(delta, sd, b) >= power:
            return b
    return np.nan


def summarize(grp):
    return pd.Series({
        "n_cells": len(grp),
        "mdd80_median": grp["mdd80"].median(),
        "mdd80_min": grp["mdd80"].min(),
        "mdd80_max": grp["mdd80"].max(),
        "B_required_005_median": grp["B_required_005"].median(),
        "B_required_005_min": grp["B_required_005"].min(),
        "B_required_005_max": grp["B_required_005"].max(),
        "B_required_010_median": grp["B_required_010"].median(),
        "B_required_010_min": grp["B_required_010"].min(),
        "B_required_010_max": grp["B_required_010"].max(),
        "cells_power80_005_at_B10": int((grp["B_required_005"] <= 10).sum()),
        "cells_power80_010_at_B10": int((grp["B_required_010"] <= 10).sum()),
    })


def main():
    cells = pd.read_csv(os.path.join(RES, "regime_gating_cells.csv"))
    cells["mdd80"] = [mdd_for_power(sd, b) for sd, b in zip(cells["diff_sd"], cells["B_valid"])]
    cells["B_required_005"] = [repeats_for_power(0.05, sd) for sd in cells["diff_sd"]]
    cells["B_required_010"] = [repeats_for_power(0.10, sd) for sd in cells["diff_sd"]]
    cells.to_csv(os.path.join(RES, "gate_design.csv"), index=False)
    summary = []
    for cohort, grp in list(cells.groupby("dataset", sort=False)) + [("ALL", cells)]:
        s = summarize(grp)
        summary.append(pd.Series({"cohort": cohort, **s.to_dict()}))
    out = pd.DataFrame(summary)
    out.to_csv(os.path.join(RES, "gate_design_summary.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
