# -*- coding: utf-8 -*-
"""Component 1: power-aware detectability gating for the n x missingness grid.

Re-runs the regime grid retaining per-repeat AUCs (robust = max(Cox, RSF);
DL = GRU-D), then gates each cell by a paired repeat-level contrast:
  - event-starved: valid repeats < 3 or mean events < MIN_EVENTS;
  - resolvable: 95% paired CI for (robust - DL) excludes 0;
  - indeterminate: CI includes 0 (class recommendation not detectable at this sample).

Outputs:
  results/regime_gating_repeats.csv  (long, one row per repeat)
  results/regime_gating_cells.csv    (one row per grid cell, gate + contrast stats)
"""
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
from scipy import stats as sstats

import benchmark_regime as R
from benchmark_pipeline import load_pbc2, load_aids, load_heartvalve

DATASETS = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0),
            ("HEART", load_heartvalve, 1.0)]
MIN_EVENTS = 15
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def main():
    repeat_rows, cell_rows = [], []
    for key, loader, t0 in DATASETS:
        data = loader()
        for n in R.N_GRID:
            for rate in R.RATE_GRID:
                rob_r, gru_r, ev_r = [], [], []
                for r in range(R.B):
                    rng = np.random.default_rng(R.SEED + r)
                    res = R.run_cell(data, t0, n, rate, rng)
                    if res.get("unreliable", False):
                        continue
                    cox_a = res["cox"][0] if res["cox"][0] > 0 else np.nan
                    rsf_a = res["rsf"][0] if res["rsf"][0] > 0 else np.nan
                    gru_a = res["gru"][0]
                    rob_a = np.nanmax([cox_a, rsf_a])
                    repeat_rows.append(dict(dataset=key, landmark=t0, n=n, rate=rate,
                                             repeat=r, cox=cox_a, rsf=rsf_a,
                                             gru=gru_a, robust=rob_a,
                                             events=res["n_events"]))
                    if not np.isnan(rob_a) and not np.isnan(gru_a):
                        rob_r.append(rob_a); gru_r.append(gru_a)
                    ev_r.append(res["n_events"])

                Bv = len(rob_r)
                mean_events = float(np.mean(ev_r)) if ev_r else 0.0
                if Bv < 3 or mean_events < MIN_EVENTS:
                    gate = "event-starved"
                else:
                    d = np.array(rob_r) - np.array(gru_r)
                    md = float(np.mean(d)); sd = float(np.std(d, ddof=1))
                    se = sd / np.sqrt(Bv)
                    tcrit = sstats.t.ppf(0.975, Bv - 1)
                    lo, hi = md - tcrit * se, md + tcrit * se
                    gate = "resolvable" if (lo > 0 or hi < 0) else "indeterminate"
                cell_rows.append(dict(
                    dataset=key, landmark=t0, n=n, rate=rate, B_valid=Bv,
                    mean_events=mean_events,
                    robust=np.nanmean(rob_r) if rob_r else np.nan,
                    gru=np.nanmean(gru_r) if gru_r else np.nan,
                    mean_diff=(np.nanmean(rob_r) - np.nanmean(gru_r)) if rob_r and gru_r else np.nan,
                    diff_sd=(float(np.std(np.array(rob_r) - np.array(gru_r), ddof=1))) if Bv >= 2 else np.nan,
                    ci_lo=(lo if gate != "event-starved" else np.nan),
                    ci_hi=(hi if gate != "event-starved" else np.nan),
                    gate=gate))
                print(f"{key} n={n} rate={rate} B={Bv} events={mean_events:.1f} gate={gate}",
                      flush=True)

    pd.DataFrame(repeat_rows).to_csv(os.path.join(RES, "regime_gating_repeats.csv"), index=False)
    cells = pd.DataFrame(cell_rows)
    cells.to_csv(os.path.join(RES, "regime_gating_cells.csv"), index=False)
    print("\n=== gate counts ===")
    print(cells.gate.value_counts().to_string())
    print("\n=== indeterminate / event-starved cells ===")
    print(cells[cells.gate != "resolvable"][
        ["dataset", "n", "rate", "B_valid", "mean_events", "robust", "gru",
         "mean_diff", "ci_lo", "ci_hi", "gate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
