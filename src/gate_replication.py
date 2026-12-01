# -*- coding: utf-8 -*-
"""Independent-seed replication of the archived reliability-gating grid.

Rebuilds the 72 sample-size-by-missingness cells with seeds 3026+r
instead of the original 2026+r. The gate rule and model protocol are
unchanged; each cell is recomputed over 10 repeats.
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from benchmark_regime import run_cell, B, MIN_EVENTS
from benchmark_pipeline import load_pbc2, load_aids, load_heartvalve

REP_SEED = 3026
DATASETS = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0), ("HEART", load_heartvalve, 1.0)]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "regime_gating_repeats_replication.csv")


def main():
    cells = pd.read_csv(os.path.join(RES, "regime_gating_cells.csv"))
    loaded = {key: loader() for key, loader, _ in DATASETS}
    t0s = {key: t0 for key, _, t0 in DATASETS}
    rows = []
    t_all = time.time()
    for i, cell in cells.iterrows():
        key, n, rate = cell["dataset"], int(cell["n"]), float(cell["rate"])
        data, t0 = loaded[key], t0s[key]
        for r in range(B):
            rng = np.random.default_rng(REP_SEED + r)
            res = run_cell(data, t0, n, rate, rng)
            if res is None or res.get("unreliable", False):
                continue
            if not (np.isfinite(res["cox"][0]) and np.isfinite(res["rsf"][0])):
                continue
            robust = max(res["cox"][0], res["rsf"][0])
            rows.append(dict(
                dataset=key, landmark=t0, n=n, rate=rate, repeat=r,
                cox=res["cox"][0], rsf=res["rsf"][0], gru=res["gru"][0],
                robust=robust, events=res["n_events"], seed=REP_SEED + r))
        if (i + 1) % 6 == 0:
            elapsed = (time.time() - t_all) / 60
            print(f"done {i + 1}/72 cells; {len(rows)} rows; {elapsed:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} rows", flush=True)


if __name__ == "__main__":
    main()
