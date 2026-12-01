# -*- coding: utf-8 -*-
"""One shard of the independent-seed reliability-gate replication."""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import torch
torch.set_num_threads(1)
from benchmark_regime import run_cell, B
from benchmark_pipeline import load_pbc2, load_aids, load_heartvalve

START, END, PART = map(int, sys.argv[1:4])
REP_SEED = 3026
DATASETS = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0), ("HEART", load_heartvalve, 1.0)]
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, f"gate_replication_part{PART}.csv")
cells = pd.read_csv(os.path.join(RES, "regime_gating_cells.csv"))
loaded = {k: loader() for k, loader, _ in DATASETS}
t0s = {k: t0 for k, _, t0 in DATASETS}
rows=[]; t0=time.time()
for i in range(START, min(END, len(cells))):
    c=cells.iloc[i]; key, n, rate = c["dataset"], int(c["n"]), float(c["rate"])
    data, landmark = loaded[key], t0s[key]
    for r in range(B):
        rng=np.random.default_rng(REP_SEED+r); res=run_cell(data, landmark, n, rate, rng)
        if res is None or res.get("unreliable", False): continue
        if not (np.isfinite(res["cox"][0]) and np.isfinite(res["rsf"][0])): continue
        robust=max(res["cox"][0], res["rsf"][0])
        rows.append(dict(dataset=key, landmark=landmark, n=n, rate=rate, repeat=r,
                         cox=res["cox"][0], rsf=res["rsf"][0], gru=res["gru"][0],
                         robust=robust, events=res["n_events"], seed=REP_SEED+r))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"part {PART}: cell {i+1}/72 done; {len(rows)} rows; {(time.time()-t0)/60:.1f} min", flush=True)
print("finished", OUT, flush=True)
