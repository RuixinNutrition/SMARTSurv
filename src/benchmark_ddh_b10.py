# -*- coding: utf-8 -*-
"""benchmark_ddh_b10.py
B=10 robustness check for the landmark-adapted Dynamic-DeepHit headline conclusion.
Runs DDH on each cohort's representative landmark (PBC2 t0=0, AIDS t0=6, CSL t0=0,
EPI t0=0, HEART t0=1) under complete data and 60% MNAR, with B=10 repeated splits and
two-seed averaging, to confirm that the degradation pattern seen at B=5 is stable.
Output: benchmark_ddh_b10.csv (one row per split).
"""
import os, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
    build_landmark, seq_tensors, timed_auc, DATA_DIR)
from benchmark_ddh import DDH, train_ddh, ddh_risk, pred_ddh

SEED = 2026; B10 = 10; N_SEED = 2
torch.set_num_threads(4)

REP = {"PBC2": 0.0, "AIDS": 6.0, "CSL": 0.0, "EPI": 0.0, "HEART": 1.0}
LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "CSL": load_csl,
           "EPI": load_epileptic, "HEART": load_heartvalve}


def run():
    out = os.path.join(DATA_DIR, "benchmark_ddh_b10.csv")
    rows = []
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.6)]
    for key, loader in LOADERS.items():
        data = loader(); t0 = REP[key]; at = t0 + data["horizon"]
        X, yt, ye, ar = build_landmark(data, t0); idx = np.where(ar)[0]
        for r in range(B10):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = yt[tr], ye[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
            for (setting, mech, rate) in settings:
                seq_mech, seq_rate = (None, 0.0) if setting == "full" else (mech, rate)
                preds = [pred_ddh(data, t0, tr, te, ytr_t, ytr_e, seq_mech, seq_rate, rng,
                                  seed=r * 10 + s, at=at) for s in range(N_SEED)]
                auc = timed_auc(np.mean(preds, 0), surv_tr, surv_te, at)
                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, model="ddh", split=r, auc=float(auc)))
            print(f"[{key}] t0={t0} rep {r} done", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE", len(rows), "rows ->", out)


if __name__ == "__main__":
    run()
