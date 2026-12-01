# -*- coding: utf-8 -*-
"""benchmark_ddh_mh.py
Fill the two evidence gaps in the paper's dimension tables with Dynamic-DeepHit:
(1) mechanism sensitivity  -> Table 5 column (representative landmark x MCAR/MAR/MNAR x 0.4/0.6 x 5 splits)
(2) horizon sensitivity    -> Table 6 column (PBC2 x landmarks x h in {1,2,3} x full/MNAR0.6 x 5 splits)
Same fixed protocol as benchmark_ddh.py (SEED=2026, B=5, N_SEED=2, 100 epochs, hidden=32, dropout=0.3, K=8).
Output: benchmark_ddh_mech.csv, benchmark_ddh_h.csv
"""
import os, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
    build_landmark, timed_auc, DATA_DIR)
from benchmark_ddh import pred_ddh

SEED = 2026; B = 5; N_SEED = 2
torch.set_num_threads(4)

REP = {"PBC2": 0.0, "AIDS": 6.0, "CSL": 0.0, "EPI": 0.0, "HEART": 1.0}
LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "CSL": load_csl,
           "EPI": load_epileptic, "HEART": load_heartvalve}


def split(data, t0, r):
    X, yt, ye, ar = build_landmark(data, t0); idx = np.where(ar)[0]
    rng = np.random.default_rng(SEED + r)
    perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
    surv_tr = Surv.from_arrays(event=ye[tr].astype(bool), time=yt[tr])
    surv_te = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
    return tr, te, yt, ye, surv_tr, surv_te


def run_mech():
    out = os.path.join(DATA_DIR, "benchmark_ddh_mech.csv"); rows = []
    for key, loader in LOADERS.items():
        data = loader(); t0 = REP[key]; at = t0 + data["horizon"]
        for mech in ["MCAR", "MAR", "MNAR"]:
            for rate in [0.4, 0.6]:
                for r in range(B):
                    tr, te, yt, ye, surv_tr, surv_te = split(data, t0, r)
                    preds = [pred_ddh(data, t0, tr, te, yt[tr], ye[tr], mech, rate,
                                      np.random.default_rng(SEED + r), seed=r * 10 + s, at=at)
                             for s in range(N_SEED)]
                    auc = timed_auc(np.mean(preds, 0), surv_tr, surv_te, at)
                    rows.append(dict(dataset=key, landmark=t0, setting="missing", mechanism=mech,
                                     rate=rate, model="ddh", auc=float(auc)))
                print(f"[mech] {key} {mech} {rate} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False); print("DONE mech", len(rows))


def run_h():
    out = os.path.join(DATA_DIR, "benchmark_ddh_h.csv"); rows = []
    data = load_pbc2()
    for landmark in [0.0, 1.0, 2.0]:
        for h in [1, 2, 3]:
            at = landmark + h
            for setting, mech, rate in [("full", "-", 0.0), ("missing", "MNAR", 0.6)]:
                for r in range(B):
                    tr, te, yt, ye, surv_tr, surv_te = split(data, landmark, r)
                    sm, sr = (None, 0.0) if setting == "full" else (mech, rate)
                    preds = [pred_ddh(data, landmark, tr, te, yt[tr], ye[tr], sm, sr,
                                      np.random.default_rng(SEED + r), seed=r * 10 + s, at=at)
                             for s in range(N_SEED)]
                    auc = timed_auc(np.mean(preds, 0), surv_tr, surv_te, at)
                    rows.append(dict(dataset="PBC2", landmark=landmark, setting=setting,
                                     mechanism=mech, rate=rate, model="ddh", auc=float(auc), horizon=h))
                print(f"[h] PBC2 t0={landmark} h={h} {setting} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False); print("DONE h", len(rows))


if __name__ == "__main__":
    run_mech()
    run_h()
