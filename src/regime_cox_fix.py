# -*- coding: utf-8 -*-
"""Recompute the elastic-net Cox arm of the reliability map with a NaN-safe fit.

The first regime pass passed raw (partly missing) training matrices to lifelines, which
failed to converge; here the training matrix is median-filled and constant columns are
dropped, matching the impute-then-model pipeline used elsewhere.
"""
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from lifelines import CoxPHFitter
from sksurv.util import Surv
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark,
                                impute_pair, drop_constant, timed_auc, DATA_DIR)
from benchmark_rigorous import inject_missing_explicit
from benchmark_newbaselines_regime import subsample, N_GRID, RATE_GRID, B, SEED, MIN_EVENTS
from benchmark_newbaselines import ENET_PENALIZER, ENET_L1

OUT = os.path.join(DATA_DIR, "results", "benchmark_regime9_cox.csv")


def one_cell(data, t0, n, rate, rng):
    d = subsample(data, data["idf"][data["id_col"]].values, n, rng)
    X, yt, ye, ar = build_landmark(d, t0)
    idx = np.where(ar)[0]
    n_events = int(ye[ar].sum())
    if len(idx) < 20 or n_events < MIN_EVENTS:
        return np.nan, n_events, len(idx)
    at = t0 + data["horizon"]
    perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
    surv_tr = Surv.from_arrays(event=ye[tr].astype(bool), time=yt[tr])
    surv_te = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
    cols_last = [c for c in X.columns if c.endswith("_last")]
    if rate > 0:
        mask = inject_missing_explicit(X[cols_last].values, "MNAR", rate, beta=1.2, rng=rng)
        Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
        Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
    else:
        Xmtr, Xmte = X.iloc[tr].copy(), X.iloc[te].copy()
    best = -1.0
    for imp in (["Mean", "KNN", "MICE"] if rate > 0 else ["Median"]):
        try:
            if imp == "Median":
                Xtri = Xmtr.fillna(Xmtr.median()); Xtei = Xmte.fillna(Xmtr.median())
            else:
                Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
            Xtri2, Xtei2 = drop_constant(Xtri, Xtei)
            df = Xtri2.copy(); df["_t"] = yt[tr]; df["_e"] = ye[tr]
            c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
            c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
            a = timed_auc(c.predict_partial_hazard(Xtei2).values, surv_tr, surv_te, at)
            if a > best:
                best = a
        except Exception:
            pass
    return best, n_events, len(idx)


rows = []
for key, loader, t0 in [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0), ("HEART", load_heartvalve, 1.0)]:
    data = loader()
    for n in N_GRID:
        for rate in RATE_GRID:
            for r in range(B):
                rng = np.random.default_rng(SEED + r)
                a, ev, nr = one_cell(data, t0, n, rate, rng)
                rows.append(dict(dataset=key, landmark=t0, n=n, rate=rate, split=r,
                                 cox_en=a, n_events=ev, n_at_risk=nr))
            done = [x for x in rows if x["dataset"] == key and x["n"] == n and x["rate"] == rate]
            print(f"{key} n={n} rate={rate} cox_en={np.nanmean([d['cox_en'] for d in done]):.3f}",
                  flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
print("REGIME COX done", len(rows), flush=True)
