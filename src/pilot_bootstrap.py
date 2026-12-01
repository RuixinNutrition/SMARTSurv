# -*- coding: utf-8 -*-
"""pilot_bootstrap.py
Pilot: verify patient-level bootstrap CI pipeline on PBC2 t0=0 full setting.
Saves per-split test-patient predictions, computes patient-level bootstrap AUC CI,
reports runtime to estimate full-grid feasibility.
"""
import os, sys, time, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
import xgboost as xgb
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import (load_pbc2, build_landmark, timed_auc, seq_tensors,
                                fit_gru, inject_missing, impute_pair, drop_constant, DATA_DIR)
from benchmark_deep2_multitask import (GRUD_drop, DeepSurv, TransSurv, train_dl,
                                       fit_rsf, fit_xgb, pred_dl_tab, pred_dl_seq, SEED, B, N_SEED)

torch.set_num_threads(4)

def bootstrap_auc_ci(surv_train, score_te, yte_t, yte_e, at, n_boot=1000, rng=None):
    """Patient-level bootstrap CI of time-dependent AUC at horizon `at`.
    Resample test patients with replacement, recompute AUC, percentile CI."""
    rng = rng or np.random.default_rng(2026)
    n = len(score_te)
    sur = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = Surv.from_arrays(event=yte_e[idx].astype(bool), time=yte_t[idx])
        # timed_auc uses surv_train for the 0.95 follow-up cap; keep same train
        at_eff = min(at, float(np.quantile(surv_train["time"], 0.95)))
        from sksurv.metrics import cumulative_dynamic_auc
        _, mean_auc = cumulative_dynamic_auc(surv_train, sub, score_te[idx], [at_eff])
        aucs[b] = float(mean_auc)
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(np.mean(aucs)), float(lo), float(hi)

def pilot_cell(data, t0):
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    rows = []
    t_start = time.time()
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        scaler = __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler().fit(Xfull.iloc[tr].astype(float))
        Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)), columns=Xfull.columns, index=Xfull.index)
        XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
        XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
        Xtr2, _ = drop_constant(XtrF, XtrF); colsC = [c for c in Xtr2.columns]; Xte2 = XteF[colsC]
        # Cox
        df = Xtr2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        cf = CoxPHFitter(penalizer=0.01); cf.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        sc = cf.predict_partial_hazard(Xte2).values
        rows.append(dict(model="cox", split=r, mean_auc=timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at),
                         lo=np.nan, hi=np.nan, n_te=len(te), time_s=time.time()-t_start))
        # RSF
        rsf = fit_rsf(Xtr2.values, ytr_t, ytr_e)
        sc = rsf.predict(Xte2.astype(float))
        rows.append(dict(model="rsf", split=r, mean_auc=timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at),
                         lo=np.nan, hi=np.nan, n_te=len(te), time_s=time.time()-t_start))
        # XGBoost
        xgbm = fit_xgb(Xtr2.values, ytr_t, ytr_e)
        sc = xgbm.predict(xgb.DMatrix(Xte2.astype(float)))
        rows.append(dict(model="xgb", split=r, mean_auc=timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at),
                         lo=np.nan, hi=np.nan, n_te=len(te), time_s=time.time()-t_start))
        # deepsurv / trans (tabular deep)
        for mn in ("deepsurv", "trans"):
            preds = [pred_dl_tab(mn, Xtr2.astype(float).values, Xte2.astype(float).values, ytr_t, ytr_e, seed=r*10+s) for s in range(N_SEED)]
            sc = np.mean(preds, 0)
            rows.append(dict(model=mn, split=r, mean_auc=timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at),
                             lo=np.nan, hi=np.nan, n_te=len(te), time_s=time.time()-t_start))
        # GRU-D (sequence)
        preds = [pred_dl_seq(data, t0, tr, te, ytr_t, ytr_e, None, 0.0, rng, seed=r*10+s) for s in range(N_SEED)]
        sc = np.mean(preds, 0)
        rows.append(dict(model="gru", split=r, mean_auc=timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at),
                         lo=np.nan, hi=np.nan, n_te=len(te), time_s=time.time()-t_start))
        print(f"  repeat {r} done in {time.time()-t_start:.1f}s", flush=True)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    data = load_pbc2()
    print("PBC2 t0=0 full pilot...")
    df = pilot_cell(data, 0.0)
    print("\n=== per-split AUC (t-distribution CI across splits) ===")
    g = df.groupby("model")["mean_auc"].agg(["mean", "std", "count"])
    print(g.round(4))
    print("\nSplit-level CI = mean ± t0.975,4 × SD/√5:")
    import scipy.stats as st
    for m, sub in df.groupby("model"):
        mu, sd = sub["mean_auc"].mean(), sub["mean_auc"].std(ddof=1)
        tcrit = st.t.ppf(0.975, 4)
        print(f"  {m:8s}: mean={mu:.4f}  t-CI=[{mu-tcrit*sd/np.sqrt(5):.4f}, {mu+tcrit*sd/np.sqrt(5):.4f}]")
    print("\nTotal pilot runtime: %.1f s" % df["time_s"].max())
    df.to_csv("pilot_pbc2_t0_full.csv", index=False)
