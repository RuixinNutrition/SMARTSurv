# -*- coding: utf-8 -*-
"""pilot_boot_ci.py
Re-run PBC2 t0=0 full, save per-split test-patient predictions, compute
patient-level bootstrap AUC CI, compare with current split-level t CI."""
import os, sys, time, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import load_pbc2, build_landmark, timed_auc, drop_constant, inject_missing, impute_pair
from benchmark_deep2_multitask import (DeepSurv, TransSurv, train_dl, fit_rsf, fit_xgb,
                                       pred_dl_tab, pred_dl_seq, SEED, B, N_SEED)
import scipy.stats as st
torch.set_num_threads(4)

def boot_auc_ci(surv_train, score, t, e, at, n_boot=1000, rng=None):
    rng = rng or np.random.default_rng(2026)
    n = len(score)
    at_eff = min(at, float(np.quantile(t, 0.95)))  # keep within original test follow-up
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sub_t = t[idx]
        lo, hi = float(np.min(sub_t)) + 1e-9, float(np.max(sub_t)) - 1e-9
        at_bs = at_eff if lo <= at_eff <= hi else 0.5 * (lo + hi)
        sub = Surv.from_arrays(event=e[idx].astype(bool), time=sub_t)
        _, m = cumulative_dynamic_auc(surv_train, sub, score[idx], [at_bs])
        aucs[b] = float(m)
    return aucs

def run_pbc2_t0():
    data = load_pbc2(); t0=0.0
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    models = {}
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx); cut = int(0.7*len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
        Xs = pd.DataFrame(scaler.transform(Xfull.astype(float)), columns=Xfull.columns, index=Xfull.index)
        XtrF = Xs.iloc[tr].fillna(Xs.iloc[tr].median()); XteF = Xs.iloc[te].fillna(Xs.iloc[tr].median())
        Xtr2,_=drop_constant(XtrF,XtrF); colsC=[c for c in Xtr2.columns]; Xte2=XteF[colsC]
        res = {}
        df=Xtr2.copy(); df["_t"]=ytr_t; df["_e"]=ytr_e
        cf=CoxPHFitter(penalizer=0.01); cf.fit(df,duration_col="_t",event_col="_e",show_progress=False)
        res["cox"]=cf.predict_partial_hazard(Xte2).values
        res["rsf"]=fit_rsf(Xtr2.values,ytr_t,ytr_e).predict(Xte2.astype(float))
        res["xgb"]=fit_xgb(Xtr2.values,ytr_t,ytr_e).predict(xgb.DMatrix(Xte2.astype(float)))
        for mn in ("deepsurv","trans"):
            pr=[pred_dl_tab(mn,Xtr2.astype(float).values,Xte2.astype(float).values,ytr_t,ytr_e,seed=r*10+s) for s in range(N_SEED)]
            res[mn]=np.mean(pr,0)
        res["gru"]=np.mean([pred_dl_seq(data,t0,tr,te,ytr_t,ytr_e,None,0.0,rng,seed=r*10+s) for s in range(N_SEED)],0)
        models[r]=(te, yte_t, yte_e, surv_tr, res)
    return at, models

at, models = run_pbc2_t0()
print(f"{'model':9s} {'point':>7s} {'t-CI(low)':>10s} {'t-CI(hi)':>9s} {'boot-CI(lo)':>11s} {'boot-CI(hi)':>11s} {'boot_width':>10s} {'t_width':>8s}")
for mn in ["cox","rsf","xgb","deepsurv","trans","gru"]:
    per_split_boot = []
    split_aucs=[]
    for r in range(B):
        te,yte_t,yte_e,surv_tr,res = models[r]
        sc=res[mn]; a=timed_auc(sc, Surv.from_arrays(event=yte_e.astype(bool),time=yte_t), Surv.from_arrays(event=yte_e.astype(bool),time=yte_t), at)
        split_aucs.append(a)
        ab=boot_auc_ci(surv_tr, sc, yte_t, yte_e, at)
        per_split_boot.append(ab)
    mu=np.mean(split_aucs); sd=np.std(split_aucs,ddof=1); tcrit=st.t.ppf(0.975,4)
    tlo,thi=mu-tcrit*sd/np.sqrt(B), mu+tcrit*sd/np.sqrt(B)
    # pooled bootstrap: stack all bootstrap AUCs across splits -> percentile
    pooled=np.concatenate(per_split_boot)
    blo,bhi=np.percentile(pooled,[2.5,97.5])
    print(f"{mn:9s} {mu:7.4f} {tlo:10.4f} {thi:9.4f} {blo:11.4f} {bhi:11.4f} {bhi-blo:10.4f} {thi-tlo:8.4f}")
