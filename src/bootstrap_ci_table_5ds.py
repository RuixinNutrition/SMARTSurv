# -*- coding: utf-8 -*-
"""bootstrap_ci_table.py
Patient-level bootstrap CI sensitivity table.
Cells: {PBC2,AIDS} x {full, MNAR0.6} x {cox,rsf,xgb,deepsurv,trans,gru}.
Reports split-mean point, t-dist CI (B=5), and patient-level bootstrap 95% CI (1000 resamples).
"""
import os, sys, numpy as np, pandas as pd, torch, scipy.stats as st
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import (load_pbc2, load_aids, load_csl, load_epileptic, load_heartvalve,
                                build_landmark, timed_auc, drop_constant,
                                inject_missing, impute_pair)
from benchmark_deep2_multitask import (train_dl, fit_rsf, fit_xgb, pred_dl_tab, pred_dl_seq, SEED, B, N_SEED)
torch.set_num_threads(4)

def boot_auc_ci(surv_train, score, t, e, at, n_boot=1000, rng=None):
    rng = rng or np.random.default_rng(2026)
    n = len(score)
    at_eff = min(at, float(np.quantile(t, 0.95)))
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sub_t = t[idx]; lo, hi = float(np.min(sub_t)) + 1e-9, float(np.max(sub_t)) - 1e-9
        at_bs = at_eff if lo <= at_eff <= hi else 0.5 * (lo + hi)
        sub = Surv.from_arrays(event=e[idx].astype(bool), time=sub_t)
        _, m = cumulative_dynamic_auc(surv_train, sub, score[idx], [at_bs])
        aucs[b] = float(m)
    return aucs

def run_cell(dkey, mech, rate):
    loader = {"pbc2": load_pbc2, "aids": load_aids, "csl": load_csl,
              "epi": load_epileptic, "heart": load_heartvalve}
    data = loader[dkey]()
    t0 = float(data["landmarks"][0]); at = t0 + data["horizon"]
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    models = {}
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx); cut = int(0.7*len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        if mech == "full":
            Xtri, Xtei = Xfull.iloc[tr].copy(), Xfull.iloc[te].copy()
            Xtri, Xtei = Xtri.fillna(Xtri.median()), Xtei.fillna(Xtri.median())
        else:
            mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
            Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xtri, Xtei = impute_pair(Xm.iloc[tr].copy(), Xm.iloc[te].copy(), "KNN")
        scaler = StandardScaler().fit(Xtri.astype(float))
        Xtri = pd.DataFrame(scaler.transform(Xtri.astype(float)), columns=Xtri.columns, index=Xtri.index)
        Xtei = pd.DataFrame(scaler.transform(Xtei.astype(float)), columns=Xtei.columns, index=Xtei.index)
        Xtr2, _ = drop_constant(Xtri, Xtri); cc = [c for c in Xtr2.columns]; Xte2 = Xtei[cc]
        res = {}
        df = Xtr2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        cf = CoxPHFitter(penalizer=0.01); cf.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        res["cox"] = cf.predict_partial_hazard(Xte2).values
        res["rsf"] = fit_rsf(Xtr2.values, ytr_t, ytr_e).predict(Xte2.astype(float))
        res["xgb"] = fit_xgb(Xtr2.values, ytr_t, ytr_e).predict(xgb.DMatrix(Xte2.astype(float)))
        for mn in ("deepsurv", "trans"):
            pr = [pred_dl_tab(mn, Xtr2.astype(float).values, Xte2.astype(float).values, ytr_t, ytr_e, seed=r*10+s) for s in range(N_SEED)]
            res[mn] = np.mean(pr, 0)
        m = None if mech == "full" else mech
        res["gru"] = np.mean([pred_dl_seq(data, t0, tr, te, ytr_t, ytr_e, m, rate, rng, seed=r*10+s) for s in range(N_SEED)], 0)
        models[r] = (te, yte_t, yte_e, surv_tr, res)
    rows = []
    for mn in ["cox", "rsf", "xgb", "deepsurv", "trans", "gru"]:
        per_boot, split_aucs = [], []
        for r in range(B):
            te, yte_t, yte_e, surv_tr, res = models[r]
            sc = res[mn]
            surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
            a = timed_auc(sc, surv_te, surv_te, at); split_aucs.append(a)
            per_boot.append(boot_auc_ci(surv_tr, sc, yte_t, yte_e, at))
        mu = float(np.mean(split_aucs)); sd = float(np.std(split_aucs, ddof=1))
        tcrit = st.t.ppf(0.975, 4); tlo, thi = mu - tcrit*sd/np.sqrt(B), mu + tcrit*sd/np.sqrt(B)
        pooled = np.concatenate(per_boot); blo, bhi = np.percentile(pooled, [2.5, 97.5])
        rows.append(dict(dataset=dkey, setting=mech if mech != "full" else "full",
                         model=mn, point=round(mu, 4), t_lo=round(tlo, 4), t_hi=round(thi, 4),
                         boot_lo=round(float(blo), 4), boot_hi=round(float(bhi), 4)))
    return rows

if __name__ == "__main__":
    out = []
    for dk in ["pbc2", "aids", "csl", "epi", "heart"]:
        for mech, rate in [("full", 0.0), ("MNAR", 0.6)]:
            out += run_cell(dk, mech, rate)
            print(f"[done] {dk} {mech}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv("bootstrap_ci_table.csv", index=False)
    print(df.to_string(index=False))
