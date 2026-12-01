# -*- coding: utf-8 -*-
"""tuned_pilot.py
PBC2 t0=0 full. For deep models (gru/trans/deepsurv), compare:
  - fixed-setup AUC (hidden32 dropout0.3 lr1e-3 wd1e-4, 2-seed avg)
  - tuned AUC (inner hold-out grid search, pick best inner AUC, retrain full, 2-seed avg)
Goal: does tuning flip the ranking on a representative cell? See direction only.
"""
import os, sys, itertools, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import load_pbc2, build_landmark, drop_constant, timed_auc, seq_tensors
from benchmark_deep2_multitask import (DeepSurv, TransSurv, GRUD_drop, train_dl, SEED, B, N_SEED)
torch.set_num_threads(4)

GRID = {"lr": [1e-3, 1e-4], "hidden": [32, 64], "dropout": [0.1, 0.3]}
FIXED = dict(lr=1e-3, hidden=32, dropout=0.3, wd=1e-4)

def make_model(mn, n_feat, hp):
    if mn == "deepsurv": return DeepSurv(n_feat, hidden=hp["hidden"], dropout=hp["dropout"])
    if mn == "trans":    return TransSurv(n_feat, hidden=hp["hidden"], dropout=hp["dropout"])
    if mn == "gru":      return GRUD_drop(n_feat, hidden=hp["hidden"], dropout=hp["dropout"])
    raise ValueError(mn)

def train_eval(mn, Xtr, ytr_t, ytr_e, Xte, yte_t, yte_e, hp, at, surv_tr, seed_base, n_seed=2):
    if torch.is_tensor(Xtr): nf = Xtr.shape[2]; Xtr_t, Xte_t = Xtr, Xte
    else:                    nf = Xtr.shape[1]; Xtr_t, Xte_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    aucs = []
    for s in range(n_seed):
        m = make_model(mn, nf, hp)
        m = train_dl(m, Xtr_t, ytr_t, ytr_e, seed=seed_base + s)
        m.eval()
        with torch.no_grad():
            sc = m(Xte_t).numpy()
        aucs.append(timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
    return float(np.mean(aucs))

def run():
    data = load_pbc2(); t0 = 0.0
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    out = []
    for mn in ["gru", "trans", "deepsurv"]:
        fixed_aucs, tuned_aucs, bests = [], [], []
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            # tabular features (deepsurv/trans) + sequence tensor (gru), full setting
            scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
            Xs = pd.DataFrame(scaler.transform(Xfull.astype(float)), columns=Xfull.columns, index=Xfull.index)
            XtrF = Xs.iloc[tr].fillna(Xs.iloc[tr].median()); XteF = Xs.iloc[te].fillna(Xs.iloc[tr].median())
            Xtr2, _ = drop_constant(XtrF, XtrF); colsC = [c for c in Xtr2.columns]; Xte2 = XteF[colsC]
            Xs_, Ms_ = seq_tensors(data, t0, None, 0.0, rng)
            inp = torch.cat([Xs_, Ms_], dim=2)
            Xtrg, Xteg = inp[tr], inp[te]
            # ---- fixed ----
            if mn == "gru":
                fauc = train_eval("gru", Xtrg, ytr_t, ytr_e, Xteg, yte_t, yte_e, FIXED, at, surv_tr, r*10)
            else:
                fauc = train_eval(mn, Xtr2.astype(float).values, ytr_t, ytr_e,
                                  Xte2.astype(float).values, yte_t, yte_e, FIXED, at, surv_tr, r*10)
            fixed_aucs.append(fauc)
            # ---- tuned: inner hold-out grid search (1-seed for selection) ----
            rng_in = np.random.default_rng(1000 + r)
            perm_in = rng_in.permutation(len(tr)); c_in = int(0.7 * len(perm_in))
            tri_pos, vai_pos = perm_in[:c_in], perm_in[c_in:]
            tri, vai = tr[tri_pos], tr[vai_pos]
            ytri_t, ytri_e, yvai_t, yvai_e = ytime[tri], yevent[tri], ytime[vai], yevent[vai]
            surv_in = Surv.from_arrays(event=ytri_e.astype(bool), time=ytri_t)
            best, best_in = None, -1
            for lr, h, dp in itertools.product(GRID["lr"], GRID["hidden"], GRID["dropout"]):
                hp = dict(lr=lr, hidden=h, dropout=dp, wd=1e-4)
                if mn == "gru":
                    a = train_eval("gru", Xtrg[tri_pos], ytri_t, ytri_e, Xtrg[vai_pos], yvai_t, yvai_e, hp, at, surv_in, 1000 + r, n_seed=1)
                else:
                    scaler2 = StandardScaler().fit(XtrF.iloc[tri_pos].astype(float))
                    Xtri2 = pd.DataFrame(scaler2.transform(XtrF.iloc[tri_pos].astype(float)), columns=XtrF.columns)
                    Xvai2 = pd.DataFrame(scaler2.transform(XtrF.iloc[vai_pos].astype(float)), columns=XtrF.columns)
                    Xtri2, _ = drop_constant(Xtri2, Xtri2); cc = [c for c in Xtri2.columns]; Xvai2 = Xvai2[cc]
                    a = train_eval(mn, Xtri2.astype(float).values, ytri_t, ytri_e,
                                   Xvai2.astype(float).values, yvai_t, yvai_e, hp, at, surv_in, 1000 + r, n_seed=1)
                if a > best_in: best_in, best = a, hp
            # retrain full training split with best hp
            if mn == "gru":
                tauc = train_eval("gru", Xtrg, ytr_t, ytr_e, Xteg, yte_t, yte_e, best, at, surv_tr, r*10)
            else:
                tauc = train_eval(mn, Xtr2.astype(float).values, ytr_t, ytr_e,
                                  Xte2.astype(float).values, yte_t, yte_e, best, at, surv_tr, r*10)
            tuned_aucs.append(tauc); bests.append(best)
            print(f"[{mn}] split{r} fixed={fauc:.4f} tuned={tauc:.4f} best={best}", flush=True)
        out.append(dict(model=mn, fixed_mean=float(np.mean(fixed_aucs)), tuned_mean=float(np.mean(tuned_aucs)),
                        delta=float(np.mean(tuned_aucs) - np.mean(fixed_aucs)),
                        fixed=[round(x,4) for x in fixed_aucs], tuned=[round(x,4) for x in tuned_aucs], bests=bests))
    pd.DataFrame(out).to_csv("tuned_pilot_pbc2_full.csv", index=False)
    print("\n=== summary (PBC2 t0=0 full) ===")
    for o in out:
        print(f"{o['model']:8s} fixed={o['fixed_mean']:.4f} tuned={o['tuned_mean']:.4f} delta={o['delta']:+.4f}")

if __name__ == "__main__":
    run()
