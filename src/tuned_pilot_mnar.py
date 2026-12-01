# -*- coding: utf-8 -*-
"""tuned_pilot_mnar.py  PBC2 t0=0 MNAR 0.6.
GRU-D (seq+mask) and DeepSurv/TransSurv (KNN-imputed tabular): fixed vs tuned.
Key question: does tuning rescue GRU-D under missingness (the paper's key collapse)? See direction.
"""
import os, sys, itertools, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import load_pbc2, build_landmark, drop_constant, timed_auc, seq_tensors, inject_missing, impute_pair
from benchmark_deep2_multitask import (DeepSurv, TransSurv, GRUD_drop, train_dl, SEED, B, N_SEED)
torch.set_num_threads(4)

GRID = {"lr": [1e-3, 1e-4], "hidden": [32, 64], "dropout": [0.1, 0.3]}
FIXED = dict(lr=1e-3, hidden=32, dropout=0.3, wd=1e-4)

def make_model(mn, nf, hp):
    if mn == "deepsurv": return DeepSurv(nf, hidden=hp["hidden"], dropout=hp["dropout"])
    if mn == "trans":    return TransSurv(nf, hidden=hp["hidden"], dropout=hp["dropout"])
    if mn == "gru":      return GRUD_drop(nf, hidden=hp["hidden"], dropout=hp["dropout"])

def train_eval(mn, Xtr, ytr_t, ytr_e, Xte, yte_t, yte_e, hp, at, surv_tr, seed_base, n_seed=2):
    if torch.is_tensor(Xtr): nf = Xtr.shape[2]; Xtr_t, Xte_t = Xtr, Xte
    else:                    nf = Xtr.shape[1]; Xtr_t, Xte_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    aucs = []
    for s in range(n_seed):
        m = train_dl(make_model(mn, nf, hp), Xtr_t, ytr_t, ytr_e, seed=seed_base + s)
        m.eval()
        with torch.no_grad(): sc = m(Xte_t).numpy()
        aucs.append(timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
    return float(np.mean(aucs))

def run():
    data = load_pbc2(); t0 = 0.0; mech, rate = "MNAR", 0.6
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    out = []
    for mn in ["gru", "deepsurv"]:
        fixed_aucs, tuned_aucs, bests = [], [], []
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            # missing tabular input for deepsurv
            mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
            Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
            Xtri_imp, Xtei_imp = impute_pair(Xmtr, Xmte, "KNN")
            scaler = StandardScaler().fit(Xtri_imp.astype(float))
            Xtri_imp = pd.DataFrame(scaler.transform(Xtri_imp.astype(float)), columns=Xtri_imp.columns, index=Xtri_imp.index)
            Xtei_imp = pd.DataFrame(scaler.transform(Xtei_imp.astype(float)), columns=Xtei_imp.columns, index=Xtei_imp.index)
            Xtr2, _ = drop_constant(Xtri_imp, Xtri_imp); cc = [c for c in Xtr2.columns]; Xte2 = Xtei_imp[cc]
            # GRU-D sequence input with injected missingness
            Xs_, Ms_ = seq_tensors(data, t0, mech, rate, rng)
            inp = torch.cat([Xs_, Ms_], dim=2); Xtrg, Xteg = inp[tr], inp[te]
            # ---- fixed ----
            if mn == "gru":
                fauc = train_eval("gru", Xtrg, ytr_t, ytr_e, Xteg, yte_t, yte_e, FIXED, at, surv_tr, r*10)
            else:
                fauc = train_eval(mn, Xtr2.astype(float).values, ytr_t, ytr_e,
                                  Xte2.astype(float).values, yte_t, yte_e, FIXED, at, surv_tr, r*10)
            fixed_aucs.append(fauc)
            # ---- tuned: inner hold-out grid (1-seed) ----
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
                    a = train_eval("gru", Xtrg[tri_pos], ytri_t, ytri_e, Xtrg[vai_pos], yvai_t, yvai_e, hp, at, surv_in, 1000+r, n_seed=1)
                else:
                    scaler2 = StandardScaler().fit(Xtri_imp.iloc[tri_pos].astype(float))
                    Xti = pd.DataFrame(scaler2.transform(Xtri_imp.iloc[tri_pos].astype(float)), columns=Xtri_imp.columns)
                    Xvi = pd.DataFrame(scaler2.transform(Xtri_imp.iloc[vai_pos].astype(float)), columns=Xtri_imp.columns)
                    Xti2, _ = drop_constant(Xti, Xti); cc2 = [c for c in Xti2.columns]; Xvi2 = Xvi[cc2]
                    a = train_eval(mn, Xti2.astype(float).values, ytri_t, ytri_e,
                                   Xvi2.astype(float).values, yvai_t, yvai_e, hp, at, surv_in, 1000+r, n_seed=1)
                if a > best_in: best_in, best = a, hp
            if mn == "gru":
                tauc = train_eval("gru", Xtrg, ytr_t, ytr_e, Xteg, yte_t, yte_e, best, at, surv_tr, r*10)
            else:
                tauc = train_eval(mn, Xtr2.astype(float).values, ytr_t, ytr_e,
                                  Xte2.astype(float).values, yte_t, yte_e, best, at, surv_tr, r*10)
            tuned_aucs.append(tauc); bests.append(best)
            print(f"[{mn}] split{r} fixed={fauc:.4f} tuned={tauc:.4f} best={best}", flush=True)
        out.append(dict(model=mn, fixed_mean=float(np.mean(fixed_aucs)), tuned_mean=float(np.mean(tuned_aucs)),
                        delta=float(np.mean(tuned_aucs)-np.mean(fixed_aucs)),
                        fixed=[round(x,4) for x in fixed_aucs], tuned=[round(x,4) for x in tuned_aucs], bests=bests))
    pd.DataFrame(out).to_csv("tuned_pilot_pbc2_mnar06.csv", index=False)
    print("\n=== summary (PBC2 t0=0 MNAR0.6) ===")
    for o in out:
        print(f"{o['model']:8s} fixed={o['fixed_mean']:.4f} tuned={o['tuned_mean']:.4f} delta={o['delta']:+.4f}")

if __name__ == "__main__":
    run()
