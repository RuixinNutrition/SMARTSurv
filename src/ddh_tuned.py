# -*- coding: utf-8 -*-
"""ddh_tuned.py  (批注1: DDH 代表 cell tuned sensitivity)
PBC2 t0=0 full + MNAR0.6. Dynamic-DeepHit: fixed (hidden32,do0.3,lr1e-3) vs tuned
(inner hold-out grid over hidden/lr/dropout). Direction: does tuning rescue DDH?
"""
import os, sys, itertools, numpy as np, pandas as pd, torch
from sksurv.util import Surv
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import load_pbc2, build_landmark, timed_auc, seq_tensors
from benchmark_ddh import DDH, train_ddh, ddh_risk, K, SEED, B, N_SEED
torch.set_num_threads(4)

GRID = {"lr": [1e-3, 1e-4], "hidden": [32, 64], "dropout": [0.1, 0.3]}
FIXED = dict(lr=1e-3, hidden=32, dropout=0.3, wd=1e-4)

def eval_ddh(inp_tr, ytr_t, ytr_e, inp_te, yte_t, yte_e, hp, at, surv_tr, tau, seed_base, n_seed=2):
    aucs = []
    for s in range(n_seed):
        m = DDH(inp_tr.shape[2], hidden=hp["hidden"], dropout=hp["dropout"])
        train_ddh(m, inp_tr, ytr_t, ytr_e, tau, seed=seed_base + s)
        aucs.append(timed_auc(ddh_risk(m, inp_te, at, tau), surv_tr,
                              Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
    return float(np.mean(aucs))

def run():
    data = load_pbc2(); t0 = 0.0; at = t0 + data["horizon"]
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    idx = np.where(at_risk)[0]
    out = []
    for mech, rate in [("full", 0.0), ("MNAR", 0.6)]:
        fixed_aucs, tuned_aucs, bests = [], [], []
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            m_ = None if mech == "full" else mech
            Xs, Ms = seq_tensors(data, t0, m_, rate, rng)
            inp = torch.cat([Xs, Ms], dim=2); inp_tr, inp_te = inp[tr], inp[te]
            max_t = max(float(ytr_t.max()), float(at)); tau = np.linspace(0.0, max_t * 1.05, K + 1)
            # fixed
            fa = eval_ddh(inp_tr, ytr_t, ytr_e, inp_te, yte_t, yte_e, FIXED, at, surv_tr, tau, r*10)
            fixed_aucs.append(fa)
            # tuned (inner hold-out)
            rng_in = np.random.default_rng(1000 + r)
            perm_in = rng_in.permutation(len(tr)); c_in = int(0.7 * len(perm_in))
            tp, vp = perm_in[:c_in], perm_in[c_in:]
            tri, vai = tr[tp], tr[vp]
            ytri_t, ytri_e, yvai_t, yvai_e = ytime[tri], yevent[tri], ytime[vai], yevent[vai]
            surv_in = Surv.from_arrays(event=ytri_e.astype(bool), time=ytri_t)
            max_ti = max(float(ytri_t.max()), at); tau_in = np.linspace(0.0, max_ti * 1.05, K + 1)
            best, best_in = None, -1
            for lr, h, dp in itertools.product(GRID["lr"], GRID["hidden"], GRID["dropout"]):
                hp = dict(lr=lr, hidden=h, dropout=dp, wd=1e-4)
                a = eval_ddh(inp_tr[tp], ytri_t, ytri_e, inp_tr[vp], yvai_t, yvai_e,
                             hp, at, surv_in, tau_in, 1000 + r, n_seed=1)
                if a > best_in: best_in, best = a, hp
            ta = eval_ddh(inp_tr, ytr_t, ytr_e, inp_te, yte_t, yte_e, best, at, surv_tr, tau, r*10)
            tuned_aucs.append(ta); bests.append(best)
            print(f"[ddh {mech}] split{r} fixed={fa:.4f} tuned={ta:.4f} best={best}", flush=True)
        out.append(dict(setting=mech, fixed_mean=float(np.mean(fixed_aucs)),
                        tuned_mean=float(np.mean(tuned_aucs)),
                        delta=float(np.mean(tuned_aucs)-np.mean(fixed_aucs)),
                        fixed=[round(x,4) for x in fixed_aucs], tuned=[round(x,4) for x in tuned_aucs]))
    pd.DataFrame(out).to_csv("ddh_tuned_pbc2.csv", index=False)
    print("\n=== DDH tuned (PBC2 t0=0) ===")
    for o in out:
        print(f"{o['setting']:5s} fixed={o['fixed_mean']:.4f} tuned={o['tuned_mean']:.4f} delta={o['delta']:+.4f}")

if __name__ == "__main__":
    run()
