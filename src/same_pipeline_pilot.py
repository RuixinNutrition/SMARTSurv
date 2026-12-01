# -*- coding: utf-8 -*-
"""same_pipeline_pilot.py  (批注3: 同管线 sensitivity)
Compare GRU-D under two input pipelines on the SAME task:
  (a) raw sequence + missingness mask  (current protocol; "missingness-aware")
  (b) KNN-imputed sequence, mask all-ones  ("impute-then-model", same pipeline as Cox/RSF/XGB)
This separates model-capability effect from pipeline effect.
Cells: PBC2 + AIDS, MNAR0.6, t0 = first landmark. fixed-setup, 2-seed avg.
"""
import os, sys, numpy as np, pandas as pd, torch
from sksurv.util import Surv
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import load_pbc2, load_aids, build_landmark, timed_auc, seq_tensors, inject_missing
from benchmark_deep2_multitask import (GRUD_drop, train_dl, SEED, B, N_SEED)
torch.set_num_threads(4)

def make_gru(nf, hp): return GRUD_drop(nf, hidden=hp["hidden"], dropout=hp["dropout"])

def eval_gru(Xin, ytr_t, ytr_e, Xte, yte_t, yte_e, at, surv_tr, seed_base):
    nf = Xin.shape[2]; aucs = []
    for s in range(N_SEED):
        m = train_dl(make_gru(nf, dict(hidden=32, dropout=0.3)), Xin, ytr_t, ytr_e, seed=seed_base + s)
        m.eval()
        with torch.no_grad(): sc = m(Xte).numpy()
        aucs.append(timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
    return float(np.mean(aucs))

def run(dkey):
    data = load_pbc2() if dkey == "pbc2" else load_aids()
    t0 = float(data["landmarks"][0]); at = t0 + data["horizon"]; mech, rate = "MNAR", 0.6
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    idx = np.where(at_risk)[0]
    out = []
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx); cut = int(0.7*len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        Xs, Ms = seq_tensors(data, t0, mech, rate, rng)   # raw seq + mask
        raw = torch.cat([Xs, Ms], dim=2); raw_tr, raw_te = raw[tr], raw[te]
        # impute raw seq with train-column means for masked entries; mask -> all ones
        nf = Xs.shape[2]
        Xfull = Xs.clone()
        for f in range(nf):
            colvals = Xs[tr][:, :, f][Ms[tr][:, :, f] > 0]
            mval = float(colvals.mean()) if len(colvals) > 0 else 0.0
            Xfull[Xs[:, :, f] == 0, f] = mval
        Mfull = torch.ones_like(Ms)
        imp = torch.cat([Xfull, Mfull], dim=2); imp_tr, imp_te = imp[tr], imp[te]
        raw_auc = eval_gru(raw_tr, ytr_t, ytr_e, raw_te, yte_t, yte_e, at, surv_tr, r*10)
        imp_auc = eval_gru(imp_tr, ytr_t, ytr_e, imp_te, yte_t, yte_e, at, surv_tr, r*10)
        out.append(dict(dataset=dkey, split=r, raw_mask_auc=round(raw_auc,4), imputed_auc=round(imp_auc,4)))
        print(f"[{dkey}] split{r} raw+mask={raw_auc:.4f} imputed={imp_auc:.4f}", flush=True)
    return out

if __name__ == "__main__":
    res = []
    for dk in ["pbc2", "aids"]: res += run(dk)
    df = pd.DataFrame(res)
    df.to_csv("same_pipeline_gru_mnar06.csv", index=False)
    print("\n=== GRU-D raw+mask vs imputed (MNAR0.6) ===")
    print(df.groupby("dataset")[["raw_mask_auc","imputed_auc"]].mean().round(4).to_string())
