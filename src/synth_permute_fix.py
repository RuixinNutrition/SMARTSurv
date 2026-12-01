# -*- coding: utf-8 -*-
"""Permuted-signal control on the linear synthetic cohort, done at the cohort level so
that both the tabular and the sequence view see the same destroyed signal."""
import numpy as np, pandas as pd
import benchmark_synthetic as S
from benchmark_synthetic import gen_cohort, build_landmark
from benchmark_pipeline import drop_constant, seq_tensors, timed_auc
from benchmark_rigorous import inject_missing_explicit
from benchmark_newbaselines import PlainGRU, train_dl, ENET_PENALIZER, ENET_L1
from sksurv.util import Surv
from pathlib import Path
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
import torch

SEED = 2026
data = gen_cohort(nonlinear=False)
rng = np.random.default_rng(999)
data = dict(data)
data["long"] = data["long"].copy()
data["long"]["X1"] = rng.permutation(data["long"]["X1"].values)

t0 = 0.8; at = 1.8
X, yt, ye, ar = build_landmark(data, t0)
idx = np.where(ar)[0]
rows = []
for r in range(10):
    rng = np.random.default_rng(SEED + r)
    perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
    surv_tr = Surv.from_arrays(event=ye[tr].astype(bool), time=yt[tr])
    surv_te = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
    sc = StandardScaler().fit(X.iloc[tr].astype(float))
    Xtr = pd.DataFrame(sc.transform(X.iloc[tr].astype(float)), columns=X.columns)
    Xte = pd.DataFrame(sc.transform(X.iloc[te].astype(float)), columns=X.columns)
    Xtr = Xtr.fillna(Xtr.median()); Xte = Xte.fillna(Xtr.median())
    Xt2, Xe2 = drop_constant(Xtr, Xte)
    try:
        df = Xt2.copy(); df["_t"] = yt[tr]; df["_e"] = ye[tr]
        c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
        c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        a1 = timed_auc(c.predict_partial_hazard(Xe2).values, surv_tr, surv_te, at)
    except Exception:
        a1 = np.nan
    try:
        Xseq, _ = seq_tensors(data, t0, None, 0.0, rng)
        ps = []
        for s in range(2):
            m = PlainGRU(Xseq.shape[2], hidden=32)
            m = train_dl(m, Xseq[tr], ye[tr], seed=r * 10 + s)
            m.eval()
            with torch.no_grad():
                ps.append(m(Xseq).numpy())
        a2 = S.auc(np.mean(ps, 0)[te], surv_tr, surv_te, at)
    except Exception:
        a2 = np.nan
    rows.append(dict(split=r, cox_en=a1, gru_plain=a2))
    print(f"perm split{r} cox_en={a1:.3f} gru_plain={a2:.3f}", flush=True)
d = pd.DataFrame(rows)
print("MEAN", d[["cox_en", "gru_plain"]].mean().round(4).to_dict())
d.to_csv(Path(__file__).resolve().parent.parent / "results" / "benchmark_newbaselines_synth_permute.csv", index=False)
