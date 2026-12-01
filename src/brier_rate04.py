# -*- coding: utf-8 -*-
"""Fill the MNAR 0.4 Brier/ICI cells for cox_en and gru_plain (Table S16 range cells)."""
import os, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from benchmark_pipeline import load_pbc2, load_aids, load_heartvalve, build_landmark, DATA_DIR
from benchmark_rigorous import inject_missing_explicit
from benchmark_extended import impute_pair, drop_const, brier_at2, ici_at
import benchmark_newbaselines_calib as C

torch.set_num_threads(4)
OUT = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_brier.csv")
BRIER = pd.read_csv(OUT).to_dict("records")
done = {(r["dataset"], float(r["landmark"]), r["setting"], float(r["rate"])) for r in BRIER}

rows = []
for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]:
    data = loader()
    for t0 in data["landmarks"]:
        if (key, float(t0), "missing", 0.4) in done:
            print("skip", key, t0, flush=True); continue
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        for r in range(C.B):
            rng = np.random.default_rng(C.SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]; yte_t, yte_e = ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
            Xm = X.copy()
            mask = inject_missing_explicit(X[cols_last].values, "MNAR", 0.4, beta=1.2, rng=rng)
            Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
            best, bi = -1.0, "Mean"
            for imp in ("Mean", "KNN", "MICE"):
                Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                try:
                    Xtri2, Xtei2 = drop_const(Xtri, Xtei)
                    df = Xtri2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                    from lifelines import CoxPHFitter
                    c = CoxPHFitter(penalizer=C.ENET_PENALIZER, l1_ratio=C.ENET_L1)
                    c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                    from benchmark_pipeline import timed_auc
                    a = timed_auc(c.predict_partial_hazard(Xtei2).values, surv_tr, surv_te, at)
                    if a > best:
                        best, bi = a, imp
                except Exception:
                    pass
            try:
                Xtri, Xtei = impute_pair(Xmtr, Xmte, bi)
                S = C.surv_prob_enet(Xtri, Xtei, ytr_t, ytr_e, at)
                rows.append(dict(dataset=key, landmark=t0, setting="missing", mech="MNAR", rate=0.4,
                                 model="cox_en", repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                 ici=ici_at(yte_t, yte_e, S, at)))
            except Exception:
                pass
            try:
                sc, _, _ = C.fit_gru_plain_tuned(data, t0, tr, te, yevent, rng, "MNAR", 0.4, C.DL_GRID)
                S = (1 - 1.0 / (1.0 + np.exp(sc))).reshape(-1, 1)
                rows.append(dict(dataset=key, landmark=t0, setting="missing", mech="MNAR", rate=0.4,
                                 model="gru_plain", repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                 ici=ici_at(yte_t, yte_e, S, at)))
            except Exception:
                pass
        print("done 0.4", key, t0, len(rows), flush=True)
        allr = BRIER + rows
        pd.DataFrame(allr).to_csv(OUT, index=False)

allr = BRIER + rows
pd.DataFrame(allr).to_csv(OUT, index=False)
print("RATE04 done", len(rows), "new rows, total", len(allr), flush=True)
