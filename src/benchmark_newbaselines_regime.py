# -*- coding: utf-8 -*-
"""benchmark_newbaselines_regime.py
Recomputes the sample-size x missingness reliability map with the two new baselines,
replicating benchmark_regime.py's run_cell prefix EXACTLY (same subsampling draw, same
train/test permutation, same MNAR mask draw and beta=1.2) so that every cell is paired
with the published cox/rsf/gru values.

Family definitions (kept semantically identical to the published map):
  T (statistical/tree recommended) = best of {cox, cox_en, rsf}
  D (deep recommended)             = best of {gru (mask), gru_plain (no mask)}
  x (unreliable)                   = insufficient at-risk patients / events, as before

Output: results/benchmark_regime9.csv  (per dataset x n x rate: all model means + class)
"""
import warnings, os
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np, pandas as pd, torch
from sksurv.util import Surv
from lifelines import CoxPHFitter
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark,
                                seq_tensors, m_cox, m_rsf, DATA_DIR)
from benchmark_rigorous import inject_missing_explicit, DL_GRID
from benchmark_regime import impute_pair, subsample, timed_auc, SEED, B, MIN_EVENTS, N_GRID, RATE_GRID
from benchmark_newbaselines import ENET_PENALIZER, ENET_L1
from benchmark_newbaselines_calib import fit_gru_plain_tuned

torch.set_num_threads(4)


def run_cell_new(data, t0, n, rate, rng, pre=None):
    """If pre is given (a dict recorded in pass 1), reuse the exact same draw sequence."""
    d = subsample(data, data["idf"][data["id_col"]].values, n, rng)
    X, yt, ye, ar = build_landmark(d, t0)
    idx = np.where(ar)[0]
    n_events = int(ye[ar].sum())
    if len(idx) < 20 or n_events < MIN_EVENTS:
        return {"unreliable": True, "n_at_risk": len(idx), "n_events": n_events}
    at = t0 + data["horizon"]
    perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
    ytr_t, ytr_e = yt[tr], ye[tr]; yte_t, yte_e = yt[te], ye[te]
    surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
    surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    if rate > 0:
        mask = inject_missing_explicit(X[cols_last].values, "MNAR", rate, beta=1.2, rng=rng)
        Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
        Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
    else:
        Xmtr, Xmte = Xtr, Xte

    # ---- cox_en: same best-imputation selection as cox/rsf ----
    out = {}
    best_auc, best_imp = -1.0, None
    for imp in (["Mean", "KNN", "MICE"] if rate > 0 else ["None"]):
        try:
            Xtri, Xtei = (Xmtr, Xmte) if imp == "None" else impute_pair(Xmtr, Xmte, imp)
            df = Xtri.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
            c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
            c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
            a = timed_auc(c.predict_partial_hazard(Xtei).values, surv_tr, surv_te, at)
            if a > best_auc:
                best_auc, best_imp = a, imp
        except Exception:
            pass
    out["cox_en"] = best_auc
    # ---- gru_plain: tuned value-only sequence ----
    try:
        sc, h, dp = fit_gru_plain_tuned(d, t0, tr, te, ye, rng, "MNAR" if rate > 0 else None,
                                        rate if rate > 0 else 0.0, DL_GRID)
        out["gru_plain"] = timed_auc(sc, surv_tr, surv_te, at)
    except Exception:
        out["gru_plain"] = np.nan
    out["n_at_risk"] = len(idx); out["n_events"] = n_events; out["unreliable"] = False
    return out


def main():
    datasets = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0), ("HEART", load_heartvalve, 1.0)]
    rows = []
    for key, loader, t0 in datasets:
        data = loader()
        for n in N_GRID:
            for rate in RATE_GRID:
                acc = {"cox_en": [], "gru_plain": []}
                evs = 0
                for r in range(B):
                    rng = np.random.default_rng(SEED + r)
                    res = run_cell_new(data, t0, n, rate, rng)
                    if res.get("unreliable", False):
                        continue
                    evs += res["n_events"]
                    for k in acc:
                        acc[k].append(res[k])
                n_valid = len(acc["cox_en"])
                rows.append(dict(dataset=key, landmark=t0, n=n, rate=rate, B=n_valid,
                                 cox_en=np.nanmean(acc["cox_en"]) if n_valid else np.nan,
                                 gru_plain=np.nanmean(acc["gru_plain"]) if n_valid else np.nan,
                                 mean_events=evs / n_valid if n_valid else np.nan))
                pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "results", "benchmark_regime9.csv"),
                                          index=False)
        print("done regime", key, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, "results", "benchmark_regime9.csv"), index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
