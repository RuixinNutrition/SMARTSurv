"""
Regime plot A: sample-size x missingness -> recommended model class.
For each dataset, subsample patients to n in {100,150,200,250}, inject missingness at
rate in {0,0.3,0.4,0.5,0.6,0.7}, fit robust class (Cox/RSF, best-imputation) vs DL (GRU-D, mask),
compare time-dependent AUC over B repeats at the dataset's first landmark.
Output: per-cell mean AUC per model + recommended class.
"""
import warnings, os, math
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc
import xgboost as xgb
from scipy import stats as sstats

from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark,
                                seq_tensors, m_cox, m_rsf)
from benchmark_rigorous import (GRUD, fit_gru_tuned, impute_pair_mice, cindex,
                                inject_missing_explicit)

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "results"
SEED = 2026
B = 10
MIN_EVENTS = 15   # minimum at-risk events at landmark for a reliable AUC estimate
N_GRID = [100, 150, 200, 250]
RATE_GRID = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
DL_GRID = [(16, 0.3), (32, 0.3)]  # reduced for exploratory map

def impute_pair(Xtr, Xte, method):
    num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    if method == "Mean":
        m = Xtr[num].mean(); return Xtr.fillna(m), Xte.fillna(m)
    if method == "KNN":
        imp = KNNImputer(n_neighbors=3)
        Xtr2, Xte2 = Xtr.copy(), Xte.copy()
        Xtr2[num] = imp.fit_transform(Xtr[num]); Xte2[num] = imp.transform(Xte[num])
        return Xtr2, Xte2
    return impute_pair_mice(Xtr, Xte)

def subsample(data, ids_pool, n, rng):
    ids = rng.choice(ids_pool, size=n, replace=False)
    ic = data["id_col"]
    long = data["long"][data["long"][ic].isin(ids)].reset_index(drop=True)
    idf = data["idf"][data["idf"][ic].isin(ids)].reset_index(drop=True)
    d = dict(data); d["long"] = long; d["idf"] = idf
    return d

def timed_auc(score, surv_tr, surv_te, at):
    at = min(at, float(np.quantile(surv_tr["time"], 0.95)))
    t_min, t_max = float(surv_te["time"].min()), float(surv_te["time"].max())
    if not np.isfinite(at) or t_max <= t_min:
        return np.nan
    if at <= t_min:  # horizon falls before earliest test observation: shift inward
        at = t_min + 0.5 * (t_max - t_min)
    at = min(at, t_max - 1e-6)
    _, m = cumulative_dynamic_auc(surv_tr, surv_te, score, [at])
    return float(m)

def run_cell(data, t0, n, rate, rng):
    # split at full then subsample train/test from subsampled cohort? simpler: subsample cohort, then split
    d = subsample(data, data["idf"][data["id_col"]].values, n, rng)
    X, yt, ye, ar = build_landmark(d, t0)
    idx = np.where(ar)[0]
    n_events = int(ye[ar].sum())
    if len(idx) < 20 or n_events < MIN_EVENTS:
        return {"n_at_risk": len(idx), "n_events": n_events, "unreliable": True}
    at = t0 + data["horizon"]
    perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    ytr_t, ytr_e = yt[tr], ye[tr]; yte_t, yte_e = yt[te], ye[te]
    surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
    surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
    cols_last = [c for c in X.columns if c.endswith("_last")]
    out = {}
    if rate > 0:
        mask = inject_missing_explicit(X[cols_last].values, "MNAR", rate, beta=1.2, rng=rng)
        Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
        Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
    else:
        Xmtr, Xmte = Xtr, Xte
    for model, f in [("cox", m_cox), ("rsf", m_rsf)]:
        best_auc, best_imp = -1.0, None
        for imp in (["Mean","KNN","MICE"] if rate > 0 else ["None"]):
            try:
                Xtri, Xtei = (Xmtr, Xmte) if imp == "None" else impute_pair(Xmtr, Xmte, imp)
                pred = f(Xtri, ytr_t, ytr_e)
                a = timed_auc(pred(Xtei), surv_tr, surv_te, at)
                if a > best_auc:
                    best_auc, best_imp = a, imp
            except Exception:
                pass
        out[model] = (best_auc, best_imp)
    try:
        sc, h, dp = fit_gru_tuned(d, t0, tr, te, ye, rng, "MNAR" if rate > 0 else None,
                                  rate if rate > 0 else 0.0, DL_GRID)
        out["gru"] = (timed_auc(sc, surv_tr, surv_te, at), "Mask")
    except Exception:
        out["gru"] = (np.nan, "Mask")
    out["n_at_risk"] = len(idx); out["n_events"] = n_events; out["unreliable"] = False
    return out

def main():
    datasets = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0), ("HEART", load_heartvalve, 1.0)]
    rows = []
    for key, loader, t0 in datasets:
        data = loader()
        for n in N_GRID:
            for rate in RATE_GRID:
                aucs = {"cox": [], "rsf": [], "gru": []}
                evs = 0
                for r in range(B):
                    rng = np.random.default_rng(SEED + r)
                    res = run_cell(data, t0, n, rate, rng)
                    if res is None or res.get("unreliable", False):
                        continue
                    evs += res["n_events"]
                    for k in aucs:
                        aucs[k].append(res[k][0])
                n_valid = len(aucs["cox"])
                if n_valid < 3:
                    rows.append(dict(dataset=key, landmark=t0, n=n, rate=rate, B=n_valid,
                                     cox=np.nan, rsf=np.nan, gru=np.nan, rob=np.nan,
                                     recommended="insufficient-events"))
                    continue
                m = {k: np.nanmean(v) for k, v in aucs.items()}
                rob = m["cox"] if (not np.isnan(m["cox"]) and m["cox"] >= m["rsf"]) else m["rsf"]
                if not np.isnan(rob) and not np.isnan(m["gru"]):
                    cls = "Tree/Stat" if rob >= m["gru"] else "DL"
                elif not np.isnan(rob):
                    cls = "Tree/Stat"
                elif not np.isnan(m["gru"]):
                    cls = "DL"
                else:
                    cls = "NA"
                rows.append(dict(dataset=key, landmark=t0, n=n, rate=rate, B=n_valid,
                                 cox=m["cox"], rsf=m["rsf"], gru=m["gru"], rob=rob,
                                 recommended=cls, mean_events=evs / n_valid))
        print("done", key, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, "benchmark_regime.csv"), index=False)
    print("\n=== recommended model class per (dataset, n, rate) ===")
    p = df.pivot_table(index="n", columns=["dataset", "rate"], values="recommended", aggfunc="first")
    print(p.to_string())
    print("\n=== mean AUC (robust vs GRU) + mean_events ===")
    print(df[["dataset","n","rate","B","mean_events","cox","rsf","gru","recommended"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
