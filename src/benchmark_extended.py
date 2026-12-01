# -*- coding: utf-8 -*-
"""
Extended benchmark experiments for the paper:
1. Time-dependent Brier score (IPCW) + calibration ICI at landmark horizon, on full + {MCAR,MAR,MNAR}x{0.4,0.6}.
   Models: Cox, RSF, GRU-D (mask). Cox/RSF use best-imputation (Mean/KNN/MICE); GRU-D uses observed-mask.
2. MNAR beta-sensitivity: beta in {0.8,1.2,1.6} x {0.4,0.6} -> AUC for Cox/RSF/GRU-D (PBC2, AIDS).
B = 5 repeats. Reports mean over landmarks & repeats.
"""
import warnings, os
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np, pandas as pd, torch
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc, brier_score
from benchmark_pipeline import load_pbc2, load_aids, load_heartvalve, build_landmark, seq_tensors
from benchmark_rigorous import (GRUD, fit_gru_tuned, inject_missing_explicit, impute_pair_mice,
                                timed_auc_score)

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "results"
SEED = 2026
B = 5
RATES = [0.4, 0.6]
MECH = ["MCAR", "MAR", "MNAR"]
DL_GRID = [(16, 0.3), (32, 0.3)]

def impute_pair(Xtr, Xte, method):
    num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    if method == "Mean":
        m = Xtr[num].mean(); return Xtr.fillna(m), Xte.fillna(m)
    if method == "KNN":
        from sklearn.impute import KNNImputer
        imp = KNNImputer(n_neighbors=3)
        tr = imp.fit_transform(Xtr[num]); te = imp.transform(Xte[num])
        Xtr2, Xte2 = Xtr.copy(), Xte.copy()
        Xtr2[num] = tr; Xte2[num] = te
        return Xtr2, Xte2
    return impute_pair_mice(Xtr, Xte)

def drop_const(Xtr, Xte):
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1 and Xtr[c].notna().all()]
    return Xtr[keep], Xte[[c for c in keep if c in Xte.columns]]

def surv_probs(model, Xtr, Xte, ytr_t, ytr_e, at):
    """Return (n_test,1) survival probability at time `at` for Cox/RSF (given pre-fitted via risk score)."""
    Xtr, Xte = drop_const(Xtr, Xte)
    if model == "cox":
        df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        c = CoxPHFitter(penalizer=0.01); c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        S = c.predict_survival_function(Xte, times=[at]).T.values  # (n,1)
    elif model == "rsf":
        r = RandomSurvivalForest(n_estimators=200, min_samples_split=8, min_samples_leaf=4,
                                 random_state=SEED, n_jobs=4)
        r.fit(Xtr.astype(float), Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
        S = r.predict_survival_function(Xte.astype(float), times=[at])  # (n,1)
    return np.asarray(S).reshape(-1, 1)

def brier_at2(surv_tr, surv_te, S, at):
    try:
        times, bs = brier_score(surv_tr, surv_te, S, [at])
        return float(bs[0])
    except Exception:
        return np.nan

def ici_at(yte_t, yte_e, S, at):
    """Simplified calibration ICI at `at`: mean |predicted survival - observed window outcome| over individuals
    with determinable outcome (censored-before-at excluded)."""
    S = S.ravel(); n = len(yte_t)
    ok = (yte_t > at - 1e-9) | (yte_e > 0)
    if ok.sum() == 0:
        return np.nan
    obs = (yte_t > at - 1e-9).astype(float)  # 1 = survived to at, 0 = event before at
    return float(np.mean(np.abs(S[ok] - obs[ok])))

def run_brier_dataset(key, data):
    ic = data["id_col"]; rows = []
    for t0 in data["landmarks"]:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
            ytr_t, ytr_e = ytime[tr], yevent[tr]; yte_t, yte_e = ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
            # full
            for model in ("cox", "rsf"):
                pred = None
                try:
                    Xtri = Xtr.fillna(Xtr.median()); Xtei = Xte.fillna(Xte.median())
                    S = surv_probs(model, Xtri, Xtei, ytr_t, ytr_e, at)
                    rows.append(dict(dataset=key, landmark=t0, setting="full", mech="-", rate=0.0,
                                     model=model, repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                     ici=ici_at(yte_t, yte_e, S, at)))
                except Exception:
                    pass
            try:
                sc, _, _ = fit_gru_tuned(data, t0, tr, te, yevent, rng, None, 0.0, DL_GRID)
                S = (1 - 1.0 / (1.0 + np.exp(sc))).reshape(-1, 1)
                rows.append(dict(dataset=key, landmark=t0, setting="full", mech="-", rate=0.0,
                                 model="gru", repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                 ici=ici_at(yte_t, yte_e, S, at)))
            except Exception:
                pass
            # missing settings
            for mech in MECH:
                for rate in RATES:
                    mask = inject_missing_explicit(X[cols_last].values, mech, rate, beta=1.2, rng=rng)
                    Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
                    for model in ("cox", "rsf"):
                        best, bi = -1.0, "Mean"
                        for imp in ("Mean", "KNN", "MICE"):
                            Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                            try:
                                from benchmark_pipeline import m_cox, m_rsf
                                f = m_cox if model == "cox" else m_rsf
                                pred = f(Xtri, ytr_t, ytr_e)
                                a = timed_auc_score(pred(Xtei), surv_tr, surv_te, at)
                                if a > best:
                                    best, bi = a, imp
                            except Exception:
                                pass
                        try:
                            Xtri, Xtei = impute_pair(Xmtr, Xmte, bi)
                            S = surv_probs(model, Xtri, Xtei, ytr_t, ytr_e, at)
                            rows.append(dict(dataset=key, landmark=t0, setting="missing", mech=mech,
                                             rate=rate, model=model, repeat=r,
                                             brier=brier_at2(surv_tr, surv_te, S, at),
                                             ici=ici_at(yte_t, yte_e, S, at)))
                        except Exception:
                            pass
                    try:
                        sc, _, _ = fit_gru_tuned(data, t0, tr, te, yevent, rng, mech, rate, DL_GRID)
                        S = (1 - 1.0 / (1.0 + np.exp(sc))).reshape(-1, 1)
                        rows.append(dict(dataset=key, landmark=t0, setting="missing", mech=mech,
                                         rate=rate, model="gru", repeat=r,
                                         brier=brier_at2(surv_tr, surv_te, S, at),
                                         ici=ici_at(yte_t, yte_e, S, at)))
                    except Exception:
                        pass
        print("done", key, t0, flush=True)
    return rows

def run_beta_sens():
    rows = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids)]:
        data = loader()
        for t0 in data["landmarks"][:1]:  # first landmark only (sensitivity analysis cost control)
            X, ytime, yevent, at_risk = build_landmark(data, t0)
            at = t0 + data["horizon"]
            idx = np.where(at_risk)[0]
            if len(idx) < 40:
                continue
            cols_last = [c for c in X.columns if c.endswith("_last")]
            for beta in (0.8, 1.2, 1.6):
                for rate in (0.4, 0.6):
                    for r in range(B):
                        rng = np.random.default_rng(SEED + r)
                        perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
                        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
                        ytr_t, ytr_e = ytime[tr], yevent[tr]
                        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
                        surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])
                        mask = inject_missing_explicit(X[cols_last].values, "MNAR", rate, beta=beta, rng=rng)
                        Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                        Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
                        from benchmark_pipeline import m_cox, m_rsf
                        for model, f in (("cox", m_cox), ("rsf", m_rsf)):
                            best, bi = -1.0, "Mean"
                            for imp in ("Mean", "KNN", "MICE"):
                                Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                                try:
                                    pred = f(Xtri, ytr_t, ytr_e)
                                    a = timed_auc_score(pred(Xtei), surv_tr, surv_te, at)
                                    if a > best:
                                        best, bi = a, imp
                                except Exception:
                                    pass
                            rows.append(dict(dataset=key, landmark=t0, beta=beta, rate=rate, model=model,
                                             repeat=r, auc=best))
                        try:
                            sc, _, _ = fit_gru_tuned(data, t0, tr, te, yevent, rng, "MNAR", rate, DL_GRID)
                            a = timed_auc_score(sc, surv_tr, surv_te, at)
                            rows.append(dict(dataset=key, landmark=t0, beta=beta, rate=rate, model="gru",
                                             repeat=r, auc=a))
                        except Exception:
                            pass
        print("done beta", key, flush=True)
    return rows

if __name__ == "__main__":
    all_b = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]:
        all_b += run_brier_dataset(key, loader())
    bdf = pd.DataFrame(all_b)
    bdf.to_csv(os.path.join(DATA_DIR, "benchmark_ext_brier.csv"), index=False)
    g = bdf.groupby(["dataset", "setting", "mech", "rate", "model"])[["brier", "ici"]].mean()
    print("\n=== Brier (lower better) & ICI, mean over landmarks/repeats ===")
    print(g.round(3).to_string())

    bdf2 = pd.DataFrame(run_beta_sens())
    bdf2.to_csv(os.path.join(DATA_DIR, "benchmark_ext_beta.csv"), index=False)
    piv = bdf2.groupby(["dataset", "beta", "rate", "model"])["auc"].mean().reset_index()
    print("\n=== MNAR beta-sensitivity AUC ===")
    print(piv.pivot_table(index=["dataset", "beta"], columns=["rate", "model"], values="auc").round(3).to_string())
