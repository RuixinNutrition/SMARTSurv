# -*- coding: utf-8 -*-
"""benchmark_supp_arms.py
Supplementary family/variant baselines under the SAME fixed protocol as the main nine-model
benchmark. These arms do NOT enter the main ranking or the Friedman/Nemenyi analysis; they
are reported as a supplementary sensitivity table only.

Arms (impute-then-model tabular pipeline, same StandardScaler / KNN impute / drop-constant
treatment as Cox, RSF and XGBoost):
  - aft_weibull     : Weibull accelerated failure time model (lifelines MLE)
  - aft_lognormal   : LogNormal AFT
  - aft_loglogistic : LogLogistic AFT
  - sksurv_gbm       : gradient boosting survival analysis (Cox partial likelihood loss)
  - extra_trees     : extra survival trees, bagging forest settings mirroring RSF

Scope: full data + MNAR 0.4 / 0.6, all landmark tasks, B=5 splits. Output columns match
benchmark_newbaselines_lm.csv.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, ExtraSurvivalTrees
from lifelines import WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl,
    load_epileptic, build_landmark, inject_missing, impute_pair, drop_constant,
    timed_auc, DATA_DIR, SEED)

B = 5
LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "HEART": load_heartvalve,
           "CSL": load_csl, "EPI": load_epileptic}
SETTINGS = [("full", "-", 0.0), ("missing", "MNAR", 0.4), ("missing", "MNAR", 0.6)]


def fit_aft(dist, Xtr, ytr_t, ytr_e):
    df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
    m = dist()
    m.fit(df, duration_col="_t", event_col="_e", show_progress=False)
    return m


def score_aft(m, Xte):
    # Longer expected survival => lower risk; risk score is minus the expectation.
    return (-m.predict_expectation(Xte).values)


def fit_sksurv(kind, Xtr, ytr_t, ytr_e):
    if kind == "gbm":
        m = GradientBoostingSurvivalAnalysis(n_estimators=100, learning_rate=0.1,
                                             max_depth=3, random_state=SEED)
    else:
        m = ExtraSurvivalTrees(n_estimators=200, min_samples_split=8,
                               min_samples_leaf=4, random_state=SEED, n_jobs=4)
    m.fit(Xtr.astype(float), Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
    return m


def run_cells(key, data, out):
    rows = []
    for t0 in data["landmarks"]:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            print(f"[{key}] t0={t0} at-risk={len(idx)} <40, skip", flush=True)
            continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()

        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

            def rec(setting, mech, rate, model, auc):
                rows.append(dict(dataset=key, landmark=t0, setting=setting,
                                 mechanism=mech, rate=rate, model=model, auc=float(auc)))

            for (setting, mech, rate) in SETTINGS:
                if setting == "full":
                    scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
                    Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)),
                                          columns=Xfull.columns, index=Xfull.index)
                    XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
                    XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
                else:
                    mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
                    Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
                    sc2 = StandardScaler().fit(Xtri.astype(float))
                    XtrF = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
                    XteF = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)

                Xtr2, _ = drop_constant(XtrF, XtrF); colsC = list(Xtr2.columns)
                Xte2 = XteF[colsC]

                # AFT family
                for name, dist in [("aft_weibull", WeibullAFTFitter),
                                   ("aft_lognormal", LogNormalAFTFitter),
                                   ("aft_loglogistic", LogLogisticAFTFitter)]:
                    try:
                        m = fit_aft(dist, Xtr2[colsC], ytr_t, ytr_e)
                        rec(setting, mech, rate, name,
                            timed_auc(score_aft(m, Xte2[colsC]), surv_tr, surv_te, at))
                    except Exception:
                        rec(setting, mech, rate, name, np.nan)

                # sksurv tree variants
                for name, kind in [("sksurv_gbm", "gbm"), ("extra_trees", "et")]:
                    try:
                        m = fit_sksurv(kind, Xtr2[colsC], ytr_t, ytr_e)
                        rec(setting, mech, rate, name,
                            timed_auc(m.predict(Xte2[colsC].astype(float)), surv_tr, surv_te, at))
                    except Exception:
                        rec(setting, mech, rate, name, np.nan)

            print(f"[{key}] t0={t0} repeat {r} done", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def main():
    out = os.path.join(DATA_DIR, "results", "benchmark_supp_arms.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_rows = []
    for key, loader in LOADERS.items():
        all_rows += run_cells(key, loader(), out)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("SUPP ARMS done:", len(all_rows), "rows ->", out)


if __name__ == "__main__":
    main()
