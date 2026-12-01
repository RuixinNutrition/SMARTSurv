# -*- coding: utf-8 -*-
"""benchmark_supp_tuning_trees.py
Inner-validation tuning sensitivity for the two tree baselines (RSF, XGBoost) on the same
representative cells used by Table S33 (PBC2 t0=0, AIDS t0=6; full data and 60% MNAR).

Protocol mirrors the main fixed setup: B=5 outer 70/30 splits; the inner 80/20 hold-out is
carved from the outer training split. Grid candidates are scored by inner time-dependent
AUC, the best candidate is refit on the full outer training split and evaluated on the outer
test split. Fixed-setup and tuned AUC are recorded per split so the delta is within-batch.

This extends the Table S33 evidence (deep models + Cox-EN penalty grid) to the tree family;
it does not alter the main ranking.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_pipeline import (load_pbc2, load_aids, build_landmark, inject_missing,
    impute_pair, drop_constant, timed_auc, DATA_DIR, SEED)

B = 5
CELLS = [("PBC2", load_pbc2, 0.0), ("AIDS", load_aids, 6.0)]
SETTINGS = [("full", "-", 0.0), ("missing", "MNAR", 0.6)]

RSF_GRID = [dict(n_estimators=n, min_samples_split=8, min_samples_leaf=leaf)
            for n in (100, 200) for leaf in (4, 8)]
XGB_GRID = [dict(eta=e, max_depth=d, subsample=s, colsample_bytree=0.8,
                 min_child_weight=2, num_boost_round=200)
            for e in (0.05, 0.1) for d in (3, 4) for s in (0.8, 1.0)]
RSF_FIXED = dict(n_estimators=200, min_samples_split=8, min_samples_leaf=4)
XGB_FIXED = dict(eta=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=2, num_boost_round=200)


def fit_rsf(Xtr, ytr_t, ytr_e, params):
    m = RandomSurvivalForest(random_state=SEED, n_jobs=4, **params)
    m.fit(Xtr.astype(float), Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
    return m


def fit_xgb(Xtr, ytr_t, ytr_e, params):
    p = dict(objective="survival:cox", eval_metric="cox-nloglik",
             colsample_bytree=0.8, min_child_weight=2)
    p.update({k: v for k, v in params.items() if k != "num_boost_round"})
    d = xgb.DMatrix(Xtr.astype(float), label=ytr_t)
    d.set_weight(ytr_e.astype(float))
    return xgb.train(p, d, num_boost_round=params["num_boost_round"])


def score_xgb(m, Xte):
    return m.predict(xgb.DMatrix(Xte.astype(float)))


def run_cell(key, loader, t0):
    data = loader()
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    rows = []

    for setting, mech, rate in SETTINGS:
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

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

            Xtr2, _ = drop_constant(XtrF, XtrF); cc = list(Xtr2.columns)
            Xte2 = XteF[cc]

            # inner hold-out 80/20 from outer train (positions aligned with Xtr2 rows)
            rng2 = np.random.default_rng(SEED + r + 1000)
            pos = np.arange(len(tr)); perm_in = rng2.permutation(pos)
            cut_in = int(0.8 * len(perm_in))
            itr_pos, ite_pos = perm_in[:cut_in], perm_in[cut_in:]
            in_tr, in_te = tr[itr_pos], tr[ite_pos]
            surv_in_tr = Surv.from_arrays(event=yevent[in_tr].astype(bool), time=ytime[in_tr])
            surv_in_te = Surv.from_arrays(event=yevent[in_te].astype(bool), time=ytime[in_te])

            for model, grid, fixed, fit, score in [
                ("rsf", RSF_GRID, RSF_FIXED, fit_rsf, lambda m, X: m.predict(X.astype(float))),
                ("xgb", XGB_GRID, XGB_FIXED, fit_xgb, score_xgb),
            ]:
                # fixed setup
                try:
                    m_fix = fit(Xtr2[cc], ytr_t, ytr_e, fixed)
                    fix_auc = timed_auc(score(m_fix, Xte2[cc]), surv_tr, surv_te, at)
                except Exception:
                    fix_auc = np.nan
                # inner grid selection
                best_auc, best_params = -np.inf, None
                try:
                    for params in grid:
                        m_in = fit(Xtr2.iloc[itr_pos][cc], ytime[in_tr], yevent[in_tr], params)
                        inner_auc = timed_auc(score(m_in, Xtr2.iloc[ite_pos][cc]),
                                              surv_in_tr, surv_in_te, at)
                        if np.isfinite(inner_auc) and inner_auc > best_auc:
                            best_auc, best_params = inner_auc, params
                    m_best = fit(Xtr2[cc], ytr_t, ytr_e, best_params)
                    tun_auc = timed_auc(score(m_best, Xte2[cc]), surv_tr, surv_te, at)
                except Exception:
                    tun_auc = np.nan; best_params = None

                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, model=model, split=r, fixed=fix_auc, tuned=tun_auc,
                                 best=str(best_params)))
        print(f"[{key}] {setting} {mech} {rate} done", flush=True)
    return rows


def main():
    out = os.path.join(DATA_DIR, "results", "benchmark_supp_tuning_trees.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_rows = []
    for key, loader, t0 in CELLS:
        all_rows += run_cell(key, loader, t0)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("TREE TUNING done:", len(all_rows), "rows ->", out)


if __name__ == "__main__":
    main()
