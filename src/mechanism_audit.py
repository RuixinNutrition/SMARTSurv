# -*- coding: utf-8 -*-
"""Missingness-mechanism audit (no survival model training).

For each cohort at its first landmark, inject MCAR / pseudo-MAR (legacy random-logit) /
true MAR (covariate-dependent) / MNAR masks at rate 0.4 and 0.6, then test whether the
missingness indicator is associated with observed covariates:
  - AUC of a logistic classifier predicting the indicator from observed predictors;
  - mean standardized mean difference (SMD) between masked and observed groups.

MCAR: association ~ null (AUC ~0.5, SMD ~0). True MAR: clear observed-covariate
association. MNAR: association with observed covariates is weak by construction
(dependence is on the unobserved value).

Output: results/mechanism_audit.csv
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from benchmark_pipeline import (build_landmark, inject_missing, inject_mar_observed,
    load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
LOADERS = [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve),
           ("CSL", load_csl), ("EPI", load_epileptic)]
RATES = [0.4, 0.6]
SEED = 2026


def obs_predictors(X, bio_cols, baseline):
    """Observed covariate matrix: baseline + visit counts + other biomarkers."""
    cols = [c for c in X.columns if c in baseline or c.endswith("_n") or c == "n_visits"]
    Z = X[cols].copy()
    for c in Z.columns:
        Z[c] = pd.to_numeric(Z[c], errors="coerce")
    Z = Z.fillna(Z.median(numeric_only=True))
    return StandardScaler().fit_transform(Z.values)


def audit_mask(mask, Z, bio_idx):
    aucs, smds = [], []
    n = mask.shape[0]
    for j in range(mask.shape[1]):
        y = mask[:, j].astype(int)
        if y.sum() < 5 or y.sum() > n - 5:
            continue
        # exclude own biomarker column predictors are baseline/counts only -> no leak
        clf = LogisticRegression(C=1.0, max_iter=500)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        prob = cross_val_predict(clf, Z, y, cv=skf, method="predict_proba")[:, 1]
        try:
            aucs.append(roc_auc_score(y, prob))
        except ValueError:
            pass
        # SMD on observed predictors between masked and observed
        g1, g0 = Z[y == 1], Z[y == 0]
        pooled = np.sqrt((g1.var(0) + g0.var(0)) / 2 + 1e-8)
        smd = np.abs(g1.mean(0) - g0.mean(0)) / pooled
        smds.append(np.nanmean(smd))
    return float(np.mean(aucs)) if aucs else np.nan, float(np.mean(smds)) if smds else np.nan


def main():
    rows = []
    for key, loader in LOADERS:
        data = loader(); t0 = data["landmarks"][0]
        X, yt, ye, ar = build_landmark(data, t0)
        idx = np.where(ar)[0]
        X = X.iloc[idx].reset_index(drop=True)
        bio_cols = [c for c in X.columns if c.endswith("_last")]
        Xb = X[bio_cols].values
        Z = obs_predictors(X, bio_cols, data["baseline"])
        for rate in RATES:
            rng = np.random.default_rng(SEED + int(rate * 100))
            masks = {
                "MCAR": inject_missing(Xb, "MCAR", rate, rng),
                "MAR_pseudo": inject_missing(Xb, "MAR", rate, rng),
                "MAR_true": inject_mar_observed(Xb, Z, rate, rng),
                "MNAR": inject_missing(Xb, "MNAR", rate, rng),
            }
            for mech, mask in masks.items():
                auc, smd = audit_mask(mask, Z, bio_cols)
                rows.append(dict(dataset=key, landmark=t0, rate=rate, mechanism=mech,
                                 n=len(X), n_masked=int(mask.any(1).sum()),
                                 pred_auc=auc, mean_smd=smd))
                print(f"{key} {mech} rate={rate} AUC={auc:.3f} SMD={smd:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "mechanism_audit.csv"), index=False)
    print("\nsaved mechanism_audit.csv")


if __name__ == "__main__":
    main()
