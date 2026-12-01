"""Fixed benchmark protocol: landmark cohort, missingness injection, split, imputation and scaling.

The transforms mirror the archived scripts exactly so fixed-seed cells reproduce the
archived long-table CSVs. New cohorts / models plug in through :mod:`smartsurv.datasets`
and :mod:`smartsurv.models` without touching this layer.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from . import config


# ---------------- missingness ----------------
def inject_missing(X, mechanism, rate, rng):
    """Return a boolean mask marking entries that should be turned to NaN."""
    n, p = X.shape
    mask = np.zeros((n, p), dtype=bool)
    if rate <= 0:
        return mask
    if mechanism == "MCAR":
        for j in range(p):
            mask[:, j] = rng.random(n) < rate
    elif mechanism == "MAR":
        logit = 0.5 + rng.normal(size=n) * 0.3
        prob = 1.0 / (1.0 + np.exp(-logit)); prob = prob / prob.mean()
        for j in range(p):
            mask[:, j] = rng.random(n) < (rate * prob)
    elif mechanism == "MNAR":
        for j in range(p):
            col = X[:, j]
            z = (col - np.nanmean(col)) / (np.nanstd(col) + 1e-8)
            prob = rate / (1.0 + np.exp(-1.2 * z))
            mask[:, j] = rng.random(n) < prob
    return mask


# ---------------- landmark cohort ----------------
def build_landmark(data, t0):
    long, idf = data["long"], data["idf"]; ic = data["id_col"]
    time_var, biomarkers, baseline = data["time_var"], data["biomarkers"], data["baseline"]
    st, se = data["surv_time"], data["surv_event"]
    hist = long[long[time_var] <= t0]
    rows = []
    for i in range(len(idf)):
        sid = idf.iloc[i][ic]; sub = hist[hist[ic] == sid]
        feat = {}
        for b in biomarkers:
            v = pd.to_numeric(sub[b], errors="coerce").dropna()
            feat[b + "_last"] = v.iloc[-1] if len(v) else np.nan
            feat[b + "_n"] = len(v)
        feat["n_visits"] = len(sub)
        rows.append(feat)
    feat_df = pd.DataFrame(rows)
    X = pd.concat([feat_df, idf[baseline].reset_index(drop=True)], axis=1)
    for c in baseline:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s):
            X[c] = pd.to_numeric(s, errors="coerce")
        else:
            X[c] = s.astype("category").cat.codes.astype(float)
    at_risk = (idf[st] >= t0 - 1e-9).values
    return X, idf[st].values, idf[se].values.astype(bool), at_risk


# ---------------- imputation ----------------
def impute_pair(Xtr, Xte, method):
    num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    if method == "Mean":
        m = Xtr[num].mean(); return Xtr.fillna(m), Xte.fillna(m)
    if method == "LOCF":
        m = Xtr[num].median(); return Xtr.fillna(m), Xte.fillna(m)
    if method == "KNN":
        imp = KNNImputer(n_neighbors=3)
        tr = imp.fit_transform(Xtr[num]); te = imp.transform(Xte[num])
        Xtr2 = Xtr.copy(); Xte2 = Xte.copy()
        Xtr2[num] = tr; Xte2[num] = te
        return Xtr2, Xte2
    return Xtr, Xte


def drop_constant(Xtr, Xte):
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1 and Xtr[c].notna().all()]
    return Xtr[keep], Xte[[c for c in keep if c in Xte.columns]]


# ---------------- splits ----------------
def split_indices(idx, rng, test_fraction=config.TEST_FRACTION):
    perm = rng.permutation(idx)
    cut = int((1 - test_fraction) * len(perm))
    return perm[:cut], perm[cut:]


# ---------------- tabular pair (scaled / imputed / drop-constant) ----------------
def prepare_tabular(Xfull, cols_last, tr, te, setting, mech, rate, rng):
    """Return ``(Xtr, Xte)`` aligned on the drop-constant feature set.

    * ``full``: StandardScaler fit on the train split, train median fill.
    * ``missing``: MNAR (or other) mask injected into last-value biomarkers, KNN(k=3)
      imputation, then a fresh StandardScaler fit on the imputed train split.
    """
    if setting == "full":
        scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
        Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)),
                              columns=Xfull.columns, index=Xfull.index)
        Xtr = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
        Xte = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
    else:
        mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
        Xm = Xfull.copy()
        Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
        Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
        sc2 = StandardScaler().fit(Xtri.astype(float))
        Xtr = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
        Xte = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
    Xtr2, _ = drop_constant(Xtr, Xtr)
    colsC = list(Xtr2.columns)
    return Xtr2[colsC], Xte[colsC]


# ---------------- sequence tensors ----------------
def seq_tensors(data, t0, mech=None, rate=0.0, rng=None, max_len=config.MAX_LEN):
    long, idf = data["long"], data["idf"]; ic = data["id_col"]; tv = data["time_var"]
    bio = data["biomarkers"]; n = len(idf); nf = len(bio)
    X = np.zeros((n, max_len, nf)); M = np.zeros((n, max_len, nf))
    for i in range(n):
        sub = long[(long[ic] == idf.iloc[i][ic]) & (long[tv] <= t0 + 1e-9)].sort_values(tv)
        raw = sub[bio].apply(pd.to_numeric, errors="coerce").values
        k = min(len(sub), max_len)
        if k == 0:
            continue
        X[i, -k:] = np.nan_to_num(raw[-k:])
        M[i, -k:] = (~np.isnan(raw[-k:])).astype(float)
    if mech is not None and rate > 0:
        obs = M > 0
        mask = np.zeros((n, max_len, nf), dtype=bool)
        if mech == "MCAR":
            mask[obs] = rng.random(int(obs.sum())) < rate
        elif mech == "MAR":
            logit = 0.5 + rng.normal(size=int(obs.sum())) * 0.3
            prob = 1.0 / (1.0 + np.exp(-logit)); prob = prob / prob.mean()
            mask[obs] = rng.random(int(obs.sum())) < (rate * prob)
        elif mech == "MNAR":
            vals = X[obs]
            z = (vals - vals.mean()) / (vals.std() + 1e-8)
            prob = rate / (1.0 + np.exp(-1.2 * z))
            mask[obs] = rng.random(int(obs.sum())) < prob
        X[mask] = 0.0; M[mask] = 0.0
    return torch.tensor(X, dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
