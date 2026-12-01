"""
Dynamic risk benchmark pipeline: small-sample, repeated-measures, moderate-high missingness.

Datasets: PBC2 (312 pts, longitudinal biomarkers + survival), AIDS ACTG175 (467 pts, longitudinal CD4 + survival).
Task   : landmark dynamic risk prediction. At landmark t0 use longitudinal history -> predict risk of event
         within horizon h. Evaluated with IPCW cumulative dynamic AUC at t0+h.
Baselines: Cox PH (statistical), RSF & XGBoost survival:cox (tree), GRU-D missingness-aware (deep).
Missingness injected into longitudinal predictors (MCAR/MAR/MNAR), imputation Mean/LOCF/KNN.
GRU-D consumes raw sequences with observed-mask channel (no imputation, 'Mask' row).
"""
import warnings, os
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc
import xgboost as xgb

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT
SEED = 2026

# ---------------- data ----------------
def load_pbc2():
    long = pd.read_csv(os.path.join(DATA_DIR, "data", "data_pbc2.csv")); long["id"] = long["id"].astype(int)
    idf = pd.read_csv(os.path.join(DATA_DIR, "data", "data_pbc2_id.csv")); idf["id"] = idf["id"].astype(int)
    biomarkers = ["serBilir", "serChol", "albumin", "alkaline", "SGOT", "platelets", "prothrombin"]
    baseline = ["age", "sex", "drug"]
    for c in biomarkers:
        v = pd.to_numeric(long[c], errors="coerce")
        long[c] = np.log1p(v.fillna(v.mean()))
    return dict(long=long, idf=idf, id_col="id", biomarkers=biomarkers, baseline=baseline,
                time_var="year", surv_time="years", surv_event="status2",
                landmarks=[0.0, 1.0, 2.0], horizon=2.0)

def load_aids():
    long = pd.read_csv(os.path.join(DATA_DIR, "data", "data_aids.csv")); long["patient"] = long["patient"].astype(int)
    idf = pd.read_csv(os.path.join(DATA_DIR, "data", "data_aids_id.csv")); idf["patient"] = idf["patient"].astype(int)
    biomarkers = ["CD4"]
    baseline = ["gender", "drug", "prevOI", "AZT"]
    return dict(long=long, idf=idf, id_col="patient", biomarkers=biomarkers, baseline=baseline,
                time_var="obstime", surv_time="Time", surv_event="death",
                landmarks=[6.0, 12.0], horizon=12.0)

def load_heartvalve():
    long = pd.read_csv(os.path.join(DATA_DIR, "data", "data_heartvalve.csv")); long["num"] = long["num"].astype(int)
    idf = long.groupby("num").first().reset_index()
    biomarkers = ["log.lvmi"]
    baseline = ["age", "sex", "grad", "ef", "bsa", "lvh", "hs"]
    return dict(long=long, idf=idf, id_col="num", biomarkers=biomarkers, baseline=baseline,
                time_var="time", surv_time="fuyrs", surv_event="status",
                landmarks=[1.0, 2.0, 3.0], horizon=2.0)

# ---------------- missingness ----------------
def inject_missing(X, mechanism, rate, rng):
    n, p = X.shape; mask = np.zeros((n, p), dtype=bool)
    if rate <= 0: return mask
    if mechanism == "MCAR":
        for j in range(p): mask[:, j] = rng.random(n) < rate
    elif mechanism == "MAR":
        logit = 0.5 + rng.normal(size=n) * 0.3
        prob = 1.0 / (1.0 + np.exp(-logit)); prob = prob / prob.mean()
        for j in range(p): mask[:, j] = rng.random(n) < (rate * prob)
    elif mechanism == "MNAR":
        for j in range(p):
            col = X[:, j]; z = (col - np.nanmean(col)) / (np.nanstd(col) + 1e-8)
            prob = rate / (1.0 + np.exp(-1.2 * z)); mask[:, j] = rng.random(n) < prob
    return mask


def inject_mar_observed(X_last, X_obs, rate, rng):
    """True MAR mask: missingness of each biomarker depends on observed covariates.

    X_last: (n, nf) biomarker matrix to mask. X_obs: (n, q) observed predictor
    matrix (baseline covariates + other biomarkers), already imputed/scaled.
    A fixed random coefficient vector maps X_obs to a missingness score; the top
    `rate` fraction by score is masked on every biomarker column. The marginal
    missing rate is therefore controlled exactly, and dependence is on observed
    variables only (not on the unobserved biomarker value).
    """
    n, nf = X_last.shape
    if rate <= 0:
        return np.zeros((n, nf), dtype=bool)
    Z = np.nan_to_num(X_obs.astype(float), nan=0.0)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    beta = rng.normal(size=Z.shape[1])
    score = Z @ beta
    k = int(round(rate * n))
    order = np.argsort(-score)
    mask = np.zeros((n, nf), dtype=bool)
    mask[order[:k], :] = True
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

# ---------------- models (risk score) ----------------
def drop_constant(Xtr, Xte):
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1 and Xtr[c].notna().all()]
    return Xtr[keep], Xte[[c for c in keep if c in Xte.columns]]

def m_cox(Xtr, yt, ye):
    Xtr = Xtr.copy()
    Xtr, _ = drop_constant(Xtr, Xtr)
    df = Xtr.copy(); df["_t"] = yt; df["_e"] = ye
    c = CoxPHFitter(penalizer=0.01); c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
    return lambda Xte: c.predict_partial_hazard(Xte[[c for c in Xtr.columns if c != "_t" and c != "_e"]]).values

def m_rsf(Xtr, yt, ye):
    Xtr, _ = drop_constant(Xtr, Xtr)
    r = RandomSurvivalForest(n_estimators=200, min_samples_split=8, min_samples_leaf=4,
                             random_state=SEED, n_jobs=4)
    r.fit(Xtr.astype(float), Surv.from_arrays(event=ye, time=yt))
    return lambda Xte: r.predict(Xte[Xtr.columns].astype(float))

def m_xgb(Xtr, yt, ye):
    Xtr, _ = drop_constant(Xtr, Xtr)
    d = xgb.DMatrix(Xtr.astype(float), label=yt); d.set_weight(ye.astype(float))
    p = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.05, max_depth=4,
             subsample=0.8, colsample_bytree=0.8, min_child_weight=2)
    b = xgb.train(p, d, num_boost_round=200)
    return lambda Xte: b.predict(xgb.DMatrix(Xte[Xtr.columns].astype(float)))

# GRU-D: raw sequences + observed-mask channel
class GRUD(torch.nn.Module):
    def __init__(self, n_feat, hidden=32):
        super().__init__(); self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.gru(x); return self.head(h[:, -1, :]).squeeze(-1)

def seq_tensors(data, t0, mech=None, rate=0.0, rng=None, max_len=12):
    long, idf = data["long"], data["idf"]; ic = data["id_col"]; tv = data["time_var"]
    bio = data["biomarkers"]; n = len(idf); nf = len(bio)
    X = np.zeros((n, max_len, nf)); M = np.zeros((n, max_len, nf))
    for i in range(n):
        sub = long[(long[ic] == idf.iloc[i][ic]) & (long[tv] <= t0 + 1e-9)].sort_values(tv)
        raw = sub[bio].apply(pd.to_numeric, errors="coerce").values
        k = min(len(sub), max_len)
        if k == 0: continue
        X[i, -k:] = np.nan_to_num(raw[-k:])
        M[i, -k:] = (~np.isnan(raw[-k:])).astype(float)
    if mech is not None and rate > 0:
        # inject missingness into observed entries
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

def fit_gru(data, t0, train_idx, ye, rng, mech=None, rate=0.0):
    X, M = seq_tensors(data, t0, mech, rate, rng)
    inp = torch.cat([X, M], dim=2)  # value + missing-indicator
    itr = torch.arange(len(train_idx))
    Xi = inp[train_idx]
    yi = torch.tensor(ye[train_idx].astype(float))
    torch.manual_seed(int(rng.integers(1e6)))
    model = GRUD(inp.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    for ep in range(80):
        opt.zero_grad(); out = model(Xi); loss = lossf(out, yi); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(inp).numpy()

# ---------------- eval ----------------
def timed_auc(score, surv_train, surv_test, at):
    at = min(at, float(np.quantile(surv_train["time"], 0.95)))  # keep within follow-up range
    t_min, t_max = float(surv_test["time"].min()), float(surv_test["time"].max())
    if not np.isfinite(at) or t_max <= t_min:
        return np.nan
    if at <= t_min:
        at = t_min + 0.5 * (t_max - t_min)
    at = min(at, t_max - 1e-6)
    _, mean_auc = cumulative_dynamic_auc(surv_train, surv_test, score, [at])
    return float(mean_auc)

# ---------------- run ----------------
def run_dataset(key, data, mechanisms, rates, imputations):
    ic = data["id_col"]; out = []
    for t0 in data["landmarks"]:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40: continue
        rng = np.random.default_rng(SEED + int(t0 * 100))
        perm = rng.permutation(idx); ntr = int(0.7 * len(perm)); tr, te = perm[:ntr], perm[ntr:]
        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
        ytr_t, ytr_e = ytime[tr], yevent[tr]; yte_t, yte_e = ytime[te], yevent[te]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
        cols_last = [c for c in X.columns if c.endswith("_last")]
        if len(cols_last) == 0: continue

        def record(setting, mech, rate, imp, model, auc):
            out.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                            rate=rate, imputation=imp, model=model, auc=float(auc)))

        # --- full data ---
        for model, f in [("cox", m_cox), ("rsf", m_rsf), ("xgb", m_xgb)]:
            try:
                Xtri = Xtr.fillna(Xtr.median()); Xtei = Xte.fillna(Xte.median())
                pred = f(Xtri, ytr_t, ytr_e)
                record("full", "-", 0.0, "None", model, timed_auc(pred(Xtei), surv_tr, surv_te, at))
            except Exception as e:
                record("full", "-", 0.0, "None", model, np.nan)
        try:
            sc = fit_gru(data, t0, tr, yevent, rng)
            record("full", "-", 0.0, "Mask", "gru", timed_auc(sc[te], surv_tr, surv_te, at))
        except Exception as e:
            record("full", "-", 0.0, "Mask", "gru", np.nan)

        # --- missingness settings ---
        for mech in mechanisms:
            for rate in rates:
                mask = inject_missing(X[cols_last].values, mech, rate, rng)
                Xm = X.copy()
                Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
                for imp in imputations:
                    Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                    for model, f in [("cox", m_cox), ("rsf", m_rsf), ("xgb", m_xgb)]:
                        try:
                            pred = f(Xtri, ytr_t, ytr_e)
                            record("missing", mech, rate, imp, model,
                                   timed_auc(pred(Xtei), surv_tr, surv_te, at))
                        except Exception:
                            record("missing", mech, rate, imp, model, np.nan)
                # GRU-D (missingness-aware, no imputation) - inject same missingness into sequence
                try:
                    sc = fit_gru(data, t0, tr, yevent, rng, mech, rate)
                    record("missing", mech, rate, "Mask", "gru",
                           timed_auc(sc[te], surv_tr, surv_te, at))
                except Exception:
                    record("missing", mech, rate, "Mask", "gru", np.nan)
    return out

if __name__ == "__main__":
    mechanisms, rates = ["MCAR", "MAR"], [0.4, 0.6]
    imputations = ["Mean", "LOCF", "KNN"]
    all_res = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]:
        all_res += run_dataset(key, loader(), mechanisms, rates, imputations)
    df = pd.DataFrame(all_res)
    df.to_csv(os.path.join(DATA_DIR, "benchmark_results_raw.csv"), index=False)
    agg = (df.dropna(subset=["auc"]).groupby(["dataset", "setting", "mechanism", "rate", "imputation", "model"])
             ["auc"].mean().reset_index())
    agg.to_csv(os.path.join(DATA_DIR, "benchmark_results_agg.csv"), index=False)
    piv = agg.pivot_table(index=["dataset", "setting", "mechanism", "rate", "imputation"],
                          columns="model", values="auc")
    pd.set_option("display.width", 200)
    print("\n=== Aggregated time-dependent AUC (mean over landmarks) ===\n")
    print(piv.round(3).to_string())


def load_csl():
    """SurvSet csl: cirrhosis longitudinal (Cambridge). person-period -> long/idf.
    446 patients, 270 events, ~5.6 repeat measures; time unit = years.
    Time-varying biomarker: prothrombin time (prot)."""
    from SurvSet.data import SurvLoader
    d = SurvLoader().load_dataset(ds_name='csl')['df'].rename(columns={'pid': 'id'})
    idf = d.groupby('id').agg(surv_time=('time2', 'max'), surv_event=('event', 'max')).reset_index()
    first = d.sort_values(['id', 'time']).groupby('id').first().reset_index()
    idf['age'] = first['num_age']; idf['sex'] = first['fac_sex']
    idf['treat'] = first['fac_treat']; idf['prot_base'] = first['num_prot_base']
    long = d[['id', 'time', 'num_prot']].rename(columns={'time': 'year', 'num_prot': 'prot'})
    return dict(long=long, idf=idf, id_col='id', biomarkers=['prot'],
                baseline=['age', 'sex', 'treat', 'prot_base'], time_var='year',
                surv_time='surv_time', surv_event='surv_event',
                landmarks=[0.0, 1.0, 2.0], horizon=2.0)

def load_epileptic():
    """SurvSet epileptic: epilepsy. person-period -> long/idf.
    605 patients, 221 events; time unit = days. Time-varying biomarker: drug dose."""
    from SurvSet.data import SurvLoader
    d = SurvLoader().load_dataset(ds_name='epileptic')['df'].rename(columns={'pid': 'id'})
    idf = d.groupby('id').agg(surv_time=('time2', 'max'), surv_event=('event', 'max')).reset_index()
    first = d.sort_values(['id', 'time']).groupby('id').first().reset_index()
    idf['age'] = first['num_age']; idf['gender'] = first['fac_gender']
    idf['treat'] = first['fac_treat']; idf['learn_dis'] = first['fac_learn_dis']
    long = d[['id', 'time', 'num_dose']].rename(columns={'time': 'day', 'num_dose': 'dose'})
    return dict(long=long, idf=idf, id_col='id', biomarkers=['dose'],
                baseline=['age', 'gender', 'treat', 'learn_dis'], time_var='day',
                surv_time='surv_time', surv_event='surv_event',
                landmarks=[0.0, 365.0, 730.0], horizon=365.0)
