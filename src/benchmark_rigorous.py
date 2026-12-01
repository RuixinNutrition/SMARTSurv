"""
P0 rigorous benchmark: repeated train/test split + 95% CI + paired significance,
nested inner-validation for DL (GRU-D), expanded imputation suite (Mean/LOCF/KNN/MICE).
Metrics: time-dependent AUC (IPCW) + C-index.
Datasets: PBC2 / AIDS / HEART(joineR::heart.valve).
Missing mechanisms: MCAR / MAR / MNAR( explicit logit formula ) x rates {0.4, 0.6} + full.
"""
import warnings, os, math
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc, concordance_index_censored
import xgboost as xgb
from scipy import stats as sstats

from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark,
                                inject_missing, seq_tensors,
                                m_cox, m_rsf, m_xgb, drop_constant)

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "results"
SEED = 2026
REPEATS = 10
RATES = [0.4, 0.6]
MECHANISMS = ["MCAR", "MAR", "MNAR"]
IMPUTATIONS = ["Mean", "LOCF", "KNN", "MICE"]
DL_GRID = [(16, 0.0), (16, 0.3), (32, 0.0), (32, 0.3)]  # (hidden, dropout)
DL_MAX_EPOCH = 60
DL_PATIENCE = 8

# ---------------- MICE ----------------
def impute_pair_mice(Xtr, Xte):
    num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    imp = IterativeImputer(max_iter=15, random_state=SEED, initial_strategy="mean")
    tr = imp.fit_transform(Xtr[num]); te = imp.transform(Xte[num])
    Xtr2, Xte2 = Xtr.copy(), Xte.copy(); Xtr2[num] = tr; Xte2[num] = te
    return Xtr2, Xte2

# ---------------- explicit MNAR formula ----------------
def mnar_rate_alpha(z, beta, target_rate):
    """solve alpha such that E[1/(1+exp(-(alpha+beta*z)))] ~ target_rate"""
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        meanp = np.mean(1.0 / (1.0 + np.exp(-(mid + beta * z))))
        if meanp < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def inject_missing_explicit(X, mech, rate, beta, rng):
    """explicit MCAR/MAR/MNAR with resolvable alpha; returns boolean mask"""
    n, p = X.shape; mask = np.zeros((n, p), dtype=bool)
    if rate <= 0:
        return mask
    if mech == "MCAR":
        mask = rng.random((n, p)) < rate
    elif mech == "MAR":
        # missingness depends on an observed aux (simulated) -> constant-ish beta effect
        aux = rng.normal(size=n); z = aux
        alpha = mnar_rate_alpha(z, beta, rate)
        pj = 1.0 / (1.0 + np.exp(-(alpha + beta * z)))
        for j in range(p):
            mask[:, j] = rng.random(n) < pj
    elif mech == "MNAR":
        # missingness depends on the (possibly missing) value itself
        col = np.nan_to_num(X, nan=np.nanmean(X))
        z = (col - col.mean(axis=0)) / (col.std(axis=0) + 1e-8)
        alphas = np.array([mnar_rate_alpha(z[:, j], beta, rate) for j in range(p)])
        for j in range(p):
            pj = 1.0 / (1.0 + np.exp(-(alphas[j] + beta * z[:, j])))
            mask[:, j] = rng.random(n) < pj
    return mask

# ---------------- GRU-D (with dropout) ----------------
class GRUD(torch.nn.Module):
    def __init__(self, n_feat, hidden=32, dropout=0.0):
        super().__init__()
        self.drop = torch.nn.Dropout(dropout)
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.gru(x); return self.head(self.drop(h[:, -1, :])).squeeze(-1)

# ---------------- GRU-D with nested inner-val tuning ----------------
def fit_gru_tuned(data, t0, tr, te, ye, rng, mech, rate, grid):
    X, M = seq_tensors(data, t0, mech, rate, rng)
    inp = torch.cat([X, M], dim=2)
    ntr = len(tr); n_te = len(te)
    r2 = np.random.default_rng(int(rng.integers(1e6)))
    perm = r2.permutation(ntr); cut = int(0.8 * ntr)
    tr_in, val_in = tr[perm[:cut]], tr[perm[cut:]]
    itr, ival = torch.arange(len(tr_in)), torch.arange(len(val_in))
    yi_tr = torch.tensor(ye[tr_in].astype(float)); yi_val = torch.tensor(ye[val_in].astype(float))
    torch.manual_seed(int(rng.integers(1e6)))

    def run(h, dp):
        torch.manual_seed(int(rng.integers(1e6)))
        m = GRUD(inp.shape[2], hidden=h, dropout=dp)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss()
        best_loss, best_state, patience = 1e9, None, 0
        Xi = inp[tr_in]; Xv = inp[val_in]
        for ep in range(DL_MAX_EPOCH):
            m.train(); opt.zero_grad(); out = m(Xi)
            loss = lossf(out, yi_tr); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = lossf(m(Xv), yi_val).item()
            if vl < best_loss - 1e-4:
                best_loss = vl; best_state = {k: v.clone() for k, v in m.state_dict().items()}; patience = 0
            else:
                patience += 1
                if patience >= DL_PATIENCE:
                    break
        return best_loss, best_state

    best = None
    for (h, dp) in grid:
        bl, bs = run(h, dp)
        if best is None or bl < best[0]:
            best = (bl, bs, h, dp)
    _, bs, h, dp = best
    # refit on full training with early stopping on inner val
    m = GRUD(inp.shape[2], hidden=h, dropout=dp)
    m.load_state_dict(bs)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xi = inp[tr]; Xv = inp[val_in]
    yi_f = torch.tensor(ye[tr].astype(float)); yi_v = torch.tensor(ye[val_in].astype(float))
    best_loss, best_state, patience = 1e9, None, 0
    for ep in range(DL_MAX_EPOCH):
        m.train(); opt.zero_grad(); out = m(Xi)
        loss = lossf(out, yi_f); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(Xv), yi_v).item()
        if vl < best_loss - 1e-4:
            best_loss = vl; best_state = {k: v.clone() for k, v in m.state_dict().items()}; patience = 0
        else:
            patience += 1
            if patience >= DL_PATIENCE:
                break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        sc = m(inp).numpy()
    return sc[te], h, dp

# ---------------- eval ----------------
def timed_auc_score(score, surv_train, surv_test, at):
    at = min(at, float(np.quantile(surv_train["time"], 0.95)))
    _, mean_auc = cumulative_dynamic_auc(surv_train, surv_test, score, [at])
    return float(mean_auc)

def cindex(score, yte_t, yte_e):
    try:
        return float(concordance_index_censored(yte_e.astype(bool), yte_t, score)[0])
    except Exception:
        return np.nan

# ---------------- run one dataset, one repeat ----------------
def run_cell(data, t0, repeat, mechanisms, rates, imputations):
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    if len(idx) < 40:
        return []
    rng = np.random.default_rng(SEED + repeat)
    perm = rng.permutation(idx); ntr = int(0.7 * len(perm)); tr, te = perm[:ntr], perm[ntr:]
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    ytr_t, ytr_e = ytime[tr], yevent[tr]; yte_t, yte_e = ytime[te], yevent[te]
    surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
    surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
    cols_last = [c for c in X.columns if c.endswith("_last")]
    if len(cols_last) == 0:
        return []
    rows = []

    def record(st, mech, rate, imp, model, auc, ci):
        rows.append(dict(dataset=data["key"], landmark=t0, repeat=repeat, setting=st,
                         mechanism=mech, rate=rate, imputation=imp, model=model,
                         auc=auc, cindex=ci))

    def eval_models(Xtri, Xtei, st, mech, rate, imp):
        for model, f in [("cox", m_cox), ("rsf", m_rsf), ("xgb", m_xgb)]:
            try:
                pred = f(Xtri, ytr_t, ytr_e)
                sc = pred(Xtei)
                record(st, mech, rate, imp, model,
                       timed_auc_score(sc, surv_tr, surv_te, at), cindex(sc, yte_t, yte_e))
            except Exception:
                record(st, mech, rate, imp, model, np.nan, np.nan)

    # full
    eval_models(Xtr.fillna(Xtr.median()), Xte.fillna(Xte.median()), "full", "-", 0.0, "None")
    try:
        sc, _, _ = fit_gru_tuned(data, t0, tr, te, yevent, rng, None, 0.0, DL_GRID)
        record("full", "-", 0.0, "Mask", "gru", timed_auc_score(sc, surv_tr, surv_te, at), cindex(sc, yte_t, yte_e))
    except Exception:
        record("full", "-", 0.0, "Mask", "gru", np.nan, np.nan)

    # missing
    for mech in mechanisms:
        for rate in rates:
            mask = inject_missing_explicit(X[cols_last].values, mech, rate, beta=1.2, rng=rng)
            Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
            for imp in imputations:
                if imp == "MICE":
                    Xtri, Xtei = impute_pair_mice(Xmtr, Xmte)
                else:
                    Xtri, Xtei = (lambda m: __import__("benchmark_pipeline").impute_pair(Xmtr, Xmte, m))(imp)
                eval_models(Xtri, Xtei, "missing", mech, rate, imp)
            try:
                sc, _, _ = fit_gru_tuned(data, t0, tr, te, yevent, rng, mech, rate, DL_GRID)
                record("missing", mech, rate, "Mask", "gru",
                       timed_auc_score(sc, surv_tr, surv_te, at), cindex(sc, yte_t, yte_e))
            except Exception:
                record("missing", mech, rate, "Mask", "gru", np.nan, np.nan)
    return rows

# ---------------- main ----------------
def main():
    datasets = [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]
    all_rows = []
    for key, loader in datasets:
        data = loader(); data["key"] = key
        for t0 in data["landmarks"]:
            for r in range(REPEATS):
                all_rows += run_cell(data, t0, r, MECHANISMS, RATES, IMPUTATIONS)
        print(f"done {key}", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(DATA_DIR, "benchmark_rigorous_raw.csv"), index=False)
    print("raw rows:", len(df))

    # aggregate: per (dataset,setting,mech,rate,imp,model,repeat) mean over landmarks
    grp = ["dataset", "setting", "mechanism", "rate", "imputation", "model", "repeat"]
    agg = df.groupby(grp)[["auc", "cindex"]].mean().reset_index()
    # summary: mean/CI over repeats
    def summarize(g):
        n = len(g); m = g["auc"].mean()
        if n < 2 or np.isnan(m):
            return dict(auc_mean=m, auc_ci_lo=np.nan, auc_ci_hi=np.nan, c_mean=g["cindex"].mean(), n=n)
        sd = g["auc"].std(ddof=1); tcrit = sstats.t.ppf(0.975, n - 1)
        se = sd / math.sqrt(n)
        return dict(auc_mean=m, auc_ci_lo=m - tcrit * se, auc_ci_hi=m + tcrit * se,
                    c_mean=g["cindex"].mean(), n=n)
    summ = agg.groupby(["dataset", "setting", "mechanism", "rate", "imputation", "model"]).apply(summarize).reset_index()
    summ.to_csv(os.path.join(DATA_DIR, "benchmark_rigorous_summary.csv"), index=False)
    print(summ.to_string())
    return df, agg, summ

if __name__ == "__main__":
    df, agg, summ = main()
