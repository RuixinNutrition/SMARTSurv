# -*- coding: utf-8 -*-
"""benchmark_deep2.py
Deep-model-family benchmark: DeepSurv + Light Transformer survival, vs Cox / RSF / XGBoost / GRU-D.

Design (CPU only, controlled cost):
- representative landmark per dataset (PBC2 t0=0, AIDS t0=6, HEART t0=1)
- settings: full + MNAR {0.4, 0.6}; B=5 repeated random splits, 95% CI
- FAIR fixed settings for every model (no inner tuning): small samples make inner-val AUC
  high-variance and its argmax unreliable (observed inner 0.935 vs test 0.603), so all models
  train on fixed, reasonable hyperparameters / epochs.
- DL: BCE (event) training, 100 epochs, hidden=32, dropout=0.3, input standardized (z-score fit on
  train split) to avoid scale-driven collapse, and 2 random seeds averaged per split for stability.
- metric: time-dependent (cumulative/dynamic) AUC
"""
import os, numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
import xgboost as xgb
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark,
    inject_missing, impute_pair, drop_constant, seq_tensors, timed_auc, DATA_DIR)

SEED = 2026
B = 5
MECH = "MNAR"
RATES = [0.4, 0.6]
REP = {"PBC2": 0.0, "AIDS": 6.0, "HEART": 1.0}
DL_EPOCHS = 100
N_SEED = 2
torch.set_num_threads(4)

class GRUD_drop(torch.nn.Module):
    def __init__(self, n_feat, hidden=32, dropout=0.3):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.do = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(self.do(h[:, -1, :])).squeeze(-1)

class DeepSurv(torch.nn.Module):
    def __init__(self, in_dim, hidden=32, dropout=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class TransSurv(torch.nn.Module):
    """Tabular Transformer: each feature is a token; self-attention over features; mean pooling.
    Same tabular input as DeepSurv (fair MLP-vs-Transformer); sequence-depth is represented by GRU-D."""
    def __init__(self, n_feat, hidden=32, dropout=0.3, nhead=4, nlayer=1):
        super().__init__()
        self.proj = torch.nn.Linear(1, hidden)
        layer = torch.nn.TransformerEncoderLayer(hidden, nhead, dim_feedforward=hidden * 2,
                                                 dropout=dropout, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, nlayer)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        t = x.unsqueeze(-1)
        h = torch.relu(self.proj(t))
        h = self.enc(h)
        z = h.mean(1)
        return self.head(z).squeeze(-1)

def train_dl(model, x_tr, t_tr, e_tr, epochs=DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = torch.tensor(e_tr.astype(float))
    lossf = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), labels); loss.backward(); opt.step()
    model.eval()
    return model

def fit_rsf(Xtr, ytr_t, ytr_e):
    r = RandomSurvivalForest(n_estimators=200, min_samples_split=8, min_samples_leaf=4,
                             random_state=SEED, n_jobs=4)
    r.fit(Xtr.astype(float), Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
    return r

def fit_xgb(Xtr, ytr_t, ytr_e):
    d = xgb.DMatrix(Xtr.astype(float), label=ytr_t); d.set_weight(ytr_e.astype(float))
    p = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.05, max_depth=4,
             subsample=0.8, colsample_bytree=0.8, min_child_weight=2)
    return xgb.train(p, d, num_boost_round=200)

def pred_dl_tab(model_name, Xtr2d, Xte2d, ytr_t, ytr_e, seed):
    sc = Xtr2d.shape[1]
    if model_name == "deepsurv":
        m = DeepSurv(sc, hidden=32)
    else:
        m = TransSurv(sc, hidden=32)
    m = train_dl(m, torch.tensor(Xtr2d, dtype=torch.float32), ytr_t, ytr_e, seed=seed)
    with torch.no_grad():
        return m(torch.tensor(Xte2d, dtype=torch.float32)).numpy()

def pred_dl_seq(data, rep_t0, tr, te, ytr_t, ytr_e, mech, rate, rng, seed):
    Xs, Ms = seq_tensors(data, rep_t0, mech, rate, rng)
    inp = torch.cat([Xs, Ms], dim=2)
    m = GRUD_drop(inp.shape[2], hidden=32)
    m = train_dl(m, inp[tr], ytr_t, ytr_e, seed=seed)
    with torch.no_grad():
        return m(inp[te]).numpy()

def run_deep2(key, data, rep_t0):
    X, ytime, yevent, at_risk = build_landmark(data, rep_t0)
    at = rep_t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    rows = []
    Xfull = X[cols_last + data["baseline"]].copy()
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e = ytime[tr], yevent[tr]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])
        def rec(setting, mech, rate, model, auc):
            rows.append(dict(dataset=key, landmark=rep_t0, setting=setting, mechanism=mech,
                             rate=rate, model=model, auc=float(auc)))

        scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
        Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)), columns=Xfull.columns, index=Xfull.index)
        XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
        XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())

        # ===== full data =====
        XtrF2, _ = drop_constant(XtrF, XtrF)
        colsC = [c for c in XtrF2.columns]
        df = XtrF2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        cf = CoxPHFitter(penalizer=0.01); cf.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        rec("full", "-", 0.0, "cox", timed_auc(cf.predict_partial_hazard(XteF[colsC]).values, surv_tr, surv_te, at))
        rsf = fit_rsf(XtrF2[colsC].values, ytr_t, ytr_e)
        rec("full", "-", 0.0, "rsf", timed_auc(rsf.predict(XteF[colsC].astype(float)), surv_tr, surv_te, at))
        xgbm = fit_xgb(XtrF2[colsC].values, ytr_t, ytr_e)
        rec("full", "-", 0.0, "xgb", timed_auc(xgbm.predict(xgb.DMatrix(XteF[colsC].astype(float))), surv_tr, surv_te, at))
        for model_name in ("deepsurv", "trans"):
            Xtr2d = XtrF2[colsC].astype(float).values; Xte2d = XteF[colsC].astype(float).values
            preds = [pred_dl_tab(model_name, Xtr2d, Xte2d, ytr_t, ytr_e, seed=r * 10 + s) for s in range(N_SEED)]
            rec("full", "-", 0.0, model_name, timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))
        preds = [pred_dl_seq(data, rep_t0, tr, te, ytr_t, ytr_e, None, 0.0, rng, seed=r * 10 + s) for s in range(N_SEED)]
        rec("full", "-", 0.0, "gru", timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))

        # ===== missingness =====
        for rate in RATES:
            mask = inject_missing(Xfull[cols_last].values, MECH, rate, rng)
            Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
            Xtri, Xtei = impute_pair(Xmtr, Xmte, "KNN")
            sc2 = StandardScaler().fit(Xtri.astype(float))
            Xtri_s = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
            Xtei_s = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
            Xtri2, _ = drop_constant(Xtri_s, Xtri_s)
            colsC2 = [c for c in Xtri2.columns]
            df = Xtri2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
            cf = CoxPHFitter(penalizer=0.01); cf.fit(df, duration_col="_t", event_col="_e", show_progress=False)
            rec("missing", MECH, rate, "cox",
                timed_auc(cf.predict_partial_hazard(Xtei_s[colsC2]).values, surv_tr, surv_te, at))
            rsf = fit_rsf(Xtri2[colsC2].values, ytr_t, ytr_e)
            rec("missing", MECH, rate, "rsf", timed_auc(rsf.predict(Xtei_s[colsC2].astype(float)), surv_tr, surv_te, at))
            xgbm = fit_xgb(Xtri2[colsC2].values, ytr_t, ytr_e)
            rec("missing", MECH, rate, "xgb",
                timed_auc(xgbm.predict(xgb.DMatrix(Xtei_s[colsC2].astype(float))), surv_tr, surv_te, at))
            for model_name in ("deepsurv", "trans"):
                preds = [pred_dl_tab(model_name, Xtri2[colsC2].astype(float).values,
                                     Xtei_s[colsC2].astype(float).values, ytr_t, ytr_e, seed=r * 10 + s)
                         for s in range(N_SEED)]
                rec("missing", MECH, rate, model_name, timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))
            preds = [pred_dl_seq(data, rep_t0, tr, te, ytr_t, ytr_e, MECH, rate, rng, seed=r * 10 + s) for s in range(N_SEED)]
            rec("missing", MECH, rate, "gru", timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))
        print(f"done {key} repeat {r}", flush=True)
    return rows

if __name__ == "__main__":
    all_rows = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]:
        rows = run_deep2(key, loader(), REP[key])
        all_rows += rows
        df = pd.DataFrame(all_rows)
        df.to_csv(os.path.join(DATA_DIR, "benchmark_deep2.csv"), index=False)
        print(f"saved checkpoint with {len(all_rows)} rows", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(DATA_DIR, "benchmark_deep2.csv"), index=False)
    g = df.groupby(["dataset", "setting", "rate", "model"])["auc"].agg(["mean", "std"])
    g["ci"] = 1.96 * g["std"] / np.sqrt(B)
    print("\n=== Deep-family benchmark AUC (mean [CI], B=%d) ===\n" % B)
    print(g.round(3).to_string())
