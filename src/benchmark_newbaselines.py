# -*- coding: utf-8 -*-
"""benchmark_newbaselines.py
Two additional baselines on the SAME fixed protocol as benchmark_deep2_multitask:
  - cox_en   : elastic-net penalized Cox (lifelines, penalizer=0.1, l1_ratio=0.5), tabular input
  - gru_plain: plain GRU sequence model WITHOUT the observed-mask channel (value-only input),
               architecture/epochs/seed averaging identical to GRU-D; isolates the contribution
               of the missingness-mask design.

Scope: landmark grid part (full + MNAR 0.4/0.6), B=5 splits, 2-seed averaging for the deep model.
Output columns match benchmark_deep2_lm.csv. Existing model results are NOT re-run; this writes a
standalone CSV that is merged with the existing outputs for ranking.
"""
import os, numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from lifelines import CoxPHFitter
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
    build_landmark, inject_missing, impute_pair, drop_constant, seq_tensors, timed_auc, DATA_DIR)

SEED = 2026; B = 5; DL_EPOCHS = 100; N_SEED = 2
ENET_PENALIZER = 0.1; ENET_L1 = 0.5
torch.set_num_threads(4)


class PlainGRU(torch.nn.Module):
    """Value-only GRU (no mask channel); same hidden/dropout/head as GRU-D."""
    def __init__(self, n_feat, hidden=32, dropout=0.3):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.do = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(self.do(h[:, -1, :])).squeeze(-1)


def train_dl(model, x_tr, e_tr, epochs=DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = torch.tensor(e_tr.astype(float))
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), labels); loss.backward(); opt.step()
    model.eval()
    return model


def fit_enet_cox(Xtr, ytr_t, ytr_e):
    df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
    c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
    c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
    return c


def pred_gru_plain(data, t0, tr, te, ytr_e, mech, rate, rng, seed):
    Xs, _ = seq_tensors(data, t0, mech, rate, rng)  # value-only; mask channel dropped
    m = PlainGRU(Xs.shape[2], hidden=32)
    m = train_dl(m, Xs[tr], ytr_e, seed=seed)
    with torch.no_grad():
        return m(Xs[te]).numpy()


def run_cells(key, data, t0s, settings, out):
    rows = []
    for t0 in t0s:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            print(f"[{key}] t0={t0} at-risk={len(idx)} <40, skip", flush=True); continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

            def rec(setting, mech, rate, model, auc):
                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, model=model, auc=float(auc)))

            scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
            Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)),
                                  columns=Xfull.columns, index=Xfull.index)
            XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
            XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
            for (setting, mech, rate) in settings:
                if setting == "full":
                    Xtr2, Xte2 = XtrF, XteF
                    Xtr2, _ = drop_constant(Xtr2, Xtr2); colsC = [c for c in Xtr2.columns]
                    Xte2 = Xte2[colsC]
                    Xtri_s, Xtei_s = Xtr2, Xte2
                    seq_mech, seq_rate = None, 0.0
                else:
                    mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
                    Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
                    sc2 = StandardScaler().fit(Xtri.astype(float))
                    Xtri_s = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
                    Xtei_s = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
                    Xtri2, _ = drop_constant(Xtri_s, Xtri_s); colsC = [c for c in Xtri2.columns]
                    Xtei_s = Xtei_s[colsC]
                    seq_mech, seq_rate = mech, rate

                # elastic-net Cox (tabular)
                try:
                    cf = fit_enet_cox(Xtri_s[colsC], ytr_t, ytr_e)
                    pred = cf.predict_partial_hazard(Xtei_s[colsC]).values
                    rec(setting, mech, rate, "cox_en", timed_auc(pred, surv_tr, surv_te, at))
                except Exception:
                    rec(setting, mech, rate, "cox_en", np.nan)

                # plain GRU (value-only sequence)
                try:
                    preds = [pred_gru_plain(data, t0, tr, te, ytr_e, seq_mech, seq_rate, rng,
                                             seed=r * 10 + s) for s in range(N_SEED)]
                    rec(setting, mech, rate, "gru_plain",
                        timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))
                except Exception:
                    rec(setting, mech, rate, "gru_plain", np.nan)
            print(f"[{key}] t0={t0} repeat {r} done", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{key}] t0={t0}: saved {len(rows)} rows", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "HEART": load_heartvalve,
           "CSL": load_csl, "EPI": load_epileptic}


def main():
    out = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_lm.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_rows = []
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.4), ("missing", "MNAR", 0.6)]
    for key, loader in LOADERS.items():
        data = loader()
        all_rows += run_cells(key, data, data["landmarks"], settings, out)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("NEW BASELINES done:", len(all_rows), "rows ->", out)


if __name__ == "__main__":
    main()
