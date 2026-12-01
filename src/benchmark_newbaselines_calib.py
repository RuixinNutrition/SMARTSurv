# -*- coding: utf-8 -*-
"""benchmark_newbaselines_calib.py
Adds cox_en and gru_plain to the calibration (Brier/ICI) and MNAR beta-sensitivity
analyses, mirroring benchmark_extended.py exactly (same cells, same splits, same
best-imputation selection for tabular models, same tuned-GRU protocol for the
sequence model, but the plain GRU receives the value-only sequence).

Outputs:
  results/benchmark_newbaselines_brier.csv  (dataset,landmark,setting,mech,rate,model,repeat,brier,ici)
  results/benchmark_newbaselines_beta.csv   (dataset,landmark,beta,rate,model,repeat,auc)
"""
import warnings, os
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np, pandas as pd, torch
from lifelines import CoxPHFitter
from sksurv.util import Surv
from sksurv.metrics import brier_score
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, build_landmark, seq_tensors,
                                m_cox, m_rsf, timed_auc, DATA_DIR)
from benchmark_rigorous import inject_missing_explicit, DL_GRID, DL_MAX_EPOCH, DL_PATIENCE
from benchmark_extended import impute_pair, drop_const, brier_at2, ici_at
from benchmark_newbaselines import ENET_PENALIZER, ENET_L1

SEED = 2026; B = 5
RATES = [0.4, 0.6]
MECH = ["MCAR", "MAR", "MNAR"]


class PlainGRUTuned(torch.nn.Module):
    def __init__(self, n_feat, hidden=32, dropout=0.0):
        super().__init__()
        self.drop = torch.nn.Dropout(dropout)
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.gru(x); return self.head(self.drop(h[:, -1, :])).squeeze(-1)


def fit_gru_plain_tuned(data, t0, tr, te, ye, rng, mech, rate, grid):
    """Same nested inner-validation tuning as benchmark_rigorous.fit_gru_tuned,
    but on the value-only sequence (no mask channel)."""
    X, M = seq_tensors(data, t0, mech, rate, rng)
    inp = X  # value-only
    ntr = len(tr)
    r2 = np.random.default_rng(int(rng.integers(1e6)))
    perm = r2.permutation(ntr); cut = int(0.8 * ntr)
    tr_in, val_in = tr[perm[:cut]], tr[perm[cut:]]
    yi_tr = torch.tensor(ye[tr_in].astype(float)); yi_val = torch.tensor(ye[val_in].astype(float))
    torch.manual_seed(int(rng.integers(1e6)))

    def run(h, dp):
        torch.manual_seed(int(rng.integers(1e6)))
        m = PlainGRUTuned(inp.shape[2], hidden=h, dropout=dp)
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
    m = PlainGRUTuned(inp.shape[2], hidden=h, dropout=dp)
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


def surv_prob_enet(Xtr, Xte, ytr_t, ytr_e, at):
    Xtr, Xte = drop_const(Xtr, Xte)
    df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
    c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
    c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
    return np.asarray(c.predict_survival_function(Xte, times=[at]).T.values).reshape(-1, 1)


BRIER_OUT = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_brier.csv")
_BRIER = []


def _load_brier():
    if os.path.exists(BRIER_OUT):
        _BRIER.extend(pd.read_csv(BRIER_OUT).to_dict("records"))


def run_brier_dataset(key, data):
    done = {(r["dataset"], r["landmark"]) for r in _BRIER}
    rows = []
    for t0 in data["landmarks"]:
        if (key, float(t0)) in done:
            print("skip brier", key, t0, flush=True)
            continue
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
            # ---- complete data ----
            try:
                Xtri = Xtr.fillna(Xtr.median()); Xtei = Xte.fillna(Xte.median())
                S = surv_prob_enet(Xtri, Xtei, ytr_t, ytr_e, at)
                rows.append(dict(dataset=key, landmark=t0, setting="full", mech="-", rate=0.0,
                                 model="cox_en", repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                 ici=ici_at(yte_t, yte_e, S, at)))
            except Exception:
                pass
            try:
                sc, _, _ = fit_gru_plain_tuned(data, t0, tr, te, yevent, rng, None, 0.0, DL_GRID)
                S = (1 - 1.0 / (1.0 + np.exp(sc))).reshape(-1, 1)
                rows.append(dict(dataset=key, landmark=t0, setting="full", mech="-", rate=0.0,
                                 model="gru_plain", repeat=r, brier=brier_at2(surv_tr, surv_te, S, at),
                                 ici=ici_at(yte_t, yte_e, S, at)))
            except Exception:
                pass
            # ---- missing settings (Tables S7-S8 report complete vs 60% MNAR only) ----
            for mech, rate in (("MNAR", 0.6),):
                    mask = inject_missing_explicit(X[cols_last].values, mech, rate, beta=1.2, rng=rng)
                    Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
                    best, bi = -1.0, "Mean"
                    for imp in ("Mean", "KNN", "MICE"):
                        Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                        try:
                            Xtri2, Xtei2 = drop_const(Xtri, Xtei)
                            df = Xtri2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                            c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                            c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                            a = timed_auc(c.predict_partial_hazard(Xtei2).values, surv_tr, surv_te, at)
                            if a > best:
                                best, bi = a, imp
                        except Exception:
                            pass
                    try:
                        Xtri, Xtei = impute_pair(Xmtr, Xmte, bi)
                        S = surv_prob_enet(Xtri, Xtei, ytr_t, ytr_e, at)
                        rows.append(dict(dataset=key, landmark=t0, setting="missing", mech=mech,
                                         rate=rate, model="cox_en", repeat=r,
                                         brier=brier_at2(surv_tr, surv_te, S, at),
                                         ici=ici_at(yte_t, yte_e, S, at)))
                    except Exception:
                        pass
                    try:
                        sc, _, _ = fit_gru_plain_tuned(data, t0, tr, te, yevent, rng, mech, rate, DL_GRID)
                        S = (1 - 1.0 / (1.0 + np.exp(sc))).reshape(-1, 1)
                        rows.append(dict(dataset=key, landmark=t0, setting="missing", mech=mech,
                                         rate=rate, model="gru_plain", repeat=r,
                                         brier=brier_at2(surv_tr, surv_te, S, at),
                                         ici=ici_at(yte_t, yte_e, S, at)))
                    except Exception:
                        pass
        _BRIER.extend(rows)
        pd.DataFrame(_BRIER).to_csv(BRIER_OUT, index=False)
        print("done brier", key, t0, "total", len(_BRIER), flush=True)
    return rows


def run_beta_sens():
    rows = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids)]:
        data = loader()
        for t0 in data["landmarks"][:1]:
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
                        best, bi = -1.0, "Mean"
                        for imp in ("Mean", "KNN", "MICE"):
                            try:
                                Xtri, Xtei = impute_pair(Xmtr, Xmte, imp)
                                Xtri2, Xtei2 = drop_const(Xtri, Xtei)
                                df = Xtri2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                                c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                                c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                                a = timed_auc(c.predict_partial_hazard(Xtei2).values, surv_tr, surv_te, at)
                                if a > best:
                                    best, bi = a, imp
                            except Exception:
                                pass
                        rows.append(dict(dataset=key, landmark=t0, beta=beta, rate=rate,
                                         model="cox_en", repeat=r, auc=best))
                        try:
                            sc, _, _ = fit_gru_plain_tuned(data, t0, tr, te, yevent, rng,
                                                           "MNAR", rate, DL_GRID)
                            rows.append(dict(dataset=key, landmark=t0, beta=beta, rate=rate,
                                             model="gru_plain", repeat=r,
                                             auc=timed_auc(sc, surv_tr, surv_te, at)))
                        except Exception:
                            pass
        print("done beta", key, flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    _load_brier()
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve)]:
        run_brier_dataset(key, loader())
    pd.DataFrame(_BRIER).to_csv(BRIER_OUT, index=False)
    print("BRIER done", len(_BRIER), flush=True)

    b2 = run_beta_sens()
    pd.DataFrame(b2).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_beta.csv"), index=False)
    print("BETA done", len(b2), flush=True)
    print(pd.DataFrame(b2).groupby(["dataset", "beta", "rate", "model"])["auc"].mean().round(3).to_string())
