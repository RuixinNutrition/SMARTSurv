# -*- coding: utf-8 -*-
"""Pilot: does the training-target choice move the deep-model ranking?

Three objectives, same splits/features/architecture/seed:
  full_event  : BCE on full-follow-up event indicator (current protocol, baseline)
  horizon_excl: BCE on I(event in (t0,at]); early-censored training samples dropped
  horizon_ipcw: BCE on I(event in (t0,at]); early-censored kept with IPCW weight 1/G(at)

Evaluation unchanged: IPCW cumulative dynamic AUC at at=t0+horizon.
This is a feasibility probe (B=3, 1 seed, 60 epochs), NOT a reported result.
"""
import os, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc
from lifelines import KaplanMeierFitter
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve,
    load_csl, load_epileptic,
    build_landmark, inject_missing, impute_pair, seq_tensors, drop_constant,
    DATA_DIR)

SEED = 2026; B = 3; DL_EPOCHS = 60
torch.set_num_threads(4)

LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "HEART": load_heartvalve,
           "CSL": load_csl, "EPI": load_epileptic}
# pilot probes the objective axis on complete cases only; the missingness axis
# is orthogonal and is left to the full protocol.
SETTINGS = [("full", "-", 0.0)]


def horizon_labels(yt, ye, at):
    y = np.zeros(len(yt), dtype=float)
    y[(ye == 1) & (yt <= at + 1e-9)] = 1.0
    early = (ye == 0) & (yt < at - 1e-9)
    return y, early


def ipcw_weights(yt, ye, early, at):
    w = np.ones(len(yt))
    if early.sum() == 0:
        return w
    km = KaplanMeierFitter().fit(yt, ye)
    s_at = float(km.predict(at))
    g_at = max(1 - s_at, 0.05)  # clip against near-zero survival
    w[early] = min(1.0 / g_at, 10.0)
    return w


def train_dl(model, x_tr, y_tr, w_tr, seed, weighted=False):
    torch.manual_seed(seed % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    yt = torch.tensor(y_tr.astype(float))
    wt = torch.tensor(w_tr.astype(float)) if weighted else None
    lossf = torch.nn.BCEWithLogitsLoss(weight=wt, reduction="mean") if weighted \
        else torch.nn.BCEWithLogitsLoss()
    for _ in range(DL_EPOCHS):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), yt); loss.backward(); opt.step()
    model.eval()
    return model


class MLP(torch.nn.Module):
    def __init__(self, d, h=32, do=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(do),
            torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Dropout(do),
            torch.nn.Linear(h, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


class Trans(torch.nn.Module):
    def __init__(self, d, h=32, do=0.3):
        super().__init__()
        self.proj = torch.nn.Linear(1, h)
        layer = torch.nn.TransformerEncoderLayer(h, 4, h * 2, do, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, 1)
        self.head = torch.nn.Linear(h, 1)
    def forward(self, x):
        t = torch.relu(self.proj(x.unsqueeze(-1)))
        return self.head(self.enc(t).mean(1)).squeeze(-1)


class GRUD(torch.nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.gru = torch.nn.GRU(d, h, batch_first=True)
        self.head = torch.nn.Linear(h, 1)
    def forward(self, x):
        h, _ = self.gru(x); return self.head(h[:, -1, :]).squeeze(-1)


def timed_auc(score, surv_tr, surv_te, at):
    at = min(at, float(np.quantile(surv_tr["time"], 0.95)))
    _, a = cumulative_dynamic_auc(surv_tr, surv_te, score, [at])
    return float(a)


def run_one(key, data, t0, setting, mech, rate, rng):
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    if len(idx) < 40: return []
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X.copy()
    rows = []
    for r in range(B):
        rr = np.random.default_rng(SEED + r)
        perm = rr.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e = ytime[tr], yevent[tr]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

        if setting == "full":
            med = Xfull.iloc[tr].median(numeric_only=True)
            Xtr2 = Xfull.iloc[tr].fillna(med)
            Xte2 = Xfull.iloc[te].fillna(med)
            Xtr2, _ = drop_constant(Xtr2, Xtr2); colsC = list(Xtr2.columns)
            Xte2 = Xte2[colsC]; seq_mech, seq_rate = None, 0.0
        else:
            mask = inject_missing(Xfull[cols_last].values, mech, rate, rr)
            Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
            sc2 = StandardScaler().fit(Xtri.astype(float))
            Xtri = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
            Xtei = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
            Xtr2, _ = drop_constant(Xtri, Xtri); colsC = list(Xtr2.columns)
            Xte2 = Xtei[colsC]; seq_mech, seq_rate = mech, rate

        scaler = StandardScaler().fit(Xtr2[colsC].astype(float))
        Xtr_s = pd.DataFrame(scaler.transform(Xtr2[colsC].astype(float)), columns=colsC)
        Xte_s = pd.DataFrame(scaler.transform(Xte2[colsC].astype(float)), columns=colsC)
        Xtr_t = torch.tensor(Xtr_s.values, dtype=torch.float32)
        Xte_t = torch.tensor(Xte_s.values, dtype=torch.float32)

        # sequence tensors share the same split/missingness
        Xs, M = seq_tensors(data, t0, seq_mech, seq_rate, rr)
        inp = torch.cat([Xs, M], dim=2)
        seq_tr, seq_te = inp[tr], inp[te]
        seq_plain_tr, seq_plain_te = Xs[tr], Xs[te]

        y_h, early = horizon_labels(ytr_t, ytr_e, at)
        w_ipcw = ipcw_weights(ytr_t, ytr_e, early, at)

        objectives = {
            "full_event": (ytr_e.astype(float), np.ones(len(tr)), None),
            "horizon_excl": (y_h, np.ones(len(tr)), ~early),
            "horizon_ipcw": (y_h, w_ipcw, None),
        }
        nets = {"deepsurv": MLP, "trans": Trans, "gru_d": GRUD, "gru_plain": GRUD}
        for obj, (y, w, keep) in objectives.items():
            if keep is not None:
                k = keep
                y_o, w_o = y[k], w[k]
                x_tab, x_seq_d, x_seq_p = Xtr_t[k], seq_tr[k], seq_plain_tr[k]
            else:
                y_o, w_o = y, w
                x_tab, x_seq_d, x_seq_p = Xtr_t, seq_tr, seq_plain_tr
            for name, Net in nets.items():
                if name in ("gru_d",):
                    model = Net(x_seq_d.shape[2]); x_in, x_out = x_seq_d, seq_te
                elif name == "gru_plain":
                    model = Net(x_seq_p.shape[2]); x_in, x_out = x_seq_p, seq_plain_te
                else:
                    model = Net(x_tab.shape[1]); x_in, x_out = x_tab, Xte_t
                model = train_dl(model, x_in, y_o, w_o, seed=r * 10, weighted=(obj == "horizon_ipcw"))
                with torch.no_grad():
                    score = model(x_out).numpy()
                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, repeat=r, model=name, objective=obj,
                                 auc=float(timed_auc(score, surv_tr, surv_te, at))))
    return rows


def main():
    out = os.path.join(DATA_DIR, "results", "pilot_objective_sensitivity.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_rows = []
    for key, loader in LOADERS.items():
        data = loader()
        for t0 in data["landmarks"]:
            for setting, mech, rate in SETTINGS:
                rng = np.random.default_rng(SEED + int(t0 * 100))
                rows = run_one(key, data, t0, setting, mech, rate, rng)
                all_rows += rows
                print(f"[{key}] t0={t0} {setting} rows={len(rows)}", flush=True)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("pilot done:", len(all_rows), "->", out)


if __name__ == "__main__":
    main()
