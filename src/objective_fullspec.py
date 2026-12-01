# -*- coding: utf-8 -*-
"""objective_fullspec.py
C-scheme: full-follow-up BCE vs horizon-aligned BCE, main-protocol specification.

Single controlled contrast on the deep-arm subset, complete cases only:
  full_event : BCE on the full-follow-up event indicator (current protocol baseline)
  horizon_excl: BCE on I(event in (t0, at]); early-censored training samples dropped

Protocol mirrors the main benchmark: B=5 splits, 2-seed prediction averaging,
100 epochs, hidden 32, dropout 0.3, StandardScaler; evaluation is unchanged
(IPCW cumulative dynamic AUC at at=t0+horizon). The reduced pilot
(pilot_objective_sensitivity.py: B=3, one seed, 60 epochs) is a feasibility probe
and its numbers are NOT reported.

Output: results/objective_fullspec.csv
"""
import os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv

from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl,
    load_epileptic, build_landmark, drop_constant, seq_tensors, timed_auc, DATA_DIR)

SEED = 2026
B = 5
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


class PlainGRU(torch.nn.Module):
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

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TransSurv(torch.nn.Module):
    def __init__(self, n_feat, hidden=32, dropout=0.3, nhead=4, nlayer=1):
        super().__init__()
        self.proj = torch.nn.Linear(1, hidden)
        layer = torch.nn.TransformerEncoderLayer(hidden, nhead, dim_feedforward=hidden * 2,
                                                 dropout=dropout, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, nlayer)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        t = x.unsqueeze(-1)
        h = torch.relu(self.proj(t)); h = self.enc(h); z = h.mean(1)
        return self.head(z).squeeze(-1)


def train_dl(model, x_tr, y_tr, epochs=DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = torch.tensor(y_tr.astype(float))
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), labels); loss.backward(); opt.step()
    model.eval()
    return model


def horizon_labels(yt, ye, at):
    y = np.zeros(len(yt), dtype=float)
    y[(ye == 1) & (yt <= at + 1e-9)] = 1.0
    early = (ye == 0) & (yt < at - 1e-9)
    return y, early


LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "HEART": load_heartvalve,
           "CSL": load_csl, "EPI": load_epileptic}


def run_one(key, data, t0):
    X, ytime, yevent, at_risk = build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    if len(idx) < 40:
        return []
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    rows = []
    for r in range(B):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(idx)
        cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
        ytr_t, ytr_e = ytime[tr], yevent[tr]
        surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
        surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

        scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
        Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)),
                              columns=Xfull.columns, index=Xfull.index)
        XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
        XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
        Xtr2, _ = drop_constant(XtrF, XtrF)
        colsC = list(Xtr2.columns)
        Xte2 = XteF[colsC]
        Xtr_t = torch.tensor(Xtr2[colsC].astype(float).values, dtype=torch.float32)
        Xte_t = torch.tensor(Xte2[colsC].astype(float).values, dtype=torch.float32)

        Xs, Ms = seq_tensors(data, t0, None, 0.0, rng)
        inp = torch.cat([Xs, Ms], dim=2)
        seq_tr, seq_te = inp[tr], inp[te]
        plain_tr, plain_te = Xs[tr], Xs[te]

        y_h, early = horizon_labels(ytr_t, ytr_e, at)
        objectives = {
            "full_event": dict(y=ytr_e.astype(float), keep=np.ones(len(tr), dtype=bool)),
            "horizon_excl": dict(y=y_h, keep=~early),
        }
        models = {"deepsurv": ("tab",), "trans": ("tab",),
                  "gru_d": ("seq",), "gru_plain": ("plain",)}

        for obj, spec in objectives.items():
            keep = spec["keep"]
            y_o = spec["y"][keep]
            n_train = int(keep.sum())
            if n_train < 8 or len(np.unique(y_o)) < 2:
                for mname in models:
                    rows.append(dict(dataset=key, landmark=t0, repeat=r, objective=obj,
                                     model=mname, n_train=n_train, auc=np.nan))
                continue
            for mname, (kind,) in models.items():
                if kind == "tab":
                    x_in, x_out = Xtr_t[keep], Xte_t
                elif kind == "seq":
                    x_in, x_out = seq_tr[keep], seq_te
                else:
                    x_in, x_out = plain_tr[keep], plain_te
                preds = []
                for s in range(N_SEED):
                    if mname == "deepsurv":
                        m = DeepSurv(x_in.shape[1], hidden=32)
                    elif mname == "trans":
                        m = TransSurv(x_in.shape[1], hidden=32)
                    elif mname == "gru_d":
                        m = GRUD_drop(x_in.shape[2], hidden=32)
                    else:
                        m = PlainGRU(x_in.shape[2], hidden=32)
                    m = train_dl(m, x_in, y_o, seed=r * 10 + s)
                    with torch.no_grad():
                        preds.append(m(x_out).numpy())
                score = np.mean(preds, axis=0)
                auc = timed_auc(score, surv_tr, surv_te, at)
                rows.append(dict(dataset=key, landmark=t0, repeat=r, objective=obj,
                                 model=mname, n_train=n_train, auc=float(auc)))
        print(f"[{key}] t0={t0} repeat {r} done", flush=True)
    return rows


def main():
    out = str(Path(__file__).resolve().parent.parent / "results" / "objective_fullspec.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_rows = []
    for key, loader in LOADERS.items():
        data = loader()
        for t0 in data["landmarks"]:
            all_rows += run_one(key, data, t0)
            pd.DataFrame(all_rows).to_csv(out, index=False)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("objective full-spec done:", len(all_rows), "rows ->", out)


if __name__ == "__main__":
    main()
