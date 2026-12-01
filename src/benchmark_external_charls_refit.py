"""Hierarchy B: CHARLS internal refit arm (supplement frozen-vs-refit comparison).

The six tabular main models are refit on CHARLS train splits (70/30, B fixed-seed
repeats) using the full CHARLS feature set; evaluated on the held-out CHARLS test split.
This is an internal benchmark on the external cohort, not a frozen transfer. Sequence
models remain internal-only at the framework benchmark level and are not re-evaluated
here.

The transformer keeps its frozen-arm architecture and optimizer, but on the ~10.5k-row
CHARLS train split its CPU self-attention is trained in mini-batches (batch 512, 30
epochs, two seeds) instead of the framework's full-batch 100-epoch schedule; this
deviation is recorded per row and in the workbook notes.

Outputs
-------
* ``results/external_charls_refit.csv`` — repeat-level metrics.
* ``results/external_charls_refit_summary.csv`` — per-model mean (SD) over repeats.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

from smartsurv import config, protocol, metrics
from smartsurv.datasets import load_cohort
from smartsurv.models.base import TaskContext
from smartsurv.models.registry import get_model
from smartsurv.models.tabular import _TransSurvNet

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans"]
HORIZONS = [3.0, 5.0]
TRANS_BS = 512
TRANS_EPOCHS = 30


def _fit_trans(model, Xtr, ytr_e, ctx):
    """Mini-batch transformer fit for the large CHARLS train split (CPU budget)."""
    model.cols = list(Xtr.columns)
    x_tr = torch.tensor(Xtr.astype(float).values, dtype=torch.float32)
    labels = torch.tensor(ytr_e.astype(float))
    n = len(x_tr)
    model.models = []
    for s in range(config.N_SEED):
        seed = ctx.repeat * 10 + s
        torch.manual_seed(int(seed) % (2 ** 31))
        net = _TransSurvNet(x_tr.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rng = np.random.default_rng(seed)
        for _ in range(TRANS_EPOCHS):
            perm = rng.permutation(n)
            net.train()
            for b in range(0, n, TRANS_BS):
                ix = perm[b:b + TRANS_BS]
                opt.zero_grad()
                loss = torch.nn.BCEWithLogitsLoss()(net(x_tr[ix]), labels[ix])
                loss.backward()
                opt.step()
        net.eval()
        model.models.append(net)


def _survival_prob(model, Xte, at):
    try:
        if hasattr(model, "c"):
            S = model.c.predict_survival_function(Xte, times=[at])
            return np.asarray(S).reshape(-1, 1)
        if hasattr(model, "m") and hasattr(model.m, "predict_survival_function"):
            fns = model.m.predict_survival_function(Xte.values)
            return np.asarray([fn(at) for fn in fns]).reshape(-1, 1)
    except Exception:
        pass
    return np.full((len(Xte), 1), np.nan)


def main():
    data = load_cohort("CHARLS")
    X, ytime, yevent, at_risk = protocol.build_landmark(data, 0.0)
    idx = np.where(at_risk)[0]
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()

    rows = []
    for repeat in range(config.B):
        rng = np.random.default_rng(config.SEED + repeat)
        tr, te = protocol.split_indices(idx, rng)
        Xtr, Xte = protocol.prepare_tabular(Xfull, cols_last, tr, te,
                                            "full", "-", 0.0, rng)
        surv_tr = metrics.survival_from_arrays(ytime[tr], yevent[tr])
        surv_te = metrics.survival_from_arrays(ytime[te], yevent[te])
        yte_t, yte_e = ytime[te], yevent[te]

        for model_name in MODELS:
            task = TaskContext(cohort=data, t0=0.0, tr=tr, te=te,
                               ytime=ytime, yevent=yevent, at=3.0, rng=rng,
                               setting="full", repeat=repeat)
            row = dict(source="CHARLS", arm="refit", model=model_name, repeat=repeat,
                       n_train=len(tr), n_test=len(te), n_events=int(yevent.sum()))
            try:
                model = get_model(model_name)
                if model_name == "trans":
                    _fit_trans(model, Xtr, yevent[tr], task)
                    row["note"] = f"trans mini-batch {TRANS_BS}, {TRANS_EPOCHS} epochs, {config.N_SEED} seeds"
                else:
                    model.fit(Xtr, ytime[tr], yevent[tr], task)
                score = np.asarray(model.risk(Xte), dtype=float).ravel()
                # XGBoost survival risk (exp margin) can overflow on the larger CHARLS
                # train; rank metrics are monotone in the margin, so clip to finite.
                score = np.clip(score, -1e30, 1e30)
                row["cindex"] = float(concordance_index_censored(
                    yte_e.astype(bool), yte_t, score)[0])
                for at in HORIZONS:
                    row[f"auc{int(at)}"] = metrics.timed_auc(score, surv_tr, surv_te, at)
                    S = _survival_prob(model, Xte, at)
                    row[f"brier{int(at)}"] = metrics.brier_at(surv_tr, surv_te, S, at)
                    row[f"ici{int(at)}"] = metrics.ici_at(yte_t, yte_e, S.ravel(), at)
            except Exception as exc:
                row["note"] = f"failed: {type(exc).__name__}: {exc}"
                for m in ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]:
                    row[m] = np.nan
            rows.append(row)
            print(repeat, model_name, round(row.get("cindex") or np.nan, 3),
                  row.get("note", "")[:50], flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS_DIR, "external_charls_refit.csv"), index=False)

    metric_cols = ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]
    agg = raw.groupby("model")[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["model" if c[0] == "model" else f"{c[0]}_{c[1]}" for c in agg.columns]
    agg.to_csv(os.path.join(RESULTS_DIR, "external_charls_refit_summary.csv"), index=False)
    print("saved refit rows=", len(raw))


if __name__ == "__main__":
    main()
