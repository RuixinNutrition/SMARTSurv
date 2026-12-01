"""CHARLS refit arm under benchmark-cohort sample sizes (subsample sensitivity).

The hierarchy B refit arm trains the six tabular models on the full CHARLS
external cohort (about 10.5k training rows). This script shrinks CHARLS to the
benchmark-cohort scale (n in {100, 150, 200, 250}), preserving the observed event
proportion by stratified sampling, then refits the same six tabular models under
the identical 70/30 fixed-seed splits and full-feature protocol. The purpose is to
check whether the large-cohort refit ranking survives when the external cohort is
reduced to small-cohort scale. Sequence models are excluded because CHARLS
contributes a single baseline time point.

Outputs
-------
* ``results/external_charls_refit_subsample.csv`` — repeat-level metrics.
* ``results/external_charls_refit_subsample_summary.csv`` — model x n mean/SD.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

from smartsurv import config, protocol, metrics
from smartsurv.datasets import load_cohort
from smartsurv.models.base import TaskContext
from smartsurv.models.registry import get_model

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans"]
HORIZONS = [3.0, 5.0]
SAMPLE_SIZES = [100, 150, 200, 250]
METRIC_COLS = ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]


def stratified_sample(idx, events, n, rng):
    """Sample n rows stratified on the event indicator, keeping the event rate."""
    e_idx = idx[events[idx]]
    c_idx = idx[~events[idx]]
    k_e = min(len(e_idx), max(5, int(round(n * events[idx].mean()))))
    k_c = min(n - k_e, len(c_idx))
    k_e = n - k_c
    es = rng.choice(e_idx, size=k_e, replace=False)
    cs = rng.choice(c_idx, size=k_c, replace=False)
    return np.concatenate([es, cs])


def survival_prob(model, Xte, at):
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
    for n in SAMPLE_SIZES:
        for repeat in range(config.B):
            rng = np.random.default_rng(config.SEED + repeat)
            sub = stratified_sample(idx, yevent, n, rng)
            tr, te = protocol.split_indices(sub, rng)
            Xtr, Xte = protocol.prepare_tabular(Xfull, cols_last, tr, te,
                                                "full", "-", 0.0, rng)
            surv_tr = metrics.survival_from_arrays(ytime[tr], yevent[tr])
            surv_te = metrics.survival_from_arrays(ytime[te], yevent[te])

            yte_t, yte_e = ytime[te], yevent[te]
            test_lo, test_hi = float(yte_t.min()), float(yte_t.max())
            for model_name in MODELS:
                task = TaskContext(cohort=data, t0=0.0, tr=tr, te=te,
                                   ytime=ytime, yevent=yevent, at=3.0, rng=rng,
                                   setting="full", repeat=repeat)
                row = dict(source="CHARLS", arm=f"refit_subsample_n{n}",
                           sample_size=n, model=model_name, repeat=repeat,
                           n_train=len(tr), n_test=len(te),
                           n_events_sub=int(yevent[sub].sum()),
                           n_events_test=int(yevent[te].sum()))
                for m in METRIC_COLS:
                    row[m] = np.nan
                notes = []
                try:
                    model = get_model(model_name)
                    model.fit(Xtr, ytime[tr], yevent[tr], task)
                    score = np.asarray(model.risk(Xte), dtype=float).ravel()
                    score = np.clip(score, -1e30, 1e30)
                    row["cindex"] = float(concordance_index_censored(
                        yte_e.astype(bool), yte_t, score)[0])
                except Exception as exc:
                    notes.append(f"fit/rank: {type(exc).__name__}: {exc}")
                else:
                    for at in HORIZONS:
                        if not (test_lo <= at < test_hi):
                            notes.append(f"horizon {at:g} outside test follow-up "
                                         f"[{test_lo:.2f},{test_hi:.2f})")
                            continue
                        try:
                            row[f"auc{int(at)}"] = metrics.timed_auc(
                                score, surv_tr, surv_te, at)
                        except Exception as exc:
                            notes.append(f"auc{int(at)}: {type(exc).__name__}")
                        try:
                            S = survival_prob(model, Xte, at)
                            row[f"brier{int(at)}"] = metrics.brier_at(
                                surv_tr, surv_te, S, at)
                            row[f"ici{int(at)}"] = metrics.ici_at(
                                yte_t, yte_e, S.ravel(), at)
                        except Exception as exc:
                            notes.append(f"brier/ici{int(at)}: {type(exc).__name__}")
                row["note"] = "; ".join(notes)
                rows.append(row)
                print(n, repeat, model_name,
                      round(row.get("cindex") or np.nan, 3),
                      row.get("note", "")[:40], flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS_DIR, "external_charls_refit_subsample.csv"),
               index=False)

    agg = raw.groupby(["sample_size", "model"])[METRIC_COLS].agg(["mean", "std"]).reset_index()
    agg.columns = ["sample_size" if c[0] == "sample_size" else
                   "model" if c[0] == "model" else f"{c[0]}_{c[1]}"
                   for c in agg.columns]
    valid = raw.groupby(["sample_size", "model"])["cindex"].apply(
        lambda s: int(s.notna().sum())).rename("n_valid").reset_index()
    ev = raw.groupby(["sample_size", "model"])["n_events_test"].mean().round(1).rename(
        "n_events_test_mean").reset_index()
    agg = agg.merge(valid, on=["sample_size", "model"]).merge(
        ev, on=["sample_size", "model"])
    agg.to_csv(os.path.join(RESULTS_DIR, "external_charls_refit_subsample_summary.csv"),
               index=False)
    print("saved subsample rows=", len(raw))


if __name__ == "__main__":
    main()
