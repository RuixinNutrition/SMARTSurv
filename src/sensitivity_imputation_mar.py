# -*- coding: utf-8 -*-
"""Targeted sensitivity analyses for the SMARTSurv benchmark.

Two narrow analyses are separated from the archived main grid:

1. ``impute``: PBC2 natural-missing biomarkers are kept as NaN until the split,
   then imputed from the training fold only. This isolates the pre-split
   full-cohort mean imputation used by the archived loader.
2. ``mar_true``: a covariate-dependent MAR arm, in which patient-level missingness
   depends on observed baseline/count predictors. This supplements the archived
   pseudo-MAR (patient-heterogeneous latent logit) arm.

Only archived protocols and fixed seeds are reused; no new model family is added.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from smartsurv import config, datasets, metrics, protocol
from smartsurv.models.base import TaskContext
from smartsurv.models.registry import get_model

HERE = Path(__file__).resolve().parent
RES = REPO / "results"


def load_pbc2_raw():
    """PBC2 loader that preserves natural biomarker NaNs until split time."""
    long = pd.read_csv(config.locate("data_pbc2.csv"))
    long["id"] = long["id"].astype(int)
    idf = pd.read_csv(config.locate("data_pbc2_id.csv"))
    idf["id"] = idf["id"].astype(int)
    biomarkers = ["serBilir", "serChol", "albumin", "alkaline", "SGOT",
                  "platelets", "prothrombin"]
    for c in biomarkers:
        v = pd.to_numeric(long[c], errors="coerce")
        long[c] = np.log1p(v)
    return dict(
        long=long, idf=idf, id_col="id", biomarkers=biomarkers,
        baseline=["age", "sex", "drug"], time_var="year",
        surv_time="years", surv_event="status2",
        landmarks=[0.0, 1.0, 2.0], horizon=2.0,
    )


def observed_predictors(X, baseline):
    cols = [c for c in X.columns if c in baseline or c.endswith("_n") or c == "n_visits"]
    Z = X[cols].copy()
    for c in Z.columns:
        Z[c] = pd.to_numeric(Z[c], errors="coerce")
    Z = Z.fillna(Z.median(numeric_only=True))
    return StandardScaler().fit_transform(Z.values.astype(float))


def inject_mar_observed(X_last, Z, rate, rng):
    """Patient-level true MAR mask: selected by an observed-covariate score."""
    n, nf = X_last.shape
    if rate <= 0:
        return np.zeros((n, nf), dtype=bool)
    Z = np.nan_to_num(Z.astype(float), nan=0.0)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    beta = rng.normal(size=Z.shape[1])
    score = Z @ beta
    k = int(round(rate * n))
    order = np.argsort(-score)
    mask = np.zeros((n, nf), dtype=bool)
    mask[order[:k], :] = True
    return mask


def prepare_tabular_sensitive(Xfull, cols_last, tr, te, setting, mech, rate, rng,
                               mar_mask=None):
    if setting == "full":
        med = Xfull.iloc[tr].median(numeric_only=True)
        Xtr = Xfull.iloc[tr].fillna(med)
        Xte = Xfull.iloc[te].fillna(med)
        scaler = StandardScaler().fit(Xtr.astype(float))
        Xtr = pd.DataFrame(scaler.transform(Xtr.astype(float)), columns=Xtr.columns)
        Xte = pd.DataFrame(scaler.transform(Xte.astype(float)), columns=Xte.columns)
    else:
        if mech == "MAR_true" and mar_mask is not None:
            last_vals = Xfull[cols_last].astype(float).values.copy()
            last_vals[mar_mask] = np.nan
            Xm = Xfull.copy()
            for c in cols_last:
                Xm[c] = Xm[c].astype(float)
            Xm[cols_last] = last_vals
        else:
            mask = protocol.inject_missing(Xfull[cols_last].values, mech, rate, rng)
            Xm = Xfull.copy()
            Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
        Xtri, Xtei = protocol.impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
        scaler = StandardScaler().fit(Xtri.astype(float))
        Xtr = pd.DataFrame(scaler.transform(Xtri.astype(float)), columns=Xtri.columns)
        Xte = pd.DataFrame(scaler.transform(Xtei.astype(float)), columns=Xtei.columns)
    Xtr2, _ = protocol.drop_constant(Xtr, Xtr)
    keep = list(Xtr2.columns)
    return Xtr[keep], Xte[keep]


def sequence_sensitive(data, t0, mech, rate, rng, mar_patient_mask=None):
    X, M = protocol.seq_tensors(data, t0, None, 0.0, rng)
    if mech == "MAR_true" and mar_patient_mask is not None:
        patient_mask = np.asarray(mar_patient_mask).any(axis=1)
        X[patient_mask] = 0.0
        M[patient_mask] = 0.0
    elif rate > 0:
        # Reuse the archived sequence injection for MCAR/MNAR/pseudo-MAR.
        X, M = protocol.seq_tensors(data, t0, mech, rate, rng)
    return X, M


def make_context(data, t0, repeat, mar_mask=None):
    X, ytime, yevent, at_risk = protocol.build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    if len(idx) < config.MIN_AT_RISK:
        return None
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()
    rng = np.random.default_rng(config.SEED + repeat)
    tr, te = protocol.split_indices(idx, rng)
    Z = observed_predictors(X, data["baseline"])
    if mar_mask is None:
        mar_mask = inject_mar_observed(Xfull[cols_last].values, Z, 0.0, rng)
    return dict(
        data=data, t0=float(t0), at=at, rng=rng, tr=tr, te=te,
        ytime=ytime, yevent=yevent, ytr_t=ytime[tr], ytr_e=yevent[tr],
        Xfull=Xfull, cols_last=cols_last,
        repeat=repeat, Z=Z, mar_mask=mar_mask,
    )


def evaluate_one(ctx, setting, mech, rate, model_name, seq_override=None):
    surv_tr = metrics.survival_from_arrays(ctx["ytr_t"], ctx["yevent"][ctx["tr"]])
    surv_te = metrics.survival_from_arrays(ctx["ytime"][ctx["te"]], ctx["yevent"][ctx["te"]])
    task = TaskContext(
        cohort=ctx["data"], t0=ctx["t0"], tr=ctx["tr"], te=ctx["te"],
        ytime=ctx["ytime"], yevent=ctx["yevent"], at=ctx["at"], rng=ctx["rng"],
        setting=setting, mech=mech, rate=float(rate), repeat=ctx["repeat"],
    )
    model = get_model(model_name)
    if model.family == "tabular":
        Xtr, Xte = prepare_tabular_sensitive(
            ctx["Xfull"], ctx["cols_last"], ctx["tr"], ctx["te"],
            setting, mech, rate, ctx["rng"], ctx["mar_mask"])
        model.fit(Xtr, ctx["ytr_t"], ctx["ytr_e"], task)
        score = model.risk(Xte)
    else:
        seq = seq_override or sequence_sensitive(
            ctx["data"], ctx["t0"], mech, rate, ctx["rng"], ctx["mar_mask"])
        task.seq = seq
        model.fit_sequence(task)
        score = model.risk_sequence(task)
    auc = metrics.timed_auc(score, surv_tr, surv_te, ctx["at"])
    return dict(
        dataset=ctx["data"].get("key", "PBC2"), landmark=ctx["t0"], setting=setting,
        mechanism=mech, rate=float(rate), model=model_name, repeat=ctx["repeat"],
        auc=float(auc),
    )


def run_imputation(models, repeats):
    data = load_pbc2_raw()
    data["key"] = "PBC2"
    rows = []
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.6)]
    for t0 in data["landmarks"]:
        for repeat in repeats:
            ctx = make_context(data, t0, repeat)
            if ctx is None:
                continue
            for setting, mech, rate in settings:
                for model_name in models:
                    try:
                        rows.append(evaluate_one(ctx, setting, mech, rate, model_name))
                    except Exception as exc:
                        rows.append(dict(
                            dataset="PBC2", landmark=float(t0), setting=setting,
                            mechanism=mech, rate=float(rate), model=model_name,
                            repeat=repeat, auc=np.nan, error=repr(exc)))
    return pd.DataFrame(rows)


def run_mar_true(models, repeats):
    rows = []
    for key in datasets.LOADERS:
        data = datasets.load_cohort(key)
        data["key"] = key
        t0 = float(data["landmarks"][0])
        for repeat in repeats:
            rng0 = np.random.default_rng(config.SEED + repeat)
            X, _, _, _ = protocol.build_landmark(data, t0)
            idx = np.where((data["idf"][data["surv_time"]] >= t0 - 1e-9).values)[0]
            cols_last = [c for c in X.columns if c.endswith("_last")]
            Z = observed_predictors(X, data["baseline"])
            mar_mask = inject_mar_observed(X[cols_last].values, Z, 0.6, rng0)
            for rate in [0.4, 0.6]:
                mar_mask = inject_mar_observed(X[cols_last].values, Z, rate, rng0)
                for setting, mech in [("missing", "MAR_true")]:
                    ctx = make_context(data, t0, repeat, mar_mask=mar_mask)
                    if ctx is None:
                        continue
                    for model_name in models:
                        try:
                            rows.append(evaluate_one(ctx, setting, mech, rate, model_name))
                        except Exception as exc:
                            rows.append(dict(
                                dataset=key, landmark=t0, setting=setting,
                                mechanism=mech, rate=rate, model=model_name,
                                repeat=repeat, auc=np.nan, error=repr(exc)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["impute", "mar_true"], required=True)
    ap.add_argument("--repeats", type=int, default=config.B)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    repeats = range(args.repeats)

    if args.task == "impute":
        models = args.models or ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans",
                                 "gru", "gru_plain", "ddh"]
        out = RES / "imputation_trainfold_sensitivity.csv"
        df = run_imputation(models, repeats)
    else:
        models = args.models or ["cox", "rsf", "xgb", "deepsurv", "trans", "gru"]
        out = RES / "mar_true_model_panel.csv"
        df = run_mar_true(models, repeats)

    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out} rows={len(df)}")


if __name__ == "__main__":
    main()
