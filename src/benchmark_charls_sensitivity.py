"""CHARLS cohort-construction sensitivity analyses (#130, #131).

Two variant cohorts are evaluated with the same six-model refit protocol used for
the primary CHARLS refit arm (70/30 fixed-seed repeats, B=5; transformer
mini-batch 512, 30 epochs, two seeds), so any ranking/metric shift can be read
against the archived primary refit summary.

Variants
--------
* ``dated`` (#130): only events with an exact death year-month
  (``date_available=1``, n=457) remain events; events known only from an interval
  roster are right-censored at the interval left boundary (``time_left``).
  Censored participants are unchanged. Tests whether midpoint imputation of
  interval-censored deaths drives the internal refit results.
* ``code9`` (#131): primary analysis excludes respondents whose vital status is
  unknown in every roster wave (pure code 9, n=2,016). This variant retains them
  as right-censored at the last observed contact wave. Event count is unchanged;
  tests whether dropping these respondents changes model ranking or calibration.

Outputs
-------
* ``data/data_charls_id_dated.csv`` / ``data_charls_id_code9.csv`` variant id tables.
* ``results/external_charls_refit_dated.csv`` / ``_summary.csv``
* ``results/external_charls_refit_code9.csv`` / ``_summary.csv``
* ``results/charls_sensitivity_comparison.csv`` primary vs variants per-model metrics
  and within-cohort C-index ranking.
"""
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smartsurv import config, protocol, metrics
from smartsurv.datasets import load_cohort
from smartsurv.models.base import TaskContext
from smartsurv.models.registry import get_model
import build_charls_cohort as B
from benchmark_external_charls_refit import _fit_trans, _survival_prob

RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "smartsurv" / "data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans"]
HORIZONS = [3.0, 5.0]
MIN_AT_RISK = config.MIN_AT_RISK


def variant_data(idf):
    """Wrap an idf table in the same data-dict shape used by ``load_cohort``."""
    base = load_cohort("CHARLS")
    d = dict(base)
    long = idf.copy()
    long["year"] = 0.0
    d["idf"] = idf.reset_index(drop=True)
    d["long"] = long.reset_index(drop=True)
    return d


def run_refit(data, tag, n_events_expected=None):
    """Run the six-model B-repeat refit loop; return raw and summary frames."""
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
            row = dict(source="CHARLS", arm=f"refit_sensitivity_{tag}",
                       model=model_name, repeat=repeat,
                       n_train=len(tr), n_test=len(te),
                       n_events=int(yevent.sum()))
            try:
                model = get_model(model_name)
                if model_name == "trans":
                    _fit_trans(model, Xtr, yevent[tr], task)
                else:
                    model.fit(Xtr, ytime[tr], yevent[tr], task)
                score = np.asarray(model.risk(Xte), dtype=float).ravel()
                score = np.clip(score, -1e30, 1e30)
                row["cindex"] = float(concordance_index_censored(
                    yte_e.astype(bool), yte_t, score)[0])
                for at in HORIZONS:
                    row[f"auc{int(at)}"] = metrics.timed_auc(score, surv_tr, surv_te, at)
                    S = _survival_prob(model, Xte, at)
                    row[f"brier{int(at)}"] = metrics.brier_at(surv_tr, surv_te, S, at)
                    row[f"ici{int(at)}"] = metrics.ici_at(yte_t, yte_e, S.ravel(), at)
            except Exception as exc:  # mirror primary refit failure fallback
                row["note"] = f"failed: {type(exc).__name__}: {exc}"
                for m in ["cindex", "auc3", "auc5", "brier3", "brier5",
                          "ici3", "ici5"]:
                    row[m] = np.nan
            rows.append(row)
            print(tag, repeat, model_name, round(row.get("cindex") or np.nan, 3),
                  flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS_DIR / f"external_charls_refit_{tag}.csv", index=False)

    metric_cols = ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]
    agg = raw.groupby("model")[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["model" if c[0] == "model" else f"{c[0]}_{c[1]}"
                   for c in agg.columns]
    agg.to_csv(RESULTS_DIR / f"external_charls_refit_{tag}_summary.csv", index=False)
    return raw, agg


def build_dated(primary_idf):
    """#130: keep exact-date events; interval-only deaths right-censored at left."""
    idf = primary_idf.copy()
    undated = (idf.surv_event == 1) & (idf.date_available == 0)
    idf.loc[undated, "surv_event"] = 0
    idf.loc[undated, "surv_time"] = idf.loc[undated, "time_left"]
    idf.loc[idf.surv_time < 1 / 12, "surv_time"] = 1 / 12
    idf["variant"] = "dated"
    return idf


def build_code9():
    """#131: retain pure-code9 respondents censored at last contact wave."""
    src = B.load_sources()
    idf, audit = B.build_endpoint(src, retain_code9=True)
    idf = B.attach_features(src, idf)
    idf["variant"] = "code9"
    return idf, audit


def main():
    primary_idf = pd.read_csv(DATA_DIR / "data_charls_id.csv", dtype={"id": str})
    print("primary N", len(primary_idf), "events", int(primary_idf.surv_event.sum()))

    # #130 dated subset
    dated_idf = build_dated(primary_idf)
    dated_idf.to_csv(DATA_DIR / "data_charls_id_dated.csv", index=False)
    print("dated N", len(dated_idf), "events", int(dated_idf.surv_event.sum()))
    _, dated_agg = run_refit(variant_data(dated_idf), "dated")

    # #131 code9 retained
    code9_idf, audit = build_code9()
    code9_idf.to_csv(DATA_DIR / "data_charls_id_code9.csv", index=False)
    print("code9 N", len(code9_idf), "events", int(code9_idf.surv_event.sum()),
          "code9 censored", int(code9_idf.code9_unknown.sum()))
    _, code9_agg = run_refit(variant_data(code9_idf), "code9")

    # comparison against the archived primary refit summary
    primary_agg = pd.read_csv(RESULTS_DIR / "external_charls_refit_summary.csv")
    metric_cols = ["cindex", "auc3", "auc5"]
    comp = primary_agg[["model"] + [f"{m}_mean" for m in metric_cols]].copy()
    comp.columns = ["model"] + [f"primary_{m}" for m in metric_cols]
    for tag, agg in [("dated", dated_agg), ("code9", code9_agg)]:
        sub = agg[["model"] + [f"{m}_mean" for m in metric_cols]].copy()
        sub.columns = ["model"] + [f"{tag}_{m}" for m in metric_cols]
        comp = comp.merge(sub, on="model", how="left")
        comp[f"{tag}_cindex_rank"] = comp[f"{tag}_cindex"].rank(ascending=False).astype(int)
    comp["primary_cindex_rank"] = comp["primary_cindex"].rank(ascending=False).astype(int)
    comp = comp.sort_values("primary_cindex", ascending=False)
    comp.to_csv(RESULTS_DIR / "charls_sensitivity_comparison.csv", index=False)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
