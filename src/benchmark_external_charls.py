"""Frozen external validation on CHARLS (hierarchy A).

Protocol
--------
* A source cohort is trained **once on its full development cohort**, restricted to the
  feature subset shared with CHARLS; the fitted model, source median imputation and
  source standardization are then frozen. Nothing is refit, imputed or scaled on CHARLS.
* Two feature arms:
    - ``generic``: age + sex_male (available common demographics)
    - ``mapped``:  PBC2 only, adds cholesterol and platelets, source-scale log1p retained.
* Six tabular main models are evaluated: cox, cox_en, rsf, xgb, deepsurv, trans.
  Sequence models (gru, gru_plain, ddh) are excluded: CHARLS has a single baseline wave,
  so a sequence model cannot receive a repeated-measure trajectory; evaluating it would
  not be a fair test. Supplementary models stay in the CHARLS internal refit arm only.
* Metrics: Harrell C-index, cumulative/dynamic AUC at 3 and 5 years. Brier score and ICI
  calibration are added where a native survival function exists (Cox, elastic-net Cox,
  RSF); tree/boosting/deep risk-only models leave probability-level metrics NaN.

Excluded sources
----------------
* CSL: age is a centered deviation (raw age unavailable); the arm is excluded despite the
  verified sex coding (fac_sex 0 = female, 1 = male), because no transferable common
  covariate remains.
* HEART: sex coding verified against the joineR manual (sex 0 = male, 1 = female); the
  generic arm shares age and sex.

Output: ``results/external_charls_frozen.csv`` (one row per source x arm x model).
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored

from smartsurv import config
from smartsurv.datasets import load_cohort
from smartsurv.models.base import TaskContext
from smartsurv.models.registry import get_model
from smartsurv.metrics import survival_from_arrays, timed_auc, brier_at, ici_at

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = ["cox", "cox_en", "rsf", "xgb", "deepsurv", "trans"]
HORIZONS = [3.0, 5.0]
# source time unit relative to years (EPI loader keeps days)
TIME_SCALE = {"PBC2": 1.0, "AIDS": 1.0, "HEART": 1.0, "EPI": 365.25, "CSL": 1.0}

# sex_male harmonization: source column + value coded male.
# Verified directions: PBC2 sex=male; AIDS gender=male; HEART sex=0 (joineR::heart.valve);
# EPI gender=M; CSL fac_sex=1 male but the arm is excluded for centered age.
SEX_SPEC = {
    "PBC2": {"col": "sex", "male": "male"},
    "AIDS": {"col": "gender", "male": "male"},
    "HEART": {"col": "sex", "male": 0},
    "EPI": {"col": "gender", "male": "M"},
    "CSL": None,
}

# arm -> ordered shared feature names (post-harmonization)
ARMS = {
    "PBC2": {"generic": ["age", "sex_male"],
             "mapped": ["age", "sex_male", "serChol", "platelets"]},
    "AIDS": {"generic": ["sex_male"]},
    "HEART": {"generic": ["age", "sex_male"]},
    "EPI": {"generic": ["age", "sex_male"]},
}

# source biomarker -> CHARLS raw column; source values already log1p in the loader,
# CHARLS raw values are log1p here to match the source scale.
MAPPED_BIO = {"serChol": "bl_cho", "platelets": "bl_plt"}


def _last_bio(long_df, id_col, col, time_var):
    """Last non-missing biomarker value per person (source scale retained)."""
    return (long_df.sort_values(time_var)
            .groupby(id_col)[col]
            .last())


def source_matrix(key, data, arm_features):
    """Build the source shared-feature matrix on the source full cohort."""
    idf = data["idf"].reset_index(drop=True)
    cols = {}
    if "age" in arm_features:
        cols["age"] = pd.to_numeric(idf["age"], errors="coerce")
    if "sex_male" in arm_features:
        spec = SEX_SPEC[key]
        raw = idf[spec["col"]].astype(str).str.strip()
        cols["sex_male"] = (raw == str(spec["male"])).astype(float)
        cols["sex_male"][raw.isin(["nan", "NaN", ""])] = np.nan
    for bio in [b for b in arm_features if b in MAPPED_BIO]:
        vals = _last_bio(data["long"], data["id_col"], bio, data["time_var"])
        cols[bio] = idf[data["id_col"]].map(vals)
    X = pd.DataFrame(cols)
    t = pd.to_numeric(idf[data["surv_time"]], errors="coerce").to_numpy(float)
    e = pd.to_numeric(idf[data["surv_event"]], errors="coerce").to_numpy(float)
    return X, t, e


def charls_matrix(charls_data, arm_features):
    """Build the CHARLS shared-feature target matrix (no fitting on CHARLS)."""
    idf = charls_data["idf"].reset_index(drop=True)
    cols = {}
    if "age" in arm_features:
        cols["age"] = pd.to_numeric(idf["age"], errors="coerce")
    if "sex_male" in arm_features:
        cols["sex_male"] = pd.to_numeric(idf["gender"], errors="coerce")
    for bio, ch_col in MAPPED_BIO.items():
        if bio in arm_features:
            cols[bio] = np.log1p(pd.to_numeric(idf[ch_col], errors="coerce").clip(lower=0))
    X = pd.DataFrame(cols)
    t = pd.to_numeric(idf[charls_data["surv_time"]], errors="coerce").to_numpy(float)
    e = pd.to_numeric(idf[charls_data["surv_event"]], errors="coerce").to_numpy(float)
    return X, t, e


def fit_frozen(model_name, Xsrc, ysrc_t, ysrc_e, Xch, rng):
    ctx = TaskContext(cohort=None, t0=0.0, tr=np.arange(len(Xsrc)), te=np.arange(len(Xch)),
                       ytime=ysrc_t, yevent=ysrc_e, at=3.0, rng=rng,
                       setting="full", repeat=0)
    model = get_model(model_name)
    model.fit(Xsrc, ysrc_t, ysrc_e, ctx)
    score = np.asarray(model.risk(Xch), dtype=float).ravel()
    score = np.clip(score, -1e30, 1e30)
    return model, score


def survival_prob(model, Xch, at_source_unit):
    """Predicted survival probability at ``at_source_unit``; NaN where unavailable."""
    try:
        if hasattr(model, "c"):  # Cox / enet Cox
            S = model.c.predict_survival_function(Xch, times=[at_source_unit])
            return np.asarray(S).reshape(-1, 1)
        if hasattr(model, "m") and hasattr(model.m, "predict_survival_function"):
            fns = model.m.predict_survival_function(Xch.values)
            S = np.asarray([fn(at_source_unit) for fn in fns])
            return S.reshape(-1, 1)
    except Exception:
        pass
    return np.full((len(Xch), 1), np.nan)


def main():
    rng = np.random.default_rng(config.SEED)
    charls = load_cohort("CHARLS")
    ch_X0, ch_t, ch_e = charls_matrix(charls, [])
    surv_ch = survival_from_arrays(ch_t, ch_e)

    rows = []
    for key, arms in ARMS.items():
        data = load_cohort(key)
        for arm, features in arms.items():
            Xsrc, src_t, src_e = source_matrix(key, data, features)
            Xch, _, _ = charls_matrix(charls, features)

            # frozen preprocessing: median + scaler fit on source only
            median = Xsrc.median(numeric_only=True)
            Xsrc_i = Xsrc.fillna(median).astype(float)
            Xch_i = Xch.fillna(median).astype(float)
            scaler = StandardScaler().fit(Xsrc_i)
            Xsrc_s = pd.DataFrame(scaler.transform(Xsrc_i), columns=features)
            Xch_s = pd.DataFrame(scaler.transform(Xch_i), columns=features)

            surv_src = survival_from_arrays(src_t, src_e)
            scale = TIME_SCALE[key]

            for model_name in MODELS:
                row = dict(source=key, arm=arm, model=model_name,
                           n_source=len(Xsrc), n_source_events=int(src_e.sum()),
                           n_charls=len(Xch), features=";".join(features), note="")
                try:
                    model, score = fit_frozen(model_name, Xsrc_s, src_t, src_e, Xch_s, rng)
                    row["cindex"] = float(concordance_index_censored(
                        ch_e.astype(bool), ch_t, score)[0])
                    for at in HORIZONS:
                        row[f"auc{int(at)}"] = timed_auc(score, surv_src, surv_ch, at)
                        S = survival_prob(model, Xch_s, at * scale)
                        row[f"brier{int(at)}"] = brier_at(surv_src, surv_ch, S, at)
                        row[f"ici{int(at)}"] = ici_at(ch_t, ch_e, S.ravel(), at)
                except Exception as exc:
                    row["note"] = f"failed: {type(exc).__name__}: {exc}"
                    for m in ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]:
                        row[m] = np.nan
                rows.append(row)
                print(row["source"], arm, model_name,
                      "c=", round(row.get("cindex") or np.nan, 3),
                      row["note"][:60], flush=True)

    # CSL exclusion record for the audit trail
    rows.append(dict(source="CSL", arm="generic", model="-", n_source=446,
                     n_source_events=270, n_charls=len(Xch), features="",
                     note="excluded: age is a centered deviation; raw age unavailable"))

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "external_charls_frozen.csv")
    out.to_csv(path, index=False)
    print("saved", path, "rows=", len(out))


if __name__ == "__main__":
    main()
