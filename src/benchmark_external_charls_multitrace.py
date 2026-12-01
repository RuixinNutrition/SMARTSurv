"""Frozen external validation across CHARLS landmark waves (arm B).

Reuses the frozen source models, source-side median imputation and source-side
standardization from ``benchmark_external_charls.py``, and scores each CHARLS
landmark wave (2011, 2013, 2015, 2018) from the person-wave table built by
``build_charls_multitrace.py``. No fitting, imputation or scaling is done on
CHARLS. Tabular models only; sequence models still require a trajectory adapter
and are not evaluated in this arm.

Output: ``results/external_charls_multitrace.csv`` (source x arm x model x wave).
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
from smartsurv.metrics import survival_from_arrays, timed_auc, brier_at, ici_at

import benchmark_external_charls as ex

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "smartsurv", "data")
WAVES = [1, 2, 3, 4]


def wave_matrix(wave_df, features):
    """CHARLS shared-feature matrix for one landmark wave (no fitting on target)."""
    cols = {}
    if "age" in features:
        cols["age"] = pd.to_numeric(wave_df["age"], errors="coerce")
    if "sex_male" in features:
        cols["sex_male"] = pd.to_numeric(wave_df["gender"], errors="coerce")
    for bio, ch_col in ex.MAPPED_BIO.items():
        if bio in features:
            cols[bio] = np.log1p(pd.to_numeric(wave_df[ch_col], errors="coerce").clip(lower=0))
    X = pd.DataFrame(cols)
    t = pd.to_numeric(wave_df["surv_time"], errors="coerce").to_numpy(float)
    e = pd.to_numeric(wave_df["surv_event"], errors="coerce").to_numpy(float)
    return X, t, e


def main():
    rng = np.random.default_rng(config.SEED)
    multitrace = pd.read_csv(os.path.join(DATA_DIR, "data_charls_multitrace.csv"),
                             dtype={"id": str})

    rows = []
    for key, arms in ex.ARMS.items():
        data = load_cohort(key)
        for arm, features in arms.items():
            Xsrc, src_t, src_e = ex.source_matrix(key, data, features)
            median = Xsrc.median(numeric_only=True)
            Xsrc_i = Xsrc.fillna(median).astype(float)
            scaler = StandardScaler().fit(Xsrc_i)
            Xsrc_s = pd.DataFrame(scaler.transform(Xsrc_i), columns=features)
            surv_src = survival_from_arrays(src_t, src_e)

            # per-wave target matrices
            wave_mat = {}
            for w in WAVES:
                wd = multitrace[multitrace.landmark_wave == w].reset_index(drop=True)
                Xch, ch_t, ch_e = wave_matrix(wd, features)
                Xch_i = Xch.fillna(median).astype(float)
                Xch_s = pd.DataFrame(scaler.transform(Xch_i), columns=features)
                wave_mat[w] = (Xch_s, ch_t, ch_e)

            for model_name in ex.MODELS:
                try:
                    model, _ = ex.fit_frozen(model_name, Xsrc_s, src_t, src_e,
                                              wave_mat[1][0], rng)
                except Exception as exc:
                    for w in WAVES:
                        rows.append(dict(source=key, arm=arm, model=model_name,
                                         landmark_wave=w, features=";".join(features),
                                         note=f"source fit failed: {type(exc).__name__}: {exc}",
                                         cindex=np.nan, auc3=np.nan, auc5=np.nan,
                                         brier3=np.nan, brier5=np.nan, ici3=np.nan, ici5=np.nan))
                    continue

                for w in WAVES:
                    Xch_s, ch_t, ch_e = wave_mat[w]
                    note = ""
                    row = dict(source=key, arm=arm, model=model_name, landmark_wave=w,
                               n_charls=len(Xch_s), features=";".join(features), note=note)
                    try:
                        score = np.asarray(model.risk(Xch_s), dtype=float).ravel()
                        score = np.clip(score, -1e30, 1e30)
                        row["cindex"] = float(concordance_index_censored(
                            ch_e.astype(bool), ch_t, score)[0])
                        surv_ch = survival_from_arrays(ch_t, ch_e)
                        scale = ex.TIME_SCALE[key]
                        for at in ex.HORIZONS:
                            col = int(at)
                            if float(np.nanmax(ch_t)) < at:
                                row[f"auc{col}"] = np.nan
                                row[f"brier{col}"] = np.nan
                                row[f"ici{col}"] = np.nan
                                note = "follow-up shorter than horizon"
                                continue
                            row[f"auc{col}"] = timed_auc(score, surv_src, surv_ch, at)
                            S = ex.survival_prob(model, Xch_s, at * scale)
                            row[f"brier{col}"] = ex.brier_at(surv_src, surv_ch, S, at)
                            row[f"ici{col}"] = ex.ici_at(ch_t, ch_e, S.ravel(), at)
                    except Exception as exc:
                        row["note"] = f"scoring failed: {type(exc).__name__}: {exc}"
                        for m in ["cindex", "auc3", "auc5", "brier3", "brier5", "ici3", "ici5"]:
                            row[m] = np.nan
                    rows.append(row)
                    print(key, arm, model_name, f"w{w}",
                          "c=", round(row.get("cindex") or np.nan, 3), row["note"][:50],
                          flush=True)

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "external_charls_multitrace.csv")
    out.to_csv(path, index=False)
    print("saved", path, "rows=", len(out))


if __name__ == "__main__":
    main()
