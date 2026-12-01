"""Cohort adapters.

Each loader returns a plain dict with the landmark/sequence protocol expectations:
``long`` (person-period table), ``idf`` (one row per id), ``id_col``, ``biomarkers``,
``baseline``, ``time_var``, ``surv_time``, ``surv_event``, ``landmarks``, ``horizon``.

Local CSVs are read first; the SurvSet fallback mirrors the original archived scripts.
"""
import os
import numpy as np
import pandas as pd

from . import config


def _read_csv(fname):
    return pd.read_csv(config.locate(fname))


def load_pbc2():
    long = _read_csv("data_pbc2.csv"); long["id"] = long["id"].astype(int)
    idf = _read_csv("data_pbc2_id.csv"); idf["id"] = idf["id"].astype(int)
    biomarkers = ["serBilir", "serChol", "albumin", "alkaline", "SGOT", "platelets", "prothrombin"]
    baseline = ["age", "sex", "drug"]
    for c in biomarkers:
        v = pd.to_numeric(long[c], errors="coerce")
        long[c] = np.log1p(v.fillna(v.mean()))
    return dict(long=long, idf=idf, id_col="id", biomarkers=biomarkers, baseline=baseline,
                time_var="year", surv_time="years", surv_event="status2",
                landmarks=[0.0, 1.0, 2.0], horizon=2.0)


def load_aids():
    long = _read_csv("data_aids.csv"); long["patient"] = long["patient"].astype(int)
    idf = _read_csv("data_aids_id.csv"); idf["patient"] = idf["patient"].astype(int)
    biomarkers = ["CD4"]
    baseline = ["gender", "drug", "prevOI", "AZT"]
    return dict(long=long, idf=idf, id_col="patient", biomarkers=biomarkers, baseline=baseline,
                time_var="obstime", surv_time="Time", surv_event="death",
                landmarks=[6.0, 12.0], horizon=12.0)


def load_heartvalve():
    long = _read_csv("data_heartvalve.csv"); long["num"] = long["num"].astype(int)
    idf = long.groupby("num").first().reset_index()
    biomarkers = ["log.lvmi"]
    baseline = ["age", "sex", "grad", "ef", "bsa", "lvh", "hs"]
    return dict(long=long, idf=idf, id_col="num", biomarkers=biomarkers, baseline=baseline,
                time_var="time", surv_time="fuyrs", surv_event="status",
                landmarks=[1.0, 2.0, 3.0], horizon=2.0)


def _from_survset(name):
    from SurvSet.data import SurvLoader
    return SurvLoader().load_dataset(ds_name=name)["df"].rename(columns={"pid": "id"})


def load_csl():
    """Cambridge cirrhosis cohort (446 patients, 270 events; time in years)."""
    try:
        d = _read_csv("data_csl.csv").rename(columns={"pid": "id"})
    except FileNotFoundError:
        d = _from_survset("csl")
    idf = d.groupby("id").agg(surv_time=("time2", "max"), surv_event=("event", "max")).reset_index()
    first = d.sort_values(["id", "time"]).groupby("id").first().reset_index()
    idf["age"] = first["num_age"]; idf["sex"] = first["fac_sex"]
    idf["treat"] = first["fac_treat"]; idf["prot_base"] = first["num_prot_base"]
    long = d[["id", "time", "num_prot"]].rename(columns={"time": "year", "num_prot": "prot"})
    return dict(long=long, idf=idf, id_col="id", biomarkers=["prot"],
                baseline=["age", "sex", "treat", "prot_base"], time_var="year",
                surv_time="surv_time", surv_event="surv_event",
                landmarks=[0.0, 1.0, 2.0], horizon=2.0)


def load_epileptic():
    """Epilepsy cohort (605 patients, 221 events; time in days)."""
    try:
        d = _read_csv("data_epileptic.csv").rename(columns={"pid": "id"})
    except FileNotFoundError:
        d = _from_survset("epileptic")
    idf = d.groupby("id").agg(surv_time=("time2", "max"), surv_event=("event", "max")).reset_index()
    first = d.sort_values(["id", "time"]).groupby("id").first().reset_index()
    idf["age"] = first["num_age"]; idf["gender"] = first["fac_gender"]
    idf["treat"] = first["fac_treat"]; idf["learn_dis"] = first["fac_learn_dis"]
    long = d[["id", "time", "num_dose"]].rename(columns={"time": "day", "num_dose": "dose"})
    return dict(long=long, idf=idf, id_col="id", biomarkers=["dose"],
                baseline=["age", "gender", "treat", "learn_dis"], time_var="day",
                surv_time="surv_time", surv_event="surv_event",
                landmarks=[0.0, 365.0, 730.0], horizon=365.0)


CHARLS_BIOMARKERS = ["bl_glu", "bl_hbalc", "bl_crea", "bl_bun", "bl_cho", "bl_tg",
                      "bl_hdl", "bl_ldl", "bl_crp", "bl_ua", "bl_hgb", "bl_hct",
                      "bl_mcv", "bl_plt", "bl_wbc", "bl_cysc"]

CHARLS_BASELINE = ["age", "gender", "edu", "marry", "rural",
                   "hibpe", "diabe", "hearte", "stroke", "cancre", "lunge", "livere",
                   "kidneye", "psyche", "arthre", "dyslipe", "memrye", "asthmae", "digeste",
                   "adlab_c", "iadl", "cesd10", "total_cognition", "satlife", "disability",
                   "smokev", "drinkev", "vgact_c", "mdact_c", "ltact_c", "exercise",
                   "systo", "diasto", "pulse", "bmi", "mheight", "mweight", "mwaist",
                   "rgrip", "lgrip", "wspeed", "puff", "bl_fasting"]


def load_charls():
    """CHARLS external replication cohort (small/medium, high missingness).

    Built by ``src/build_charls_cohort.py`` from the official CHARLS releases.
    Code-9 unknown vital status excluded from the primary analysis; interval-midpoint
    event times over the full cohort; dated subset flagged for sensitivity analysis.
    """
    long = _read_csv("data_charls.csv"); long["id"] = long["id"].astype(str)
    idf = _read_csv("data_charls_id.csv"); idf["id"] = idf["id"].astype(str)
    return dict(long=long, idf=idf, id_col="id", biomarkers=CHARLS_BIOMARKERS,
                baseline=CHARLS_BASELINE, time_var="year",
                surv_time="surv_time", surv_event="surv_event",
                landmarks=[0.0], horizon=3.0)


LOADERS = {
    "PBC2": load_pbc2,
    "AIDS": load_aids,
    "HEART": load_heartvalve,
    "CSL": load_csl,
    "EPI": load_epileptic,
    "CHARLS": load_charls,
}


def load_cohort(key):
    return LOADERS[key]()
