"""Build the CHARLS external-replication cohort for SMARTSurv.

Sources (official CHARLS releases, registered access required):
  * H_CHARLS_D_Data.dta      harmonized D wide table, Wave 1-4 status + standardized vars
                              (official licensed download)
  * H_CHARLS_EOL_a.dta       harmonized Wave 2 exit interview / death record (official)
  * H_CHARLS_LH_a.dta        harmonized life-history table (reference only; not in the 59
                              predictor set)
  * CHARLS.csv               predictor long table, Waves 1-5
  * w2015/Sample_Infor.dta   Wave 3 sample roster (death flag, no date)
  * w2018/Sample_Infor.dta   Wave 4 sample roster (death flag, no date)
  * Sample_Infor.dta         Wave 5 sample roster (alive / death flag)
  * Exit_Module.dta          Wave 5 exit module (death date)
  * Blood.dta                Wave 3 (2015) venous blood
  * Blood_.dta               Wave 1 (2011) venous blood

Protocol decisions (locked with the project owner):
  * code 9 (vital status unknown) excluded from the primary analysis;
  * event time: interval midpoint approximation over the full cohort; dated subset kept
    as an audit flag for sensitivity analysis;
  * baseline blood biomarkers included in the feature set;
  * cohort framed as an external replication of a small/medium-cohort, missingness-heavy
    benchmark; CHARLS is NOT repositioned as a large-cohort benchmark.

Outputs:
  smartsurv/data/data_charls_id.csv   one row per eligible person (idf)
  smartsurv/data/data_charls.csv      person-wave long table (single baseline row each)
  results/charls_cohort_audit.csv     inclusion / endpoint audit counts
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ATT = Path(os.environ.get("CHARLS_DATA_DIR", "external/charls_data"))
RUN = Path(os.environ.get("CHARLS_WAVES_DIR", "external/charls_waves"))
OFF = Path(os.environ.get("CHARLS_OFFICIAL_DIR", "external/charls_official"))

# ---------------------------------------------------------------------------
# key normalization
# ---------------------------------------------------------------------------
def key12(s):
    """Normalize an individual ID to the 12-digit harmonized form."""
    out = []
    for v in s.astype(str).str.strip():
        if len(v) == 12:
            out.append(v)
        elif len(v) == 11:  # 2011 blood: 2-digit person serial, pad after 9 chars
            out.append(v[:9] + "0" + v[9:])
        else:
            out.append(v.zfill(12))
    return pd.Series(out, index=s.index)


def _decimal(year, month):
    year = pd.to_numeric(year, errors="coerce")
    month = pd.to_numeric(month, errors="coerce")
    return year + (month - 0.5) / 12.0


# ---------------------------------------------------------------------------
# load sources
# ---------------------------------------------------------------------------
def load_sources():
    d = pd.read_stata(OFF / "H_CHARLS_D_Data.dta")
    d["key"] = key12(d.ID)

    c = pd.read_csv(ATT / "CHARLS.csv", keep_default_na=False, na_values=["NA", ""],
                     dtype={"ID": str})
    c["key"] = key12(c.ID)

    # Official harmonized Wave 2 exit table; map death year/month onto the legacy
    # exb001_1 / exb001_2 names used by the endpoint builder.
    ex2 = pd.read_stata(OFF / "H_CHARLS_EOL_a.dta")
    ex2 = ex2.rename(columns={"raxyear": "exb001_1", "raxmonth": "exb001_2"})
    ex2["key"] = key12(ex2.ID)

    s15 = pd.read_stata(RUN / "w2015" / "Sample_Infor.dta")
    s15["key"] = key12(s15.ID)

    s18 = pd.read_stata(RUN / "w2018" / "Sample_Infor.dta")
    s18["key"] = key12(s18.ID)

    s5 = pd.read_stata(ATT / "Sample_Infor.dta")
    s5["key"] = key12(s5.ID)

    ex5 = pd.read_stata(ATT / "Exit_Module.dta")
    ex5["key"] = key12(ex5.ID)

    blood11 = pd.read_stata(str(ATT / "Blood_.dta")) if (ATT / "Blood_.dta").exists() \
        else pd.read_stata(RUN / "Blood_2011.dta")
    blood11["key"] = key12(blood11.ID)

    blood15 = pd.read_stata(ATT / "Blood.dta")
    blood15["key"] = key12(blood15.ID)

    return dict(D=d, CSV=c, EX2=ex2, S15=s15, S18=s18, S5=s5, EX5=ex5,
                B11=blood11, B15=blood15)


# ---------------------------------------------------------------------------
# endpoint construction
# ---------------------------------------------------------------------------
def build_endpoint(src, retain_code9=False):
    """Construct the all-cause death endpoint.

    retain_code9: False (primary) drops respondents whose vital status is
    unknown in every roster wave; True keeps them as right-censored at the last
    observed contact wave (sensitivity analysis #131).
    """
    d, c = src["D"], src["CSV"]

    # per-wave alive / died / unknown status from harmonized D
    diedD, unkD, alive = set(), set(), {w: set() for w in range(1, 5)}
    for w in range(1, 5):
        s = d[f"r{w}iwstat"].astype(str)
        diedD |= set(d[s.str.startswith(("5.", "6."))].key)
        unkD |= set(d[s.str.startswith("9.")].key)
        alive[w] = set(d[s.str.startswith(("1.", "4."))].key)

    # death flags by follow-up wave
    d2 = set(src["EX2"].key)
    d3 = set(src["S15"][src["S15"].died.astype(str).str.startswith("1")].key)
    d4 = set(src["S18"][src["S18"].died.astype(str).str.startswith("1")].key)
    d5 = set(src["S5"][src["S5"].died.astype(str).str.startswith("1")].key)
    alive5 = set(src["S5"][src["S5"].died.astype(str).str.startswith("0")].key)

    # earliest D-reported death wave (supplement for records absent from rosters)
    diedD_wave = {}
    for w in range(1, 5):
        ss = d[f"r{w}iwstat"].astype(str)
        for k in d[ss.str.startswith(("5.", "6."))].key:
            diedD_wave.setdefault(k, w)

    # dated death records
    ex2 = src["EX2"].set_index("key")
    ex5 = src["EX5"].set_index("key")
    dated = {}
    for k, row in ex2.iterrows():
        if pd.notna(row.get("exb001_1")):
            dated[k] = (row["exb001_1"], row.get("exb001_2"))
    for k, row in ex5.iterrows():
        if pd.notna(row.get("exb001_1")):
            dated[k] = (row["exb001_1"], row.get("exb001_2"))

    # contact decimal date per wave (from CSV interview year/month)
    contact = {}
    for w in range(1, 6):
        cw = c[c.wave == w]
        contact[w] = dict(zip(cw.key, _decimal(cw.iwy, cw.iwm)))

    # roster interview dates fill gaps for non-responders recorded in later rosters
    for w, roster in [(3, src["S15"]), (4, src["S18"]), (5, src["S5"])]:
        for k, y, m in zip(roster.key, roster.iyear, roster.imonth):
            contact[w].setdefault(k, _decimal(pd.Series([y]), pd.Series([m])).iloc[0])

    # fixed wave reference date (median contact) used when no personal date exists
    ref = {w: float(np.nanmedian(list(contact[w].values()))) for w in range(1, 6)}

    base = d[d.r1iwstat.astype(str).str.startswith("1.")].copy()
    base["age"] = pd.to_numeric(base.r1agey, errors="coerce")
    c1 = c[c.wave == 1].set_index("key")
    base["age"] = base.age.fillna(base.key.map(pd.to_numeric(c1.age, errors="coerce")))

    rows = []
    audit = {"baseline_respondents": len(base)}
    base = base[base.age.notna() & (base.age >= 45)].copy()
    audit["age_ge45"] = len(base)

    death_union = d2 | d3 | d4 | d5 | diedD_wave.keys()
    # code 9 removed only when no death record exists in any roster/exit source;
    # a roster death overrides a transient "dk" non-response in an earlier wave.
    unknown_only = unkD - death_union
    audit["code9_overridden_by_death"] = len(unkD & death_union)
    if retain_code9:
        audit["code9_retained_as_censored"] = len(base[base.key.isin(unknown_only)])
    else:
        base = base[~base.key.isin(unknown_only)].copy()
    audit["after_code9_exclusion"] = len(base)

    for _, row in base.iterrows():
        k = row.key
        is_code9 = k in unknown_only
        death_wave = next((w for w, ds in [(2, d2), (3, d3), (4, d4), (5, d5)] if k in ds), 0)
        if death_wave == 0 and k in diedD_wave:
            death_wave = diedD_wave[k]
        event = death_wave > 0
        last_alive = max([w for w in range(1, 5) if k in alive[w]], default=1)

        c1t = contact[1].get(k, ref[1])
        if event:
            left = contact[last_alive].get(k, ref[last_alive])
            right = contact[death_wave].get(k, ref[death_wave])
            if k in dated:
                y, m = dated[k]
                m = 1.0 if pd.isna(m) else m
                death_t = _decimal(pd.Series([y]), pd.Series([m])).iloc[0]
                surv = death_t - c1t
                dated_flag = 1
            else:
                surv = ((left + right) / 2.0) - c1t
                dated_flag = 0
        else:
            censor_wave = last_alive if is_code9 else (5 if k in alive5 else last_alive)
            left = right = contact[censor_wave].get(k, ref[censor_wave])
            surv = right - c1t
            dated_flag = 0
            last_alive = censor_wave

        if pd.isna(surv) or surv < 1 / 12:  # guard against pre-baseline deaths
            audit.setdefault("clamped_to_1mo", 0)
            audit["clamped_to_1mo"] += 1
            surv = 1 / 12

        rows.append(dict(
            id=k, surv_time=round(float(surv), 4), surv_event=int(event),
            time_left=round(float(left - c1t), 4), time_right=round(float(right - c1t), 4),
            date_available=dated_flag,
            death_source=(f"w{death_wave}" if event else
                          ("code9_censored" if is_code9 else "censored")),
            last_alive_wave=last_alive,
            code9_unknown=int(is_code9),
        ))

    idf = pd.DataFrame(rows)
    audit["final_n"] = len(idf)
    audit["events"] = int(idf.surv_event.sum())
    audit["censored"] = int((1 - idf.surv_event).sum())
    audit["dated_events"] = int(idf.date_available.sum())
    for w in [2, 3, 4, 5]:
        audit[f"events_w{w}"] = int((idf.death_source == f"w{w}").sum())
    return idf, audit


# ---------------------------------------------------------------------------
# baseline feature extraction
# ---------------------------------------------------------------------------
# 2011 blood original-name -> harmonized bl_* name
B11_MAP = {
    "qc1_vb002": "bl_wbc", "qc1_vb006": "bl_mcv", "qc1_vb009": "bl_plt",
    "newbun": "bl_bun", "newglu": "bl_glu", "newcrea": "bl_crea",
    "newcho": "bl_cho", "newtg": "bl_tg", "newhdl": "bl_hdl",
    "newldl": "bl_ldl", "newcrp": "bl_crp", "newhba1c": "bl_hbalc",
    "newua": "bl_ua", "qc1_vb005": "bl_hct", "qc1_vb004": "bl_hgb",
    "cystatinc": "bl_cysc", "qc1_va003": "bl_fasting",
}

BASELINE = ["age", "gender", "edu", "marry", "rural"]
DISEASE = ["hibpe", "diabe", "hearte", "stroke", "cancre", "lunge", "livere",
           "kidneye", "psyche", "arthre", "dyslipe", "memrye", "asthmae", "digeste"]
FUNCTION = ["adlab_c", "iadl", "cesd10", "total_cognition", "satlife", "disability"]
BEHAVIOR = ["smokev", "drinkev", "vgact_c", "mdact_c", "ltact_c", "exercise"]
PHYSICAL = ["systo", "diasto", "pulse", "bmi", "mheight", "mweight", "mwaist",
            "rgrip", "lgrip", "wspeed", "puff"]
BLOOD = ["bl_glu", "bl_hbalc", "bl_crea", "bl_bun", "bl_cho", "bl_tg", "bl_hdl",
         "bl_ldl", "bl_crp", "bl_ua", "bl_hgb", "bl_hct", "bl_mcv", "bl_plt",
         "bl_wbc", "bl_cysc", "bl_fasting"]
FEATURES = BASELINE + DISEASE + FUNCTION + BEHAVIOR + PHYSICAL + BLOOD


def attach_features(src, idf):
    c1 = src["CSV"][src["CSV"].wave == 1].set_index("key")
    for col in BASELINE + DISEASE + FUNCTION + BEHAVIOR + PHYSICAL:
        if col in c1.columns:
            idf[col] = idf.id.map(pd.to_numeric(c1[col], errors="coerce"))

    b11 = src["B11"].rename(columns=B11_MAP).set_index("key")
    for col in BLOOD:
        if col in b11.columns:
            idf[col] = idf.id.map(pd.to_numeric(b11[col], errors="coerce"))

    # numeric coercion for disease dummies already 0/1 in the long table
    return idf


def main():
    src = load_sources()
    idf, audit = build_endpoint(src)
    idf = attach_features(src, idf)

    data_dir = REPO_ROOT / "smartsurv" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    idf.to_csv(data_dir / "data_charls_id.csv", index=False)

    # long table: single baseline row per person (protocol-compatible)
    long = idf.copy()
    long["year"] = 0.0
    long.to_csv(data_dir / "data_charls.csv", index=False)

    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": k, "value": v} for k, v in audit.items()]).to_csv(
        res_dir / "charls_cohort_audit.csv", index=False)

    print("CHARLS cohort audit")
    for k, v in audit.items():
        print(f"  {k:24s} {v}")
    print(f"\nfeatures: {len(FEATURES)} | present in idf: "
          f"{sum(c in idf.columns for c in FEATURES)}")
    print(f"wrote {data_dir / 'data_charls_id.csv'}")


if __name__ == "__main__":
    main()
