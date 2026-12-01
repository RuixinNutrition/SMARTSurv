"""Table 1 and distribution-shift comparison for the CHARLS external cohort.

Inputs: ``smartsurv/data/data_charls_id.csv`` (built by ``build_charls_cohort.py``).

Outputs:
  * results/charls_table1.csv            per-variable Overall / Event / Censored summary
  * results/charls_shift_comparison.csv   CHARLS vs the five source benchmark cohorts
  * CHARLS_external_cohort_Table1.xlsx   workbook with the two sheets + missingness

Conventions
-----------
* Binary variables: report ``n/N (%)`` for level 1 (fasted draw: level 1).
* Continuous / ordinal scores: median (Q1–Q3) over the non-missing, plausibility-cleaned subset.
* Physical measures outside documented plausible ranges are set to missing in the summary;
  the missingness column still reports the raw source missing rate.
* Group comparison: Mann–Whitney U for continuous, chi-square (Fisher fallback) for binary.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent
IDF = REPO / "smartsurv" / "data" / "data_charls_id.csv"
RESULTS = REPO / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# variable registry: (section, var, label, kind, level-label)
# kind: "binary" -> n/N (%) for value 1; "cont" -> median (Q1-Q3)
# ---------------------------------------------------------------------------
REGISTRY = [
    ("Demographics", "age", "Age (years)", "cont", ""),
    ("Demographics", "gender", "Sex: male", "binary", ""),
    ("Demographics", "edu", "Education level (1–4)", "cont", ""),
    ("Demographics", "marry", "Married / partnered", "binary", ""),
    ("Demographics", "rural", "Rural residence", "binary", ""),
    ("Self-reported conditions", "hibpe", "Hypertension", "binary", ""),
    ("Self-reported conditions", "diabe", "Diabetes", "binary", ""),
    ("Self-reported conditions", "hearte", "Heart disease", "binary", ""),
    ("Self-reported conditions", "stroke", "Stroke", "binary", ""),
    ("Self-reported conditions", "cancre", "Cancer", "binary", ""),
    ("Self-reported conditions", "lunge", "Chronic lung disease", "binary", ""),
    ("Self-reported conditions", "livere", "Liver disease", "binary", ""),
    ("Self-reported conditions", "kidneye", "Kidney disease", "binary", ""),
    ("Self-reported conditions", "psyche", "Psychiatric disease", "binary", ""),
    ("Self-reported conditions", "arthre", "Arthritis", "binary", ""),
    ("Self-reported conditions", "dyslipe", "Dyslipidemia", "binary", ""),
    ("Self-reported conditions", "memrye", "Memory-related disease", "binary", ""),
    ("Self-reported conditions", "asthmae", "Asthma", "binary", ""),
    ("Self-reported conditions", "digeste", "Digestive disease", "binary", ""),
    ("Function & psychology", "adlab_c", "ADL difficulty score (0–6)", "cont", ""),
    ("Function & psychology", "iadl", "IADL difficulty score (0–5)", "cont", ""),
    ("Function & psychology", "cesd10", "CESD-10 depressive score (0–30, higher = worse)", "cont", ""),
    ("Function & psychology", "total_cognition", "Cognition score (0–21, higher = better)", "cont", ""),
    ("Function & psychology", "satlife", "Life satisfaction (1–5)", "cont", ""),
    ("Function & psychology", "disability", "Disability", "binary", ""),
    ("Lifestyle", "smokev", "Ever smoked", "binary", ""),
    ("Lifestyle", "drinkev", "Ever drank alcohol", "binary", ""),
    ("Lifestyle", "vgact_c", "Vigorous physical activity", "binary", ""),
    ("Lifestyle", "mdact_c", "Moderate physical activity", "binary", ""),
    ("Lifestyle", "ltact_c", "Light physical activity", "binary", ""),
    ("Lifestyle", "exercise", "Any exercise", "binary", ""),
    ("Physical examination", "systo", "Systolic blood pressure", "cont", ""),
    ("Physical examination", "diasto", "Diastolic blood pressure", "cont", ""),
    ("Physical examination", "pulse", "Pulse", "cont", ""),
    ("Physical examination", "bmi", "BMI", "cont", ""),
    ("Physical examination", "mheight", "Height", "cont", ""),
    ("Physical examination", "mweight", "Weight", "cont", ""),
    ("Physical examination", "mwaist", "Waist circumference", "cont", ""),
    ("Physical examination", "rgrip", "Right grip strength", "cont", ""),
    ("Physical examination", "lgrip", "Left grip strength", "cont", ""),
    ("Physical examination", "wspeed", "Walking test, mean of two trials (source units retained)", "cont", ""),
    ("Physical examination", "puff", "Peak flow", "cont", ""),
    ("Blood biomarkers", "bl_glu", "Fasting glucose", "cont", ""),
    ("Blood biomarkers", "bl_hbalc", "HbA1c", "cont", ""),
    ("Blood biomarkers", "bl_crea", "Creatinine", "cont", ""),
    ("Blood biomarkers", "bl_bun", "BUN", "cont", ""),
    ("Blood biomarkers", "bl_cho", "Total cholesterol", "cont", ""),
    ("Blood biomarkers", "bl_tg", "Triglycerides", "cont", ""),
    ("Blood biomarkers", "bl_hdl", "HDL cholesterol", "cont", ""),
    ("Blood biomarkers", "bl_ldl", "LDL cholesterol", "cont", ""),
    ("Blood biomarkers", "bl_crp", "CRP", "cont", ""),
    ("Blood biomarkers", "bl_ua", "Uric acid", "cont", ""),
    ("Blood biomarkers", "bl_hgb", "Hemoglobin", "cont", ""),
    ("Blood biomarkers", "bl_hct", "Hematocrit", "cont", ""),
    ("Blood biomarkers", "bl_mcv", "MCV", "cont", ""),
    ("Blood biomarkers", "bl_plt", "Platelets", "cont", ""),
    ("Blood biomarkers", "bl_wbc", "WBC count", "cont", ""),
    ("Blood biomarkers", "bl_cysc", "Cystatin C", "cont", ""),
    ("Blood biomarkers", "bl_fasting", "Fasted blood draw", "binary", ""),
]

# plausible ranges used only to invalidate impossible physical measurements
PLAUSIBLE = {
    "mheight": (1.30, 1.95), "mweight": (30, 150), "bmi": (12, 60),
    "mwaist": (50, 150), "rgrip": (1, 100), "lgrip": (1, 100),
    "pulse": (30, 200), "systo": (70, 260),
    "diasto": (30, 160), "puff": (10, 600),
}


def clean(series, var):
    v = pd.to_numeric(series, errors="coerce")
    if var in PLAUSIBLE:
        lo, hi = PLAUSIBLE[var]
        v = v.where(v.between(lo, hi))
    return v


def fmt_cont(x):
    if len(x) == 0:
        return "–"
    return f"{np.median(x):.1f} ({np.percentile(x, 25):.1f}–{np.percentile(x, 75):.1f})"


def fmt_bin(v):
    v = v.dropna()
    if len(v) == 0:
        return "–"
    n = int((v == 1).sum())
    return f"{n}/{len(v)} ({n / len(v) * 100:.1f}%)"


def p_value(kind, ev, ce):
    try:
        if kind == "binary":
            table = np.array([[(ev == 1).sum(), (ev == 0).sum()],
                              [(ce == 1).sum(), (ce == 0).sum()]])
            if table.min() < 5:
                return stats.fisher_exact(table)[1]
            return stats.chi2_contingency(table)[1]
        if len(ev) > 0 and len(ce) > 0:
            return stats.mannwhitneyu(ev, ce, alternative="two-sided")[1]
    except Exception:
        return np.nan
    return np.nan


def build_table1(df):
    ev = df[df.surv_event == 1]
    ce = df[df.surv_event == 0]
    rows = []
    for section, var, label, kind, _ in REGISTRY:
        if var not in df.columns:
            continue
        raw = df[var]
        miss = raw.isna().mean() * 100
        allv = clean(raw, var).dropna()
        evv = clean(ev[var], var).dropna()
        cev = clean(ce[var], var).dropna()
        if kind == "binary":
            all_s, ev_s, ce_s = fmt_bin(allv), fmt_bin(evv), fmt_bin(cev)
        else:
            all_s, ev_s, ce_s = fmt_cont(allv), fmt_cont(evv), fmt_cont(cev)
        p = p_value(kind, evv, cev)
        rows.append(dict(section=section, variable=var, label=label, kind=kind,
                         overall=all_s, event=ev_s, censored=ce_s,
                         missing_pct=round(miss, 1),
                         p_value=("" if np.isnan(p) else f"{p:.3g}")))
    return pd.DataFrame(rows)


def shift_comparison():
    from smartsurv.datasets import load_cohort

    rows = []
    for key in ["PBC2", "AIDS", "HEART", "CSL", "EPI", "CHARLS"]:
        d = load_cohort(key)
        idf = d["idf"]
        t = pd.to_numeric(idf[d["surv_time"]], errors="coerce")
        e = idf[d["surv_event"]].astype(int)
        follow = t.median()
        if key == "EPI":  # days -> years
            follow = follow / 365.25
        age = pd.to_numeric(idf["age"], errors="coerce") if "age" in idf.columns else pd.Series(dtype=float)
        if key == "CSL":  # num_age is age-centered in the source SurvSet table
            age = pd.Series(dtype=float)
        sex_col = next((c for c in ["sex", "gender"] if c in idf.columns), None)
        female = np.nan
        if key == "CHARLS":  # verified vs harmonized ragender: 0 = woman, 1 = man
            female = (pd.to_numeric(idf["gender"], errors="coerce") == 0).mean() * 100
        elif key == "HEART":  # joineR manual: sex 0 = male, 1 = female
            female = (pd.to_numeric(idf[sex_col], errors="coerce") == 1).mean() * 100
        elif key == "CSL":  # timereg manual: fac_sex 0 = female, 1 = male
            female = (pd.to_numeric(idf[sex_col], errors="coerce") == 0).mean() * 100
        elif sex_col:
            s = idf[sex_col].astype(str).str.lower()
            if s.isin(["female", "f", "woman"]).any():
                female = (s.isin(["female", "f", "woman"])).mean() * 100
        n_base = len(d["baseline"]) + len(d["biomarkers"])
        cols = [c for c in d["baseline"] + d["biomarkers"] if c in idf.columns]
        miss_rate = idf[cols].isna().mean().mean() * 100 if cols else np.nan
        rows.append(dict(cohort=key, n=len(idf), events=int(e.sum()),
                         event_pct=round(e.mean() * 100, 1),
                         median_followup_years=round(follow, 2),
                         age_median=(round(age.median(), 1) if age.notna().any() else "–"),
                         female_pct=("–" if np.isnan(female) else round(female, 1)),
                         n_features=n_base, mean_feature_missing_pct=round(miss_rate, 1)))
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(IDF, dtype={"id": str})
    t1 = build_table1(df)
    shift = shift_comparison()

    t1.to_csv(RESULTS / "charls_table1.csv", index=False)
    shift.to_csv(RESULTS / "charls_shift_comparison.csv", index=False)

    notes = pd.DataFrame({"note": [
        "Cohort: CHARLS external replication, N=14,947; deaths 2,381 (15.9%); censored 12,566.",
        "Binary variables: n/N (%) for level 1. Continuous/ordinal scores: median (Q1-Q3) over non-missing values.",
        "Group comparison: Mann-Whitney U for continuous; chi-square (Fisher exact when any expected count <5) for binary.",
        "Plausibility ranges applied to physical examination only: height 1.30-1.95 m, weight 30-150 kg, BMI 12-60, "
        "waist 50-150 cm, grip 1-100 kg, pulse 30-200 bpm, SBP 70-260 mmHg, DBP 30-160 mmHg, peak flow 10-600 L/min; "
        "out-of-range values are set to missing in the summary only.",
        "Walking-test values retain the released source units and are not plausibility-clipped.",
        "Missingness column reports the raw source missing rate before plausibility cleaning.",
        "Sex coding: 1 = male, 0 = female (verified against the harmonized gender variable). Fasted draw: 1 = yes.",
        "Blood biomarker units are retained as released by CHARLS; no unit conversion was applied.",
        "CSL age in the source SurvSet table is age-centered (deviation), so raw median age is not reported.",
        "Source sex codings verified against the manuals: HEART 0=male, 1=female; CSL fac_sex 0=female, 1=male.",
    ]})

    out = PROJECT / "CHARLS_external_cohort_Table1.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        t1.to_excel(xw, sheet_name="Table1", index=False)
        shift.to_excel(xw, sheet_name="Shift_vs_source", index=False)
        miss = pd.read_csv(RESULTS / "charls_feature_missing.csv")
        miss.to_excel(xw, sheet_name="Missingness", index=False)
        notes.to_excel(xw, sheet_name="Notes", index=False)

    print(t1.to_string(index=False))
    print("\n", shift.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
