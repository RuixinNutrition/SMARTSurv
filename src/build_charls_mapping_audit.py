"""Source-cohort -> CHARLS feature mapping audit for frozen external validation.

Two transfer arms (locked design):
  * Generic arm: same-concept demographic covariates only (age, sex), no proxies.
  * Mapped arm: same-concept biomarkers transferred with the SAME source transform.
  * Source-specific treatment / diagnosis / organ-function variables with no CHARLS
    analog are excluded; no imputed proxies are created.

Outputs:
  results/charls_feature_mapping.csv
  CHARLS_feature_mapping_audit.xlsx  (Mapping / FrozenArm / Notes)
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent
RESULTS = REPO / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# status: direct | mapped_transform | conditional | no_analog
ROWS = [
    # PBC2
    ("PBC2", "age", "baseline", "26.3–78.4 years", "age", "direct",
     "Same concept; raw age.", "yes"),
    ("PBC2", "sex", "baseline", "female / male", "gender", "direct",
     "Harmonize labels: source female/male; CHARLS 0=woman, 1=man.", "yes"),
    ("PBC2", "drug", "baseline", "D-penicil / placebo", "–", "no_analog",
     "Trial-specific treatment; CHARLS has no matching intervention.", "no"),
    ("PBC2", "serBilir", "biomarker", "log-scale 0.10–3.74", "–", "no_analog",
     "Serum bilirubin; no CHARLS counterpart.", "no"),
    ("PBC2", "serChol", "biomarker", "log-scale 4.03–7.48", "bl_cho", "mapped_transform",
     "Serum total cholesterol; apply the same log1p transform to CHARLS bl_cho before scoring.", "secondary"),
    ("PBC2", "albumin", "biomarker", "log-scale 0.77–2.20", "–", "no_analog",
     "Serum albumin; no CHARLS counterpart.", "no"),
    ("PBC2", "alkaline", "biomarker", "log-scale 4.30–9.54", "–", "no_analog",
     "Alkaline phosphatase; no CHARLS counterpart.", "no"),
    ("PBC2", "SGOT", "biomarker", "log-scale 1.97–7.10", "–", "no_analog",
     "AST/SGOT; no CHARLS counterpart.", "no"),
    ("PBC2", "platelets", "biomarker", "log-scale 3.71–6.90", "bl_plt", "mapped_transform",
     "Platelet count; apply the same log1p transform to CHARLS bl_plt before scoring.", "secondary"),
    ("PBC2", "prothrombin", "biomarker", "log-scale 2.30–3.61", "–", "no_analog",
     "Prothrombin time; no CHARLS counterpart.", "no"),
    # AIDS
    ("AIDS", "gender", "baseline", "male / female", "gender", "direct",
     "Harmonize labels to CHARLS 0=woman, 1=man.", "yes"),
    ("AIDS", "drug", "baseline", "ddC / ddI", "–", "no_analog",
     "Antiretroviral regimen; no CHARLS counterpart.", "no"),
    ("AIDS", "prevOI", "baseline", "AIDS / noAIDS", "–", "no_analog",
     "Prior opportunistic infection; disease-specific, no CHARLS analog.", "no"),
    ("AIDS", "AZT", "baseline", "intolerance / failure", "–", "no_analog",
     "AZT outcome category; no CHARLS counterpart.", "no"),
    ("AIDS", "CD4", "biomarker", "0–24.12", "–", "no_analog",
     "CD4 count; no CHARLS counterpart.", "no"),
    # HEART
    ("HEART", "age", "baseline", "23.3–89.1 years", "age", "direct",
     "Same concept; raw age.", "yes"),
    ("HEART", "sex", "baseline", "0 = male, 1 = female", "gender", "direct",
     "Verified against the joineR manual: 0=male, 1=female; harmonized to the male indicator.", "yes"),
    ("HEART", "grad", "baseline", "4–100", "–", "no_analog",
     "Valve gradient; cardiac-specific, no CHARLS analog.", "no"),
    ("HEART", "ef", "baseline", "18–100", "–", "no_analog",
     "Ejection fraction; no CHARLS counterpart.", "no"),
    ("HEART", "bsa", "baseline", "1.30–2.75", "–", "no_analog",
     "Body surface area; no CHARLS counterpart.", "no"),
    ("HEART", "lvh", "baseline", "0 / 1", "–", "no_analog",
     "Left ventricular hypertrophy; cardiac-specific, no CHARLS analog.", "no"),
    ("HEART", "hs", "baseline", "Stentless valve / Homograft", "–", "no_analog",
     "Prosthesis type; no CHARLS counterpart.", "no"),
    ("HEART", "log.lvmi", "biomarker", "log-scale 3.56–6.35", "–", "no_analog",
     "Left ventricular mass index; no CHARLS counterpart.", "no"),
    # CSL
    ("CSL", "age", "baseline", "−43.0–20.0 (age-centered)", "age", "no_analog",
     "Source value is an age deviation, not raw age; cannot align to CHARLS age.", "no"),
    ("CSL", "sex", "baseline", "0 = female, 1 = male", "gender", "conditional",
     "Verified against the timereg manual: 0=female, 1=male; excluded because CSL has no transferable raw age.", "no"),
    ("CSL", "treat", "baseline", "0 / 1", "–", "no_analog",
     "Cirrhosis treatment arm; no CHARLS counterpart.", "no"),
    ("CSL", "prot_base", "baseline", "12–134", "–", "no_analog",
     "Baseline protein level; no CHARLS counterpart.", "no"),
    ("CSL", "prot", "biomarker", "6–176", "–", "no_analog",
     "Protein measurement; no CHARLS counterpart.", "no"),
    # EPI
    ("EPI", "age", "baseline", "5.3–83.1 years", "age", "direct",
     "Same concept; raw age.", "yes"),
    ("EPI", "gender", "baseline", "M / F", "gender", "direct",
     "Harmonize labels to CHARLS 0=woman, 1=man.", "yes"),
    ("EPI", "treat", "baseline", "CBZ / LTG", "–", "no_analog",
     "Antiepileptic drug; no CHARLS counterpart.", "no"),
    ("EPI", "learn_dis", "baseline", "No / Yes", "–", "no_analog",
     "Learning disability flag; disease-specific, no CHARLS analog.", "no"),
    ("EPI", "dose", "biomarker", "0–6.75", "–", "no_analog",
     "Medication dose; no CHARLS counterpart.", "no"),
]

MAPPING = pd.DataFrame(ROWS, columns=[
    "cohort", "source_var", "source_role", "source_range", "charls_var",
    "match_status", "mapping_note", "frozen_arm"])

FROZEN_ARM = pd.DataFrame([
    ("PBC2", "generic", "age; gender", "Direct demographics only."),
    ("PBC2", "mapped", "age; gender; bl_cho; bl_plt",
     "serChol->bl_cho and platelets->bl_plt, both with the source log1p transform."),
    ("AIDS", "generic", "gender", "No age variable in the AIDS source table."),
    ("HEART", "generic", "age; gender", "Sex verified (0=male, 1=female); generic arm shares age and sex."),
    ("CSL", "generic", "–", "No raw age (centered deviation); sex coding verified but no transferable common covariate remains."),
    ("EPI", "generic", "age; gender", "Direct demographics only."),
], columns=["cohort", "arm", "transferable_features", "note"])

NOTES = pd.DataFrame({"note": [
    "Generic arm: same-concept demographic covariates only; no proxy features are constructed.",
    "Mapped arm: same-concept biomarkers transferred with the identical source transform (log1p for PBC2).",
    "Treatment, disease-specific diagnosis and organ-function variables without a CHARLS analog are excluded.",
    "Sex codings were verified against the source manuals: HEART 0=male, 1=female; CSL fac_sex 0=female, 1=male. HEART sex enters the generic arm; CSL remains excluded for centered age.",
    "CSL age is an age-centered deviation in the source SurvSet table, not a raw age, and is not transferable.",
    "Preprocessing on transferable features must reuse the source-cohort scaler/imputer fit, not a CHARLS refit.",
]})


def main():
    MAPPING.to_csv(RESULTS / "charls_feature_mapping.csv", index=False)
    out = PROJECT / "CHARLS_feature_mapping_audit.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        MAPPING.to_excel(xw, sheet_name="Mapping", index=False)
        FROZEN_ARM.to_excel(xw, sheet_name="FrozenArm", index=False)
        NOTES.to_excel(xw, sheet_name="Notes", index=False)
    print(MAPPING.groupby(["cohort", "match_status"]).size().to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
