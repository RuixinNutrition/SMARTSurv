"""Build the CHARLS multi-wave landmark cohort (external-validation arm B).

Extends ``build_charls_cohort.py`` (single baseline snapshot) to a person-wave
long table over landmark waves 1-4. Each landmark row uses the measurements
observed at that wave and a survival clock anchored at the wave contact date,
so the frozen sequence-family models can receive a repeated-measure trajectory.

Locked protocol decisions (unchanged from the primary cohort):
  * code 9 vital-status unknown excluded unless overridden by a death record;
  * non-dated deaths use the interval midpoint, recomputed against the new
    landmark wave; dated deaths keep the exact death date;
  * blood biomarkers are present only in waves 1 (2011) and 3 (2015); other
    waves carry these as missing rather than imputed;
  * wave 4 physical measurements were not mapped into the harmonized long
    table and remain missing; this coverage gap is reported in the audit.

Outputs:
  smartsurv/data/data_charls_multitrace.csv  person-wave landmark rows
  results/charls_multitrace_audit.csv        per-wave coverage / event audit
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_charls_cohort as base  # noqa: E402

WAVE_LABELS = {1: "2011", 2: "2013", 3: "2015", 4: "2018"}
LANDMARK_WAVES = [1, 2, 3, 4]


def _contact_dates(src):
    """Per-wave contact decimal date, roster-filled for non-responders."""
    c = src["CSV"]
    contact = {}
    for w in range(1, 6):
        cw = c[c.wave == w]
        contact[w] = dict(zip(cw.key, base._decimal(cw.iwy, cw.iwm)))
    for w, roster in [(3, src["S15"]), (4, src["S18"]), (5, src["S5"])]:
        for k, y, m in zip(roster.key, roster.iyear, roster.imonth):
            contact[w].setdefault(k, base._decimal(pd.Series([y]), pd.Series([m])).iloc[0])
    ref = {w: float(np.nanmedian(list(contact[w].values()))) for w in range(1, 6)}
    return contact, ref


def build_multitrace(src, idf):
    contact, ref = _contact_dates(src)
    d = src["D"]

    alive = {w: set(d[d[f"r{w}iwstat"].astype(str).str.startswith(("1.", "4."))].key)
             for w in range(1, 5)}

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

    csv = src["CSV"].set_index(["key", "wave"])
    b11 = src["B11"].rename(columns=base.B11_MAP).set_index("key")
    b15 = src["B15"].set_index("key")

    rows = []
    audit = {"persons": len(idf)}
    wave_rows = {w: 0 for w in LANDMARK_WAVES}
    wave_events = {w: 0 for w in LANDMARK_WAVES}
    wave_cens = {w: 0 for w in LANDMARK_WAVES}

    for _, person in idf.iterrows():
        k = person.id
        if str(person.death_source).startswith("w"):
            death_wave = int(str(person.death_source)[1])
        else:
            death_wave = 0
        last_alive = int(person.last_alive_wave)

        for w in LANDMARK_WAVES:
            # alive at landmark, and death recorded strictly after this wave
            if k not in alive[w] and k not in contact[w]:
                continue
            if death_wave and death_wave <= w:
                continue

            t0 = contact[w].get(k, ref[w])
            event = death_wave > 0
            if event:
                if k in dated:
                    y, m = dated[k]
                    m = 1.0 if pd.isna(m) else m
                    death_t = base._decimal(pd.Series([y]), pd.Series([m])).iloc[0]
                    surv = death_t - t0
                    date_flag = 1
                else:
                    left = contact[last_alive].get(k, ref[last_alive])
                    right = contact[death_wave].get(k, ref[death_wave])
                    surv = ((left + right) / 2.0) - t0
                    date_flag = 0
            else:
                censor_wave = 5 if int(person.code9_unknown) == 0 and k in alive[w] \
                    and person.death_source == "censored" and w >= last_alive else last_alive
                surv = contact[censor_wave].get(k, ref[censor_wave]) - t0
                date_flag = 0

            if pd.isna(surv) or surv < 1 / 12:
                surv = 1 / 12

            # measurements at this landmark wave
            rec = {"id": k, "landmark_wave": w, "landmark_year": WAVE_LABELS[w],
                   "t0": round(float(t0), 4), "surv_time": round(float(surv), 4),
                   "surv_event": int(event), "date_available": date_flag,
                   "death_source": person.death_source if event else "censored"}
            try:
                cw = csv.loc[(k, w)]
            except KeyError:
                cw = None
            for col in base.BASELINE + base.DISEASE + base.FUNCTION + base.BEHAVIOR + base.PHYSICAL:
                rec[col] = pd.to_numeric(cw[col], errors="coerce") if cw is not None and col in cw \
                    else np.nan
            # blood only waves 1 and 3
            for col in base.BLOOD:
                if w == 1 and col in b11.columns:
                    rec[col] = pd.to_numeric(b11[col], errors="coerce").get(k, np.nan)
                elif w == 3 and col in b15.columns:
                    rec[col] = pd.to_numeric(b15[col], errors="coerce").get(k, np.nan)
                else:
                    rec[col] = np.nan

            rows.append(rec)
            wave_rows[w] += 1
            if event:
                wave_events[w] += 1
            else:
                wave_cens[w] += 1

    long = pd.DataFrame(rows)
    for w in LANDMARK_WAVES:
        audit[f"rows_w{w}"] = wave_rows[w]
        audit[f"events_w{w}"] = wave_events[w]
        audit[f"censored_w{w}"] = wave_cens[w]

    # feature coverage per wave
    feat_cols = base.FEATURES
    for w in LANDMARK_WAVES:
        wl = long[long.landmark_wave == w]
        for f in feat_cols:
            if f in wl.columns:
                audit[f"cov_w{w}_{f}"] = round(float(wl[f].notna().mean()), 3)

    return long, audit


def main():
    src = base.load_sources()
    idf, _ = base.build_endpoint(src)
    long, audit = build_multitrace(src, idf)

    data_dir = REPO_ROOT / "smartsurv" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(data_dir / "data_charls_multitrace.csv", index=False)

    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": k, "value": v} for k, v in audit.items()]).to_csv(
        res_dir / "charls_multitrace_audit.csv", index=False)

    print("CHARLS multi-wave landmark audit")
    for w in LANDMARK_WAVES:
        print(f"  wave {w} ({WAVE_LABELS[w]}): {audit[f'rows_w{w}']:6d} rows, "
              f"{audit[f'events_w{w}']:5d} events, {audit[f'censored_w{w}']:5d} censored")
    print(f"  persons: {audit['persons']} | total landmark rows: {len(long)}")
    print(f"wrote {data_dir / 'data_charls_multitrace.csv'}")


if __name__ == "__main__":
    main()
