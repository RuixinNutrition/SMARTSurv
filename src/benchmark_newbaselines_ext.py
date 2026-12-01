# -*- coding: utf-8 -*-
"""benchmark_newbaselines_ext.py
Extends the two new baselines (cox_en, gru_plain) to ALL remaining analyses of the
benchmark, on exactly the same fixed protocol / seeds / split logic as the original
scripts, so that each supplementary table and figure can carry all nine models.

Parts:
  mech : 5 cohorts x representative landmark x MCAR/MAR/MNAR x {0.4,0.6} x B=5
         (mirrors benchmark_deep2_multitask.py part_mech -> Table S12)
  h    : PBC2 x horizon {1,2,3} x landmarks x {full, MNAR0.6} x B=5
         (mirrors part_h -> Table S15)
  all5 : 5 cohorts x representative landmark x {full, MNAR0.4, 0.6} x B=5
         (mirrors benchmark_deep2_all5.csv -> LOCO input)
  b10  : 5 cohorts x representative landmark x {full, MNAR0.6} x B=10 per-split
         (mirrors benchmark_ddh_b10.py -> Table S9 / B=10 robustness)

Output: results/benchmark_newbaselines_{mech,h,all5,b10}.csv
"""
import os, sys, numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from lifelines import CoxPHFitter
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
    build_landmark, inject_missing, impute_pair, drop_constant, seq_tensors, timed_auc, DATA_DIR)
from benchmark_newbaselines import PlainGRU, train_dl, fit_enet_cox, ENET_PENALIZER, ENET_L1

SEED = 2026; N_SEED = 2

LOADERS = {"PBC2": load_pbc2, "AIDS": load_aids, "HEART": load_heartvalve,
           "CSL": load_csl, "EPI": load_epileptic}
REP = {"PBC2": 0.0, "AIDS": 6.0, "CSL": 0.0, "EPI": 0.0, "HEART": 1.0}


def pred_gru_plain(data, t0, tr, te, ytr_e, mech, rate, rng, seed):
    Xs, _ = seq_tensors(data, t0, mech, rate, rng)
    m = PlainGRU(Xs.shape[2], hidden=32)
    m = train_dl(m, Xs[tr], ytr_e, seed=seed)
    with torch.no_grad():
        return m(Xs[te]).numpy()


def run_cells(key, data, t0s, settings, B, out):
    rows = []
    for t0 in t0s:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            print(f"[{key}] t0={t0} at-risk={len(idx)} <40, skip", flush=True); continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])

            def rec(setting, mech, rate, model, auc):
                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, model=model, auc=float(auc)))

            scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
            Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)),
                                  columns=Xfull.columns, index=Xfull.index)
            XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
            XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
            for (setting, mech, rate) in settings:
                if setting == "full":
                    Xtr2, _ = drop_constant(XtrF, XtrF); colsC = [c for c in Xtr2.columns]
                    Xtri_s, Xtei_s = Xtr2, XteF[colsC]
                    seq_mech, seq_rate = None, 0.0
                else:
                    mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
                    Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
                    sc2 = StandardScaler().fit(Xtri.astype(float))
                    Xtri_s = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
                    Xtei_s = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
                    Xtri2, _ = drop_constant(Xtri_s, Xtri_s); colsC = [c for c in Xtri2.columns]
                    Xtei_s = Xtei_s[colsC]
                    seq_mech, seq_rate = mech, rate

                try:
                    cf = fit_enet_cox(Xtri_s[colsC], ytr_t, ytr_e)
                    rec(setting, mech, rate, "cox_en",
                        timed_auc(cf.predict_partial_hazard(Xtei_s[colsC]).values, surv_tr, surv_te, at))
                except Exception as e:
                    print("cox_en fail", key, t0, setting, mech, rate, repr(e), flush=True)
                    rec(setting, mech, rate, "cox_en", np.nan)

                try:
                    preds = [pred_gru_plain(data, t0, tr, te, ytr_e, seq_mech, seq_rate, rng,
                                            seed=r * 10 + s) for s in range(N_SEED)]
                    rec(setting, mech, rate, "gru_plain",
                        timed_auc(np.mean(preds, 0), surv_tr, surv_te, at))
                except Exception as e:
                    print("gru_plain fail", key, t0, setting, mech, rate, repr(e), flush=True)
                    rec(setting, mech, rate, "gru_plain", np.nan)
            print(f"[{key}] t0={t0} repeat {r}/{B} done", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{key}] t0={t0}: saved {len(rows)} rows", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def part_mech():
    out = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_mech.csv")
    rows = []
    for key, loader in LOADERS.items():
        data = loader(); t0 = data["landmarks"][0]
        settings = [("missing", m, rate) for m in ("MCAR", "MAR", "MNAR") for rate in (0.4, 0.6)]
        rows += run_cells(key, data, [t0], settings, 5, out)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("PART mech done:", len(rows), "rows", flush=True)


def part_h():
    out = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_h.csv")
    rows = []
    for h in (1.0, 2.0, 3.0):
        data = dict(load_pbc2()); data["horizon"] = h
        settings = [("full", "-", 0.0), ("missing", "MNAR", 0.6)]
        r = run_cells("PBC2", data, data["landmarks"], settings, 5, out + ".tmp")
        for x in r: x["horizon"] = h
        rows += r
    pd.DataFrame(rows).to_csv(out, index=False)
    print("PART h done:", len(rows), "rows", flush=True)


def part_all5():
    out = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_all5.csv")
    rows = []
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.4), ("missing", "MNAR", 0.6)]
    for key, loader in LOADERS.items():
        data = loader()
        rows += run_cells(key, data, [REP[key]], settings, 5, out)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("PART all5 done:", len(rows), "rows", flush=True)


def part_b10():
    """Resumable per cohort: call as `... b10 [COHORT]`; completed cohorts are skipped."""
    out = os.path.join(DATA_DIR, "results", "benchmark_newbaselines_b10.csv")
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.6)]
    prior = []
    done = set()
    if os.path.exists(out):
        dfp = pd.read_csv(out)
        prior = dfp.to_dict("records")
        done = set(dfp["dataset"].unique())
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for key, loader in LOADERS.items():
        if key in done or (only and key != only):
            continue
        data = loader()
        r = run_cells(key, data, [REP[key]], settings, 10, out + ".tmp")
        for i, x in enumerate(r):
            x["split"] = i // (len(settings) * 2)
        prior = prior + r
        pd.DataFrame(prior).to_csv(out, index=False)
        print(f"[b10] cohort {key} merged, total {len(prior)} rows", flush=True)
    print("PART b10 done:", len(prior), "rows", flush=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "mech"
    {"mech": part_mech, "h": part_h, "all5": part_all5, "b10": part_b10}[part]()
