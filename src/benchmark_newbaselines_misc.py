# -*- coding: utf-8 -*-
"""benchmark_newbaselines_misc.py
Remaining supplementary analyses extended with cox_en and gru_plain.

  synth    : synthetic verification (Table 3) -> cox_en + gru_plain
  boot     : patient-level bootstrap CI (Table S28) -> cox_en + gru_plain
  tuned    : inner-validation tuning sensitivity (Table S33) -> gru_plain;
             plus an elastic-net regularization sensitivity for cox_en
  pipeline : GRU input-pipeline sensitivity (Table S29) -> gru_plain raw vs KNN-imputed
  pbc2b10  : PBC2 3-landmark grid, B=10, 2 settings (Table S9) -> cox_en + gru_plain

All reuse the exact seeds/split logic of the corresponding original script.
"""
import os, sys, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import cumulative_dynamic_auc
from lifelines import CoxPHFitter
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
                                build_landmark, inject_missing, impute_pair, drop_constant,
                                seq_tensors, timed_auc, m_cox, m_rsf, DATA_DIR)
from benchmark_rigorous import inject_missing_explicit
from benchmark_newbaselines import PlainGRU, train_dl, ENET_PENALIZER, ENET_L1

SEED = 2026; N_SEED = 2
torch.set_num_threads(4)


# ------------------------------------------------------------------ synthetic
def synth_part():
    from benchmark_synthetic import gen_cohort, build_landmark as synth_build
    import benchmark_synthetic as S

    def run_scenario(nonlinear, permute=False):
        data = gen_cohort(nonlinear=nonlinear)
        t0 = 0.8; at = 1.8
        X, yt, ye, ar = synth_build(data, t0)
        idx = np.where(ar)[0]
        cols_last = [c for c in X.columns if c.endswith("_last")]
        res = {m: {r: [] for r in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)} for m in ("cox_en", "gru_plain")}
        for r in range(10):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
            ytr_t, ytr_e = yt[tr], ye[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
            for rate in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7):
                if rate > 0:
                    mask = inject_missing_explicit(X[cols_last].values, "MNAR", rate, beta=1.2, rng=rng)
                    Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                    Xmtr = Xm.iloc[tr].copy(); Xmte = Xm.iloc[te].copy()
                else:
                    Xmtr, Xmte = Xtr, Xte
                if permute:
                    Xmte = Xmte.copy(); Xmte["X1_last"] = rng.permutation(Xmte["X1_last"].values)
                scaler = StandardScaler().fit(Xmtr.astype(float))
                Xtri_s = pd.DataFrame(scaler.transform(Xmtr.astype(float)), columns=Xmtr.columns)
                Xtei_s = pd.DataFrame(scaler.transform(Xmte.astype(float)), columns=Xmte.columns)
                Xtri_s = Xtri_s.fillna(Xtri_s.median()); Xtei_s = Xtei_s.fillna(Xtri_s.median())
                Xt2, _ = drop_constant(Xtri_s, Xtri_s); cc = list(Xt2.columns); Xe2 = Xtei_s[cc]
                try:
                    df = Xt2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                    c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                    c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                    a = S.auc(c.predict_partial_hazard(Xe2).values, surv_tr, surv_te, at)
                except Exception:
                    a = np.nan
                res["cox_en"][rate].append(a)
                try:
                    seq_mech = "MNAR" if rate > 0 else None
                    scs = []
                    for s in range(N_SEED):
                        Xseq, _ = seq_tensors(data, t0, seq_mech, rate, rng)
                        m = PlainGRU(Xseq.shape[2], hidden=32)
                        m = train_dl(m, Xseq[tr], ytr_e, seed=r * 10 + s)
                        m.eval()
                        with torch.no_grad():
                            sc = m(Xseq).numpy()
                        scs.append(sc)
                    a2 = S.auc(np.mean(scs, 0)[te], surv_tr, surv_te, at)
                except Exception:
                    a2 = np.nan
                res["gru_plain"][rate].append(a2)
        return {m: {r: float(np.nanmean(v)) for r, v in rates.items()} for m, rates in res.items()}

    rows = []
    for name, nl, perm in [("A_linear", False, False), ("A_linear_permute", False, True), ("B_nonlinear", True, False)]:
        d = run_scenario(nl, perm)
        print(name, {m: {r: round(v, 3) for r, v in d[m].items()} for m in d}, flush=True)
        for model, rates in d.items():
            for rate, v in rates.items():
                rows.append(dict(scenario=name, model=model, rate=rate, auc=round(v, 3)))
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_synthetic.csv"), index=False)
    print("SYNTH done", len(rows), flush=True)


# ------------------------------------------------------------------ bootstrap
def boot_part():
    from bootstrap_ci_table import boot_auc_ci  # canonical implementation

    def run_cell(dkey, mech, rate):
        loader = {"pbc2": load_pbc2, "aids": load_aids, "csl": load_csl,
                  "epi": load_epileptic, "heart": load_heartvalve}
        data = loader[dkey]()
        t0 = float(data["landmarks"][0]); at = t0 + data["horizon"]
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        idx = np.where(at_risk)[0]
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()
        models = {}
        for r in range(5):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            if mech == "full":
                Xtri, Xtei = Xfull.iloc[tr].copy(), Xfull.iloc[te].copy()
                Xtri, Xtei = Xtri.fillna(Xtri.median()), Xtei.fillna(Xtri.median())
                seq_mech, seq_rate = None, 0.0
            else:
                mask = inject_missing(Xfull[cols_last].values, mech, rate, rng)
                Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                Xtri, Xtei = impute_pair(Xm.iloc[tr].copy(), Xm.iloc[te].copy(), "KNN")
                seq_mech, seq_rate = mech, rate
            scaler = StandardScaler().fit(Xtri.astype(float))
            Xtri = pd.DataFrame(scaler.transform(Xtri.astype(float)), columns=Xtri.columns, index=Xtri.index)
            Xtei = pd.DataFrame(scaler.transform(Xtei.astype(float)), columns=Xtei.columns, index=Xtei.index)
            Xtr2, _ = drop_constant(Xtri, Xtri); cc = [c for c in Xtr2.columns]; Xte2 = Xtei[cc]
            res = {}
            try:
                df = Xtr2.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                res["cox_en"] = c.predict_partial_hazard(Xte2).values
            except Exception:
                res["cox_en"] = np.full(len(te), np.nan)
            try:
                preds = []
                for s in range(N_SEED):
                    Xseq, _ = seq_tensors(data, t0, seq_mech, seq_rate, rng)
                    m = PlainGRU(Xseq.shape[2], hidden=32)
                    m = train_dl(m, Xseq[tr], ytr_e, seed=r * 10 + s)
                    m.eval()
                    with torch.no_grad():
                        preds.append(m(Xseq).numpy())
                res["gru_plain"] = np.mean(preds, 0)[te]
            except Exception:
                res["gru_plain"] = np.full(len(te), np.nan)
            models[r] = (te, yte_t, yte_e, surv_tr, res)
        rows = []
        for mn in ["cox_en", "gru_plain"]:
            per_boot, split_aucs = [], []
            for r in range(5):
                te, yte_t, yte_e, surv_tr, res = models[r]
                sc = res[mn]
                surv_te = Surv.from_arrays(event=yte_e.astype(bool), time=yte_t)
                a = timed_auc(sc, surv_te, surv_te, at); split_aucs.append(a)
                per_boot.append(boot_auc_ci(surv_tr, sc, yte_t, yte_e, at))
            mu = float(np.mean(split_aucs)); sd = float(np.std(split_aucs, ddof=1))
            import scipy.stats as st
            tcrit = st.t.ppf(0.975, 4)
            tlo, thi = mu - tcrit * sd / np.sqrt(5), mu + tcrit * sd / np.sqrt(5)
            pooled = np.concatenate(per_boot); blo, bhi = np.percentile(pooled, [2.5, 97.5])
            rows.append(dict(dataset=dkey, setting=mech if mech != "full" else "full",
                             model=mn, point=round(mu, 4), t_lo=round(tlo, 4), t_hi=round(thi, 4),
                             boot_lo=round(float(blo), 4), boot_hi=round(float(bhi), 4)))
        return rows

    out = []
    for dk in ["pbc2", "aids", "csl", "epi", "heart"]:
        for mech, rate in [("full", 0.0), ("MNAR", 0.6)]:
            out += run_cell(dk, mech, rate)
            print(f"[boot done] {dk} {mech}", flush=True)
            pd.DataFrame(out).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_boot.csv"), index=False)
    print("BOOT done", len(out), flush=True)


# ------------------------------------------------------------------ tuning sensitivity
CELLS = [("PBC2", load_pbc2, 0.0, "full", 0.0), ("PBC2", load_pbc2, 0.0, "missing", 0.6),
         ("AIDS", load_aids, 6.0, "full", 0.0), ("AIDS", load_aids, 6.0, "missing", 0.6)]
TGRID = [(1e-3, 32, 0.1), (1e-3, 32, 0.3), (1e-3, 64, 0.1), (1e-3, 64, 0.3),
         (1e-4, 32, 0.1), (1e-4, 32, 0.3), (1e-4, 64, 0.1), (1e-4, 64, 0.3)]


def tuned_part():
    def train_eval(Xtr, Xte, ytr_t, ytr_e, yte_t, yte_e, at, surv_tr, hp, seed_base):
        lr, h, dp = hp
        aucs = []
        for s in range(N_SEED):
            torch.manual_seed(int(seed_base + s) % (2 ** 31))
            m = PlainGRU(Xtr.shape[2], hidden=h, dropout=dp)
            opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
            lossf = torch.nn.BCEWithLogitsLoss()
            labels = torch.tensor(ytr_e.astype(float))
            for _ in range(100):
                m.train(); opt.zero_grad(); loss = lossf(m(Xtr), labels); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                sc = m(Xte).numpy()
            aucs.append(timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
        return float(np.mean(aucs))

    rows = []
    for key, loader, t0, setting, rate in CELLS:
        data = loader()
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        fixed, tuned, best_hp = [], [], []
        enet_by_grid = {}
        for r in range(5):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]; yte_t, yte_e = ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            cols_last = [c for c in X.columns if c.endswith("_last")]
            Xfull = X[cols_last + data["baseline"]].copy()
            if setting == "full":
                Xtri, Xtei = Xfull.iloc[tr].fillna(Xfull.iloc[tr].median()), Xfull.iloc[te].fillna(Xfull.iloc[tr].median())
                seq_mech, seq_rate = None, 0.0
            else:
                mask = inject_missing(Xfull[cols_last].values, "MNAR", rate, rng)
                Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
                Xtri, Xtei = impute_pair(Xm.iloc[tr].copy(), Xm.iloc[te].copy(), "KNN")
                seq_mech, seq_rate = "MNAR", rate
            # elastic-net regularization grid (tabular)
            scaler = StandardScaler().fit(Xtri.astype(float))
            Xs_tr = pd.DataFrame(scaler.transform(Xtri.astype(float)), columns=Xtri.columns).fillna(0)
            Xs_te = pd.DataFrame(scaler.transform(Xtei.astype(float)), columns=Xtei.columns).fillna(0)
            Xs_tr, Xs_te = drop_constant(Xs_tr, Xs_te)
            for (pen, l1) in [(0.01, 0.5), (0.1, 0.5), (0.5, 0.5), (0.1, 0.0), (0.1, 1.0)]:
                try:
                    df = Xs_tr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                    c = CoxPHFitter(penalizer=pen, l1_ratio=l1)
                    c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                    a = timed_auc(c.predict_partial_hazard(Xs_te).values, surv_tr,
                                  Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at)
                except Exception:
                    a = np.nan
                enet_by_grid.setdefault((pen, l1), []).append(a)
            # GRU-plain fixed vs tuned (inner 80/20 hold-out on the training split)
            Xseq, _ = seq_tensors(data, t0, seq_mech, seq_rate, rng)
            fixed.append(train_eval(Xseq[tr], Xseq[te], ytr_t, ytr_e, yte_t, yte_e, at, surv_tr,
                                    (1e-3, 32, 0.3), r * 10))
            r2 = np.random.default_rng(int(rng.integers(1e6)))
            p = r2.permutation(len(tr)); cut2 = int(0.8 * len(tr))
            tr_in, val_in = tr[p[:cut2]], tr[p[cut2:]]
            best, bp = -1.0, None
            for hp in TGRID:
                try:
                    a = train_eval(Xseq[tr_in], Xseq[val_in], ytime[tr_in], yevent[tr_in],
                                   ytime[val_in], yevent[val_in], at,
                                   Surv.from_arrays(event=yevent[tr_in].astype(bool), time=ytime[tr_in]),
                                   hp, 9000 + r * 10)
                    if a > best:
                        best, bp = a, hp
                except Exception:
                    pass
            tuned.append(train_eval(Xseq[tr], Xseq[te], ytr_t, ytr_e, yte_t, yte_e, at, surv_tr,
                                    bp, r * 10))
            best_hp.append(bp)
        rows.append(dict(cell=f"{key} {setting}" + ("" if setting == "full" else f" {rate}"),
                         model="gru_plain", fixed=round(float(np.mean(fixed)), 3),
                         tuned=round(float(np.mean(tuned)), 3),
                         delta=round(float(np.mean(tuned) - np.mean(fixed)), 3)))
        for (pen, l1), v in enet_by_grid.items():
            rows.append(dict(cell=f"{key} {setting}" + ("" if setting == "full" else f" {rate}"),
                             model=f"cox_en pen={pen} l1={l1}", fixed=round(float(np.nanmean(v)), 3),
                             tuned=np.nan, delta=np.nan))
        print("tuned done", key, setting, rate, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_tuned.csv"), index=False)
    print("TUNED done", flush=True)


# ------------------------------------------------------------------ pipeline
def pipeline_part():
    def eval_gru(Xin, ytr_t, ytr_e, Xte, yte_t, yte_e, at, surv_tr, seed_base):
        aucs = []
        for s in range(N_SEED):
            m = PlainGRU(Xin.shape[2], hidden=32)
            m = train_dl(m, Xin, ytr_e, seed=seed_base + s)
            m.eval()
            with torch.no_grad():
                sc = m(Xte).numpy()
            aucs.append(timed_auc(sc, surv_tr, Surv.from_arrays(event=yte_e.astype(bool), time=yte_t), at))
        return float(np.mean(aucs))

    out = []
    for dkey, loader in [("pbc2", load_pbc2), ("aids", load_aids)]:
        data = loader()
        t0 = float(data["landmarks"][0]); at = t0 + data["horizon"]; mech, rate = "MNAR", 0.6
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        idx = np.where(at_risk)[0]
        for r in range(5):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e, yte_t, yte_e = ytime[tr], yevent[tr], ytime[te], yevent[te]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            Xs, Ms = seq_tensors(data, t0, mech, rate, rng)
            raw_tr, raw_te = Xs[tr], Xs[te]
            Xfull = Xs.clone()
            for f in range(Xs.shape[2]):
                vals = Xs[tr][:, :, f][Ms[tr][:, :, f] > 0]
                mval = float(vals.mean()) if len(vals) > 0 else 0.0
                Xfull[Xs[:, :, f] == 0, f] = mval
            imp_tr, imp_te = Xfull[tr], Xfull[te]
            a_raw = eval_gru(raw_tr, ytr_t, ytr_e, raw_te, yte_t, yte_e, at, surv_tr, r * 10)
            a_imp = eval_gru(imp_tr, ytr_t, ytr_e, imp_te, yte_t, yte_e, at, surv_tr, r * 10)
            out.append(dict(dataset=dkey, split=r, raw_auc=round(a_raw, 4), imputed_auc=round(a_imp, 4)))
            print(f"[pipe {dkey}] split{r} raw={a_raw:.4f} imputed={a_imp:.4f}", flush=True)
        pd.DataFrame(out).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_pipeline.csv"), index=False)
    print(pd.DataFrame(out).groupby("dataset")[["raw_auc", "imputed_auc"]].mean().round(4).to_string())
    print("PIPELINE done", flush=True)


# ------------------------------------------------------------------ PBC2 B=10
def pbc2b10_part():
    data = load_pbc2()
    rows = []
    for t0 in data["landmarks"]:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()
        for r in range(10):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])
            scaler = StandardScaler().fit(Xfull.iloc[tr].astype(float))
            Xs_all = pd.DataFrame(scaler.transform(Xfull.astype(float)), columns=Xfull.columns)
            XtrF = Xs_all.iloc[tr].fillna(Xs_all.iloc[tr].median())
            XteF = Xs_all.iloc[te].fillna(Xs_all.iloc[tr].median())
            Xtr2, _ = drop_constant(XtrF, XtrF); cc = [c for c in Xtr2.columns]
            Xtri_s, Xtei_s = Xtr2, XteF[cc]
            try:
                df = Xtri_s.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                rows.append(dict(dataset="PBC2", landmark=t0, setting="full", model="cox_en", split=r,
                                 auc=float(timed_auc(c.predict_partial_hazard(Xtei_s).values, surv_tr, surv_te, at))))
            except Exception:
                rows.append(dict(dataset="PBC2", landmark=t0, setting="full", model="cox_en", split=r, auc=np.nan))
            try:
                preds = []
                for s in range(N_SEED):
                    Xseq, _ = seq_tensors(data, t0, None, 0.0, rng)
                    m = PlainGRU(Xseq.shape[2], hidden=32)
                    m = train_dl(m, Xseq[tr], ytr_e, seed=r * 10 + s)
                    m.eval()
                    with torch.no_grad():
                        preds.append(m(Xseq).numpy())
                rows.append(dict(dataset="PBC2", landmark=t0, setting="full", model="gru_plain", split=r,
                                 auc=float(timed_auc(np.mean(preds, 0)[te], surv_tr, surv_te, at))))
            except Exception:
                rows.append(dict(dataset="PBC2", landmark=t0, setting="full", model="gru_plain", split=r, auc=np.nan))
            # MNAR 0.6 in a second, independent block (mirrors the original table structure)
            mask = inject_missing(Xfull[cols_last].values, "MNAR", 0.6, rng)
            Xm = Xfull.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
            Xtri, Xtei = impute_pair(Xm.iloc[tr], Xm.iloc[te], "KNN")
            sc2 = StandardScaler().fit(Xtri.astype(float))
            Xtri_s2 = pd.DataFrame(sc2.transform(Xtri.astype(float)), columns=Xtri.columns)
            Xtei_s2 = pd.DataFrame(sc2.transform(Xtei.astype(float)), columns=Xtei.columns)
            Xtri2, _ = drop_constant(Xtri_s2, Xtri_s2); cc2 = [c for c in Xtri2.columns]
            try:
                df = Xtri_s2[cc2].copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
                c = CoxPHFitter(penalizer=ENET_PENALIZER, l1_ratio=ENET_L1)
                c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
                rows.append(dict(dataset="PBC2", landmark=t0, setting="missing", model="cox_en", split=r,
                                 auc=float(timed_auc(c.predict_partial_hazard(Xtei_s2[cc2]).values, surv_tr, surv_te, at))))
            except Exception:
                rows.append(dict(dataset="PBC2", landmark=t0, setting="missing", model="cox_en", split=r, auc=np.nan))
            try:
                preds = []
                for s in range(N_SEED):
                    Xseq, _ = seq_tensors(data, t0, "MNAR", 0.6, rng)
                    m = PlainGRU(Xseq.shape[2], hidden=32)
                    m = train_dl(m, Xseq[tr], ytr_e, seed=r * 10 + s)
                    m.eval()
                    with torch.no_grad():
                        preds.append(m(Xseq).numpy())
                rows.append(dict(dataset="PBC2", landmark=t0, setting="missing", model="gru_plain", split=r,
                                 auc=float(timed_auc(np.mean(preds, 0)[te], surv_tr, surv_te, at))))
            except Exception:
                rows.append(dict(dataset="PBC2", landmark=t0, setting="missing", model="gru_plain", split=r, auc=np.nan))
            print(f"[pbc2b10] t0={t0} split {r} done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "results", "benchmark_newbaselines_pbc2b10.csv"), index=False)
    print("PBC2B10 done", len(rows), flush=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "synth"
    {"synth": synth_part, "boot": boot_part, "tuned": tuned_part,
     "pipeline": pipeline_part, "pbc2b10": pbc2b10_part}[part]()
