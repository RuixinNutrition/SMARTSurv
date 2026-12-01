"""Analyze P0 rigorous results: per-model best-imp (trees/stat) vs GRU-D(mask),
95% CI over repeats + paired significance on time-dependent AUC."""
import os, math
import numpy as np
import pandas as pd
from scipy import stats as sstats

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "results"
raw = pd.read_csv(os.path.join(DATA_DIR, "benchmark_rigorous_raw.csv"))
raw["imputation"] = raw["imputation"].fillna("None")  # pandas reads literal 'None' as NaN

# per (dataset,setting,mech,rate,imp,model,repeat) = mean AUC over landmarks
grp = ["dataset","setting","mechanism","rate","imputation","model","repeat"]
agg = raw.groupby(grp)[["auc","cindex"]].mean().reset_index()

# expand each missing setting into a key string
agg["cell"] = np.where(agg["setting"]=="full", "full",
                       agg["mechanism"] + " " + agg["rate"].astype(str))

results = []   # headline rows
sig_rows = []  # paired significance

def paired_sig(vecA, vecB):
    d = np.asarray(vecA) - np.asarray(vecB)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return (np.nan, np.nan)
    m = d.mean(); sd = d.std(ddof=1); t = m/(sd/math.sqrt(n))
    p = 2*(1-sstats.t.cdf(abs(t), n-1))  # two-sided paired t
    # bootstrap 95% CI of mean diff
    rng = np.random.default_rng(2026)
    boots = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(2000)])
    lo, hi = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
    return (p, hi - lo)

for ds in ["PBC2","AIDS","HEART"]:
    for cell in sorted(agg[agg["dataset"]==ds]["cell"].unique()):
        sub = agg[(agg["dataset"]==ds) & (agg["cell"]==cell)]
        # best-imp per tree/stat model over repeats (choose imp by mean AUC)
        best = {}
        for model in ["cox","rsf","xgb"]:
            s = sub[sub["model"]==model]
            if s.empty: continue
            bestimp = s.groupby("imputation")["auc"].mean().idxmax()
            s2 = s[s["imputation"]==bestimp]
            vec = s2.groupby("repeat")["auc"].mean().values
            cvec = s2.groupby("repeat")["cindex"].mean().values
            best[model] = (bestimp, vec, cvec)
        # GRU-D mask
        g = sub[sub["model"]=="gru"]
        gru_vec = g.groupby("repeat")["auc"].mean().values
        gru_c   = g.groupby("repeat")["cindex"].mean().values
        entry = {"dataset":ds, "cell":cell}
        for model in ["cox","rsf","xgb","gru"]:
            if model=="gru":
                vec, cvec = gru_vec, gru_c
            else:
                if model not in best: continue
                entry[model+"_imp"] = best[model][0]; vec, cvec = best[model][1], best[model][2]
            entry[model+"_mean"] = np.nanmean(vec)
            if np.isnan(entry[model+"_mean"]): continue
            sd = np.nanstd(vec, ddof=1); n = int((~np.isnan(vec)).sum())
            tcrit = sstats.t.ppf(0.975, max(n-1,1))
            entry[model+"_lo"] = entry[model+"_mean"] - tcrit*sd/math.sqrt(n)
            entry[model+"_hi"] = entry[model+"_mean"] + tcrit*sd/math.sqrt(n)
            entry[model+"_c"] = np.nanmean(cvec)
        # significance: each tree/stat vs GRU; cox vs rsf
        if not np.isnan(entry.get("gru_mean", np.nan)):
            ref = gru_vec
            for model in ["cox","rsf","xgb"]:
                if model not in best: continue
                va = best[model][1]
                p, w = paired_sig(va, ref)
                sig_rows.append(dict(dataset=ds, cell=cell, model=model, vs="gru",
                                     diff_mean=np.nanmean(va)-np.nanmean(ref),
                                     pvalue=p, ci_width=w))
            if "cox" in best and "rsf" in best:
                p, w = paired_sig(best["cox"][1], best["rsf"][1])
                sig_rows.append(dict(dataset=ds, cell=cell, model="cox", vs="rsf",
                                     diff_mean=np.nanmean(best["cox"][1])-np.nanmean(best["rsf"][1]),
                                     pvalue=p, ci_width=w))
        results.append(entry)

res = pd.DataFrame(results)
res.to_csv(os.path.join(DATA_DIR, "benchmark_rigorous_headline.csv"), index=False)
sig = pd.DataFrame(sig_rows)
sig.to_csv(os.path.join(DATA_DIR, "benchmark_rigorous_significance.csv"), index=False)

pd.set_option("display.width", 250)
cols = ["dataset","cell","cox_mean","cox_imp","rsf_mean","rsf_imp","xgb_mean","xgb_imp",
        "gru_mean","cox_lo","cox_hi","rsf_lo","rsf_hi","gru_lo","gru_hi"]
print("=== headline AUC (mean ± 95% CI over 10 repeats; trees/stat=best-imp, GRU=mask) ===")
print(res[[c for c in cols if c in res.columns]].round(3).to_string(index=False))
print()
print("=== paired significance (vs GRU-D mask) ===")
print(sig.round(3).to_string(index=False))
