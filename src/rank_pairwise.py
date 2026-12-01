# -*- coding: utf-8 -*-
"""Component 2: pairwise Wilcoxon + Holm rank inference, replacing Nemenyi CD.

Reconstructs the 13-task x 9-model AUC matrix from the archived 5-fold results,
verifies mean ranks against Table 4, then:
  - Friedman omnibus (kept as omnibus only);
  - pairwise Wilcoxon signed-rank over tasks, Holm family-wise correction over 36 pairs;
  - non-significant linkage clusters for the replacement Figure 2.
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
df = pd.read_csv(os.path.join(RES, "benchmark_all9_lm.csv"))
t = df.groupby(["dataset", "landmark", "setting", "mechanism", "rate", "model"]).auc.mean().reset_index()
t = t[~((t.dataset == "HEART") & (t.landmark == 3.0))]  # 13 fully defined tasks

SETTINGS = [("full", "-", 0.0, "complete"), ("missing", "MNAR", 0.6, "mnar60")]
ANCHORS = {
    "complete": {"cox": 2.92, "cox_en": 3.23, "deepsurv": 3.54, "rsf": 4.23,
                 "gru_plain": 5.31, "gru": 5.38, "trans": 6.31, "xgb": 7.15, "ddh": 6.92},
    "mnar60": {"cox": 2.69, "cox_en": 3.00, "deepsurv": 3.54, "rsf": 3.77,
               "gru_plain": 5.92, "gru": 6.00, "trans": 6.31, "xgb": 6.69, "ddh": 7.08},
}


def holm(pvals):
    return multipletests(pvals, method="holm")[1]


summary_rows = []
pair_tables = {}

for setting, mech, rate, tag in SETTINGS:
    s = t[(t.setting == setting) & (t.mechanism == mech) & (t.rate == rate)]
    piv = s.pivot_table(index=["dataset", "landmark"], columns="model", values="auc")
    piv = piv.dropna(axis=1)
    models = list(piv.columns)
    ranks = piv.rank(axis=1, ascending=False).mean()

    # Friedman omnibus
    chi2, p_fried = friedmanchisquare(*[piv[m].values for m in models])

    # pairwise Wilcoxon + Holm
    pairs = list(combinations(models, 2))
    raw, rec = [], []
    for a, b in pairs:
        diff = piv[a].values - piv[b].values
        try:
            w, p = wilcoxon(piv[a].values, piv[b].values, zero_method="wilcox",
                            alternative="two-sided")
        except ValueError:
            p = np.nan
        raw.append(p)
        rec.append((a, b, float(np.nanmean(diff)), p))
    holm_p = holm([p if not np.isnan(p) else 1.0 for p in raw])

    pt = pd.DataFrame(rec, columns=["model_a", "model_b", "mean_AUC_diff", "p_raw"])
    pt["p_holm"] = holm_p
    pt["sig_05"] = pt["p_holm"] < 0.05
    pt["setting"] = tag
    pair_tables[tag] = pt
    pt.to_csv(os.path.join(RES, f"pairwise_wilcoxon_{tag}.csv"), index=False)
    piv.to_csv(os.path.join(RES, f"task_matrix_{tag}.csv"))

    print(f"\n== {tag}  tasks={len(piv)}  Friedman chi2={chi2:.2f} df={len(models)-1} P={p_fried:.2e}")
    print("mean ranks:")
    for m in ranks.sort_values().index:
        a = ANCHORS[tag][m]
        flag = "" if np.isclose(ranks[m], a, atol=0.02) else "  <-- anchor diff"
        print(f"  {m:11s} {ranks[m]:.2f} (anchor {a:.2f}){flag}")
    print(f"significant pairs after Holm (p<0.05): {pt.sig_05.sum()}/{len(pt)}")
    for _, r in pt[pt.sig_05].sort_values("p_holm").iterrows():
        print(f"  {r.model_a:11s} vs {r.model_b:11s}  diff={r.mean_AUC_diff:+.3f}  "
              f"p_raw={r.p_raw:.4f} p_holm={r.p_holm:.4f}")

    summary_rows.append({"setting": tag, "tasks": len(piv), "models": len(models),
                          "friedman_chi2": chi2, "friedman_p": p_fried,
                          "n_sig_pairs": int(pt.sig_05.sum()), "n_pairs": len(pt)})

pd.DataFrame(summary_rows).to_csv(os.path.join(RES, "pairwise_wilcoxon_summary.csv"), index=False)

