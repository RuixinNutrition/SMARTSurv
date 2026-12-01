# -*- coding: utf-8 -*-
"""Validate the SMARTSurv sample-size-by-missingness reliability gate.

Validation uses the archived 10-repeat paired AUC differences from
results/regime_gating_repeats.csv and does not retrain any model.

Three checks:
1. Exhaustive split-half stress test (k//2 vs remainder).
2. Repeat bootstrap stability at the original B.
3. Known-shift operating characteristics for absolute AUC differences
   delta in {0, 0.03, 0.05, 0.10}, conditional on each cell's observed
   paired-difference SD and repeat count.

Outputs:
  results/gate_validation_cells.csv
  results/gate_validation_summary.csv
  results/gate_validation_power.csv
  results/gate_validation_split_half.csv
"""
import itertools
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as sstats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DELTAS = [0.0, 0.03, 0.05, 0.10]
N_BOOT = 2000
BOOT_SEED = 2027


def gate_label(d, mean_events=999.0):
    """Apply the manuscript gate to a vector of paired differences."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 3 or mean_events < 15:
        return "event-starved"
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    if not np.isfinite(sd) or sd == 0:
        return "resolvable" if md != 0 else "indeterminate"
    se = sd / np.sqrt(len(d))
    tc = float(sstats.t.ppf(0.975, len(d) - 1))
    lo, hi = md - tc * se, md + tc * se
    return "resolvable" if (lo > 0 or hi < 0) else "indeterminate"


def partitions(k):
    """Unique unordered partitions into floor(k/2) and remainder."""
    size = k // 2
    out = []
    for comb in itertools.combinations(range(k), size):
        if k % 2 == 0 and 0 not in comb:
            continue  # complement duplicates the same partition
        out.append((np.asarray(comb), np.asarray([i for i in range(k) if i not in comb])))
    return out


def detection_probability(delta, sd, k):
    """Two-sided 95% t-CI detection probability under a normal shift."""
    if not np.isfinite(sd) or sd <= 0 or k < 3:
        return np.nan
    tc = float(sstats.t.ppf(0.975, k - 1))
    ncp = delta / (sd / np.sqrt(k))
    return float(sstats.nct.sf(tc, k - 1, ncp) + sstats.nct.cdf(-tc, k - 1, ncp))


def main():
    reps = pd.read_csv(os.path.join(RES, "regime_gating_repeats.csv"))
    cells_in = pd.read_csv(os.path.join(RES, "regime_gating_cells.csv"))
    keys = ["dataset", "landmark", "n", "rate"]

    cell_rows, power_rows, split_rows = [], [], []
    failures = []
    for _, cell in cells_in.iterrows():
        key = tuple(cell[k] for k in keys)
        sub = reps
        for k, v in zip(keys, key):
            sub = sub[sub[k] == v]
        sub = sub[np.isfinite(sub["robust"]) & np.isfinite(sub["gru"])].sort_values("repeat")
        d = (sub["robust"] - sub["gru"]).to_numpy(float)
        k = len(d)
        label = gate_label(d, float(cell["mean_events"]))
        if label != cell["gate"]:
            failures.append((key, label, cell["gate"], k))
        sd = float(np.std(d, ddof=1)) if k >= 2 else np.nan

        # Exhaustive split-half.
        rec_res, rec_ind, pair_agree = [], [], []
        for a, b in partitions(k):
            la = gate_label(d[a], float(cell["mean_events"]))
            lb = gate_label(d[b], float(cell["mean_events"]))
            pair_agree.append(float(la == lb))
            split_rows.append(dict(
                dataset=key[0], landmark=key[1], n=key[2], rate=key[3],
                n_a=len(a), n_b=len(b), label_a=la, label_b=lb,
                full_gate=label))
            if label == "resolvable":
                rec_res.extend([la == "resolvable", lb == "resolvable"])
            elif label == "indeterminate":
                rec_ind.extend([la == "indeterminate", lb == "indeterminate"])

        # Repeat bootstrap at the original B.
        rng = np.random.default_rng(BOOT_SEED)
        boot_labels = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, k, size=k)
            boot_labels.append(gate_label(d[idx], float(cell["mean_events"])))
        stability = float(np.mean(np.asarray(boot_labels) == label))

        cell_rows.append(dict(
            dataset=key[0], landmark=key[1], n=key[2], rate=key[3],
            B_valid=k, mean_events=cell["mean_events"], full_gate=label,
            diff_sd=sd, n_partitions=len(pair_agree),
            pair_agreement=float(np.mean(pair_agree)),
            full_res_recovered=float(np.mean(rec_res)) if rec_res else np.nan,
            full_ind_recovered=float(np.mean(rec_ind)) if rec_ind else np.nan,
            bootstrap_stability=stability))

        for delta in DELTAS:
            power_rows.append(dict(
                dataset=key[0], landmark=key[1], n=key[2], rate=key[3],
                full_gate=label, B_valid=k, diff_sd=sd, delta=delta,
                detection_probability=detection_probability(delta, sd, k)))

    cell_df = pd.DataFrame(cell_rows)
    power_df = pd.DataFrame(power_rows)
    split_df = pd.DataFrame(split_rows)
    cell_df.to_csv(os.path.join(RES, "gate_validation_cells.csv"), index=False)
    power_df.to_csv(os.path.join(RES, "gate_validation_power.csv"), index=False)
    split_df.to_csv(os.path.join(RES, "gate_validation_split_half.csv"), index=False)

    # Cohort and overall summaries, with cells weighted equally.
    summary = []
    for cohort, grp in list(cell_df.groupby("dataset", sort=False)) + [("ALL", cell_df)]:
        n_cells = len(grp)
        n_res = int((grp.full_gate == "resolvable").sum())
        n_ind = int((grp.full_gate == "indeterminate").sum())
        res_rec = grp.loc[grp.full_gate == "resolvable", "full_res_recovered"].mean()
        ind_rec = grp.loc[grp.full_gate == "indeterminate", "full_ind_recovered"].mean()
        base = dict(
            cohort=cohort, n_cells=n_cells, full_resolvable=n_res,
            full_indeterminate=n_ind,
            split_pair_agreement=float(grp.pair_agreement.mean()),
            full_res_recovered=float(res_rec) if np.isfinite(res_rec) else np.nan,
            full_ind_recovered=float(ind_rec) if np.isfinite(ind_rec) else np.nan,
            bootstrap_stability=float(grp.bootstrap_stability.mean()),
            cells_bootstrap_ge_080=int((grp.bootstrap_stability >= 0.80).sum()),
            cells_bootstrap_ge_095=int((grp.bootstrap_stability >= 0.95).sum()))
        for delta in DELTAS:
            p = power_df[(power_df.delta == delta) & power_df.dataset.isin(grp.dataset.unique())]
            if cohort != "ALL":
                p = p[p.dataset == cohort]
            base[f"power_delta_{delta:.2f}"] = float(p.detection_probability.mean())
            base[f"cells_power_ge_080_delta_{delta:.2f}"] = int(
                (p.detection_probability >= 0.80).sum())
        summary.append(base)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(RES, "gate_validation_summary.csv"), index=False)

    assert not failures, failures
    print("Full-gate labels reproduced exactly:", len(cells_in))
    print(summary_df.round(3).to_string(index=False))
    print("\nPartition rows:", len(split_df), "Cells:", len(cell_df))


if __name__ == "__main__":
    main()
