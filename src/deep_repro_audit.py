# -*- coding: utf-8 -*-
"""Fresh-package audit of deep arms on one archived cell.

Reruns PBC2 landmark 0 under 60% MNAR with the installed package and writes
per-split AUCs for comparison with the archived per-split table.
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"
import pandas as pd
from smartsurv.datasets import load_cohort
from smartsurv.runner import evaluate_cell

KEY = "PBC2"; T0 = 0.0
MODELS = ["deepsurv", "trans", "gru", "gru_plain", "ddh"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "deep_repro_audit.csv")

def main():
    data = load_cohort(KEY)
    rows = []
    for m in MODELS:
        for r in range(5):
            row = evaluate_cell(KEY, data, T0, "missing", "MNAR", 0.6, m, r)
            if row is None:
                continue
            rows.append(row)
            print(f"{m} r={r} auc={row['auc']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(rows)} rows", flush=True)

if __name__ == "__main__":
    main()
