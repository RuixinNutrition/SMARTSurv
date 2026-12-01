# -*- coding: utf-8 -*-
"""Export exact train/test membership for every archived task and repeat.

The manifest lets an external implementation reuse the same patient-level
partitions without reconstructing the original permutation code.  It does not
store model scores or retrain anything.
"""
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd

from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve,
                                load_csl, load_epileptic, build_landmark)

SEED = 2026
REPEATS = range(5)
DATASETS = [("PBC2", load_pbc2), ("CSL", load_csl), ("AIDS", load_aids),
            ("EPI", load_epileptic), ("HEART", load_heartvalve)]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "split_manifest.csv")


def main():
    rows = []
    for key, loader in DATASETS:
        data = loader()
        for t0 in data["landmarks"]:
            X, ytime, yevent, at_risk = build_landmark(data, t0)
            idx = np.where(at_risk)[0]
            if len(idx) < 40:
                continue
            for repeat in REPEATS:
                rng = np.random.default_rng(SEED + repeat)
                perm = rng.permutation(idx)
                ntr = int(0.7 * len(perm))
                tr, te = perm[:ntr], perm[ntr:]
                for split, inds in (("train", tr), ("test", te)):
                    for i in inds:
                        rows.append(dict(dataset=key, landmark=float(t0),
                                         repeat=repeat, split=split,
                                         row_index=int(i), time=float(ytime[i]),
                                         event=int(bool(yevent[i]))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} rows, {out.groupby(['dataset', 'landmark', 'repeat']).ngroups} splits")


if __name__ == "__main__":
    main()
