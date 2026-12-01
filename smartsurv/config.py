"""Global protocol constants and data-path resolution for the SMARTSurv benchmark.

All values mirror the archived experiment scripts so that re-running a cell
reproduces the archived fixed-seed results. Do not change defaults without
re-validating the archived CSVs.
"""
import os
from pathlib import Path

# ---- fixed protocol (archived scripts) ----
SEED = 2026
B = 5                      # repeated random train/test splits per cell
DL_EPOCHS = 100            # deep-model epochs, fixed (no inner tuning in the main protocol)
N_SEED = 2                 # random-init seeds averaged for every deep model
HIDDEN = 32
DROPOUT = 0.3
MAX_LEN = 12               # sequence history window (last visits kept)
DDH_K = 8                  # Dynamic-DeepHit discrete hazard intervals

ENET_PENALIZER = 0.1
ENET_L1 = 0.5
COX_PENALIZER = 0.01

RSF_N_TREES = 200
RSF_MIN_SPLIT = 8
RSF_MIN_LEAF = 4

XGB_ROUNDS = 200
XGB_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik",
                  eta=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=2)

TEST_FRACTION = 0.30
MIN_AT_RISK = 40

# ---- data path resolution ----
_REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dirs():
    """Ordered candidate directories for cohort CSV files."""
    dirs = []
    env = os.environ.get("SMARTSURV_DATA")
    if env:
        dirs.append(Path(env))
    dirs += [Path(__file__).resolve().parent / "data", _REPO_ROOT / "data"]
    return [d for d in dirs if d.exists()]


def locate(fname):
    """Resolve a cohort file against the candidate data directories."""
    for d in data_dirs():
        p = d / fname
        if p.exists():
            return p
    raise FileNotFoundError(f"cohort file {fname!r} not found under {[str(d) for d in data_dirs()]}")
