"""Benchmark runner: evaluate cohorts × landmarks × settings × models × repeated splits.

Output is a standard long table (one row per evaluated cell split), schema::

    dataset, landmark, setting, mechanism, rate, model, repeat, auc

``repeat`` indexes the B fixed-seed train/test splits; cell means are obtained by
grouping over ``repeat``. Supplementary arms may be included or excluded via ``role``.

RNG faithfulness: one generator per split, advanced in the archived order
(permutation → 0.4 mask → 0.6 mask → sequence tensors), so every model in a cell
sees the same injected missingness and the archived split-level values reproduce.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from . import config, datasets, protocol, metrics
from .models.base import TaskContext
from .models.registry import get_model, list_models

DEFAULT_SETTINGS = [
    ("full", "-", 0.0),
    ("missing", "MNAR", 0.4),
    ("missing", "MNAR", 0.6),
]


def _split_context(key, data, t0, repeat):
    X, ytime, yevent, at_risk = protocol.build_landmark(data, t0)
    at = t0 + data["horizon"]
    idx = np.where(at_risk)[0]
    if len(idx) < config.MIN_AT_RISK:
        return None
    cols_last = [c for c in X.columns if c.endswith("_last")]
    Xfull = X[cols_last + data["baseline"]].copy()

    rng = np.random.default_rng(config.SEED + repeat)
    tr, te = protocol.split_indices(idx, rng)
    ytr_t, ytr_e = ytime[tr], yevent[tr]

    # Pre-generate every cached artifact in the archived RNG consumption order:
    # permutation -> tabular MNAR 0.4 mask -> sequence MNAR 0.4 -> sequence MNAR 0.6
    # -> tabular MNAR 0.6 mask. The full arm consumes no randomness. Reordering this
    # stream changes the 0.6 masks and no longer reproduces the archived splits.
    tab = {}
    seq = {}
    tab[("full", "-", 0.0)] = protocol.prepare_tabular(
        Xfull, cols_last, tr, te, "full", "-", 0.0, rng)
    seq[(None, 0.0)] = protocol.seq_tensors(data, t0, None, 0.0, rng)
    tab[("missing", "MNAR", 0.4)] = protocol.prepare_tabular(
        Xfull, cols_last, tr, te, "missing", "MNAR", 0.4, rng)
    seq[("MNAR", 0.4)] = protocol.seq_tensors(data, t0, "MNAR", 0.4, rng)
    seq[("MNAR", 0.6)] = protocol.seq_tensors(data, t0, "MNAR", 0.6, rng)
    tab[("missing", "MNAR", 0.6)] = protocol.prepare_tabular(
        Xfull, cols_last, tr, te, "missing", "MNAR", 0.6, rng)

    return dict(key=key, data=data, t0=float(t0), at=at, rng=rng, tr=tr, te=te,
                ytime=ytime, yevent=yevent, ytr_t=ytr_t, ytr_e=ytr_e,
                Xfull=Xfull, cols_last=cols_last, repeat=repeat, tab=tab, seq=seq)


def _eval_setting(ctx, setting, mech, rate, model_name, prepped=None):
    surv_tr = metrics.survival_from_arrays(ctx["ytr_t"], ctx["ytr_e"])
    surv_te = metrics.survival_from_arrays(ctx["ytime"][ctx["te"]], ctx["yevent"][ctx["te"]])
    rate = float(rate)

    task = TaskContext(cohort=ctx["data"], t0=ctx["t0"], tr=ctx["tr"], te=ctx["te"],
                       ytime=ctx["ytime"], yevent=ctx["yevent"], at=ctx["at"],
                       rng=ctx["rng"], setting=setting, mech=mech,
                       rate=rate, repeat=ctx["repeat"])

    model = get_model(model_name)
    if model.family == "tabular":
        tab_key = (setting, mech, rate)
        if tab_key in ctx["tab"]:
            Xtr, Xte = ctx["tab"][tab_key]
        else:  # ad-hoc setting outside the archived grid: lazy preparation
            Xtr, Xte = protocol.prepare_tabular(ctx["Xfull"], ctx["cols_last"], ctx["tr"],
                                                 ctx["te"], setting, mech, rate, ctx["rng"])
        model.fit(Xtr, ctx["ytr_t"], ctx["ytr_e"], task)
        score = model.risk(Xte)
    else:
        seq_key = (None, 0.0) if setting == "full" else (mech, rate)
        if seq_key in ctx["seq"]:
            task.seq = ctx["seq"][seq_key]
        else:
            seq_mech, seq_rate = (None, 0.0) if setting == "full" else (mech, rate)
            task.seq = protocol.seq_tensors(ctx["data"], ctx["t0"], seq_mech, seq_rate, ctx["rng"])
        model.fit_sequence(task)
        score = model.risk_sequence(task)

    auc = metrics.timed_auc(score, surv_tr, surv_te, ctx["at"])
    return dict(dataset=ctx["key"], landmark=ctx["t0"], setting=setting, mechanism=mech,
                rate=rate, model=model_name, repeat=ctx["repeat"],
                auc=float(auc)), prepped


def evaluate_cell(key, data, t0, setting, mech, rate, model_name, repeat):
    """Evaluate a single cell (one model, one split). Convenience wrapper."""
    ctx = _split_context(key, data, t0, repeat)
    if ctx is None:
        return None
    row, _ = _eval_setting(ctx, setting, mech, rate, model_name, None)
    return row


def evaluate_grid(cohorts=None, landmarks=None, settings=None, models=None,
                  repeats=None, role="main"):
    cohorts = cohorts or list(datasets.LOADERS)
    settings = settings or DEFAULT_SETTINGS
    models = models or list_models(role=role)
    repeats = repeats or range(config.B)
    rows = []
    for key in cohorts:
        data = datasets.load_cohort(key)
        t0s = landmarks or data["landmarks"]
        for t0 in t0s:
            for repeat in repeats:
                ctx = _split_context(key, data, t0, repeat)
                if ctx is None:
                    continue
                for setting, mech, rate in settings:
                    for model_name in models:
                        try:
                            row, _ = _eval_setting(ctx, setting, mech, rate, model_name, None)
                        except Exception:
                            row = dict(dataset=key, landmark=float(t0), setting=setting,
                                       mechanism=mech, rate=float(rate),
                                       model=model_name, repeat=repeat, auc=np.nan)
                        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df):
    """Cell-level mean AUC over repeats (the table level used in the paper)."""
    return (df.dropna(subset=["auc"])
              .groupby(["dataset", "landmark", "setting", "mechanism", "rate", "model"])["auc"]
              .mean().reset_index())
