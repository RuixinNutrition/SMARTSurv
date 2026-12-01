"""Evaluation metrics.

* :func:`timed_auc` — cumulative/dynamic AUC at the landmark horizon, truncated to the
  95th percentile of the train-split event times (same gating as archived scripts).
* :func:`brier_at` — Brier score at ``at``; NaN on failure.
* :func:`ici_at` — simplified calibration ICI at ``at`` over individuals with a
  determinable outcome (censored before ``at`` excluded).
"""
import numpy as np
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc, brier_score


def timed_auc(score, surv_train, surv_test, at):
    at = min(at, float(np.quantile(surv_train["time"], 0.95)))
    _, mean_auc = cumulative_dynamic_auc(surv_train, surv_test, score, [at])
    return float(mean_auc)


def brier_at(surv_train, surv_test, surv_prob, at):
    try:
        _, bs = brier_score(surv_train, surv_test, surv_prob, [at])
        return float(bs[0])
    except Exception:
        return np.nan


def ici_at(yte_t, yte_e, surv_prob, at):
    S = np.asarray(surv_prob).ravel()
    n = len(yte_t)
    ok = (yte_t > at - 1e-9) | (yte_e > 0)
    if ok.sum() == 0:
        return np.nan
    obs = (yte_t > at - 1e-9).astype(float)
    return float(np.mean(np.abs(S[ok] - obs[ok])))


def survival_from_arrays(time, event):
    return Surv.from_arrays(event=np.asarray(event).astype(bool), time=time)
