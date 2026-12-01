"""Template for submitting a new survival model to the benchmark.

A third-party model only needs:

1. a class implementing the tabular or sequence interface;
2. the ``@register`` decorator with a unique name;
3. nothing else — the runner, splits, imputation, scaling and metrics are shared.

Tabular models receive scaled train arrays (``Xtr`` as a DataFrame, survival arrays
``ytr_t`` / ``ytr_e``) and score a test DataFrame. Sequence models read the cached
tensors from ``ctx.seq`` (``(X, mask)``) and index train / test through ``ctx.tr`` /
``ctx.te``.

Run after registering::

    smartsurv run --cohort PBC2 --model my_cox --out results/my_cox.csv
"""
import numpy as np

from smartsurv.models.base import SurvivalModel, TaskContext
from smartsurv.models.registry import register

# For a real model replace the placeholder below with your estimator.
# from lifelines import CoxPHFitter


@register("my_cox", family="tabular", role="supp")
class MyCox(SurvivalModel):
    """Example tabular arm: copy this class, swap in your model, keep the interface."""

    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        # self.m = CoxPHFitter(penalizer=0.01)
        # df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        # self.m.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        self.mean = Xtr.mean(axis=0).values  # placeholder: constant risk
        return self

    def risk(self, Xte) -> np.ndarray:
        # return self.m.predict_partial_hazard(Xte[self.cols]).values
        return np.zeros(len(Xte))


@register("my_seq", family="sequence", role="supp")
class MySequence(SurvivalModel):
    """Example sequence arm: value+mask tensors are cached in ``ctx.seq``."""

    def fit_sequence(self, ctx: TaskContext):
        Xs, Ms = ctx.seq  # (n, max_len, nf) each
        self.Xs, self.Ms = Xs, Ms
        return self

    def risk_sequence(self, ctx: TaskContext) -> np.ndarray:
        # placeholder: mean observed value as risk score
        obs = self.Xs[ctx.te]
        return obs.mean(axis=(1, 2)).numpy()
