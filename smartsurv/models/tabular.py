"""Tabular survival models migrated from the archived benchmark scripts.

Hyperparameters are fixed (no inner tuning), matching the main nine-model protocol:
Cox penalizer 0.01; elastic-net Cox penalizer 0.1 / l1 0.5; RSF 200 trees; XGBoost
200 rounds; DeepSurv / Transformer two-layer MLP vs feature-token Transformer,
hidden 32, dropout 0.3, 100 epochs, two random seeds averaged per split.
"""
import numpy as np
import pandas as pd
import torch
from lifelines import (CoxPHFitter, WeibullAFTFitter, LogNormalAFTFitter,
                       LogLogisticAFTFitter)
from sksurv.ensemble import (RandomSurvivalForest, GradientBoostingSurvivalAnalysis,
                              ExtraSurvivalTrees)
from sksurv.util import Surv
import xgboost as xgb

from .. import config
from ..protocol import drop_constant
from .base import SurvivalModel, TaskContext
from .registry import register


def _train_dl(model, x_tr, e_tr, epochs=config.DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = torch.tensor(e_tr.astype(float))
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), labels); loss.backward(); opt.step()
    model.eval()
    return model


class _DeepTabular(SurvivalModel):
    """Shared two-seed averaging for DeepSurv / Transformer."""

    def _build(self, in_dim):
        raise NotImplementedError

    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        Xtr_arr = Xtr.astype(float).values
        x_tr = torch.tensor(Xtr_arr, dtype=torch.float32)
        self.models = []
        for s in range(config.N_SEED):
            seed = ctx.repeat * 10 + s
            m = self._build(Xtr_arr.shape[1])
            self.models.append(_train_dl(m, x_tr, ytr_e, seed=seed))
        return self

    def risk(self, Xte) -> np.ndarray:
        x_te = torch.tensor(Xte[self.cols].astype(float).values, dtype=torch.float32)
        with torch.no_grad():
            preds = [m(x_te).numpy() for m in self.models]
        return np.mean(preds, axis=0)


@register("cox", family="tabular", role="main")
class CoxModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        self.c = CoxPHFitter(penalizer=config.COX_PENALIZER)
        self.c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        return self

    def risk(self, Xte) -> np.ndarray:
        return self.c.predict_partial_hazard(Xte[self.cols]).values


@register("cox_en", family="tabular", role="main")
class CoxENModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
        self.c = CoxPHFitter(penalizer=config.ENET_PENALIZER, l1_ratio=config.ENET_L1)
        self.c.fit(df, duration_col="_t", event_col="_e", show_progress=False)
        return self

    def risk(self, Xte) -> np.ndarray:
        return self.c.predict_partial_hazard(Xte[self.cols]).values


@register("rsf", family="tabular", role="main")
class RSFModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        self.m = RandomSurvivalForest(
            n_estimators=config.RSF_N_TREES, min_samples_split=config.RSF_MIN_SPLIT,
            min_samples_leaf=config.RSF_MIN_LEAF, random_state=config.SEED, n_jobs=4)
        self.m.fit(Xtr.astype(float).values,
                   Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
        return self

    def risk(self, Xte) -> np.ndarray:
        return self.m.predict(Xte[self.cols].astype(float).values)


@register("xgb", family="tabular", role="main")
class XGBModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        d = xgb.DMatrix(Xtr.astype(float).values, label=ytr_t)
        d.set_weight(ytr_e.astype(float))
        self.m = xgb.train(config.XGB_PARAMS, d, num_boost_round=config.XGB_ROUNDS)
        return self

    def risk(self, Xte) -> np.ndarray:
        # Raw Cox margin: ranking is identical to exp(margin) when finite, and avoids
        # overflow on larger cohorts where the exponentiated risk exceeds float range.
        return self.m.predict(xgb.DMatrix(Xte[self.cols].astype(float).values),
                              output_margin=True)


class _DeepSurvNet(torch.nn.Module):
    def __init__(self, in_dim, hidden=config.HIDDEN, dropout=config.DROPOUT):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


@register("deepsurv", family="tabular", role="main")
class DeepSurvModel(_DeepTabular):
    def _build(self, in_dim):
        return _DeepSurvNet(in_dim)


class _TransSurvNet(torch.nn.Module):
    def __init__(self, n_feat, hidden=config.HIDDEN, dropout=config.DROPOUT,
                 nhead=4, nlayer=1):
        super().__init__()
        self.proj = torch.nn.Linear(1, hidden)
        layer = torch.nn.TransformerEncoderLayer(
            hidden, nhead, dim_feedforward=hidden * 2, dropout=dropout, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, nlayer)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        t = torch.relu(self.proj(x.unsqueeze(-1)))
        h = self.enc(t)
        return self.head(h.mean(1)).squeeze(-1)


@register("trans", family="tabular", role="main")
class TransModel(_DeepTabular):
    def _build(self, in_dim):
        return _TransSurvNet(in_dim)


# ---------------- supplementary arms (not in the main ranking) ----------------

def _aft_factory(name, fitter):
    class _AFT(SurvivalModel):
        def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
            self.cols = list(Xtr.columns)
            df = Xtr.copy(); df["_t"] = ytr_t; df["_e"] = ytr_e
            self.m = fitter()
            self.m.fit(df, duration_col="_t", event_col="_e", show_progress=False)
            return self

        def risk(self, Xte) -> np.ndarray:
            return (-self.m.predict_expectation(Xte[self.cols]).values)

    register(name, family="tabular", role="supp")(_AFT)


_aft_factory("aft_weibull", WeibullAFTFitter)
_aft_factory("aft_lognormal", LogNormalAFTFitter)
_aft_factory("aft_loglogistic", LogLogisticAFTFitter)


@register("sksurv_gbm", family="tabular", role="supp")
class GBMModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        self.m = GradientBoostingSurvivalAnalysis(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=config.SEED)
        self.m.fit(Xtr.astype(float).values,
                   Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
        return self

    def risk(self, Xte) -> np.ndarray:
        return self.m.predict(Xte[self.cols].astype(float).values)


@register("extra_trees", family="tabular", role="supp")
class ExtraTreesModel(SurvivalModel):
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext):
        self.cols = list(Xtr.columns)
        self.m = ExtraSurvivalTrees(
            n_estimators=config.RSF_N_TREES, min_samples_split=config.RSF_MIN_SPLIT,
            min_samples_leaf=config.RSF_MIN_LEAF, random_state=config.SEED, n_jobs=4)
        self.m.fit(Xtr.astype(float).values,
                   Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t))
        return self

    def risk(self, Xte) -> np.ndarray:
        return self.m.predict(Xte[self.cols].astype(float).values)
