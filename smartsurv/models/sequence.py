"""Sequence models over landmark history tensors.

* ``gru`` — GRU-D: value + observed-mask channel, GRU encoder, dropout, linear head.
* ``gru_plain`` — value-only GRU (mask channel dropped); isolates the mask design.
* ``ddh`` — landmark-adapted Dynamic-DeepHit: GRU encoder, per-interval discrete
  hazards over a grid covering (0, t0+h]; risk = 1 - S(t0+h).

All deep variants use 100 epochs, hidden 32, dropout 0.3, Adam 1e-3 / wd 1e-4,
two random seeds (``r*10+s``) averaged per split, matching the archived protocol.
"""
import numpy as np
import torch

from .. import config
from .base import SurvivalModel, TaskContext
from .registry import register


def _train_bce(model, x_tr, e_tr, epochs=config.DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = torch.tensor(e_tr.astype(float))
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), labels); loss.backward(); opt.step()
    model.eval()
    return model


class _GRU(torch.nn.Module):
    def __init__(self, n_feat, hidden=config.HIDDEN, dropout=config.DROPOUT):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.do = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(self.do(h[:, -1, :])).squeeze(-1)


@register("gru", family="sequence", role="main")
class GRUDModel(SurvivalModel):
    """GRU-D: concatenated value and missing-indicator channels."""

    def fit_sequence(self, ctx: TaskContext):
        Xs, Ms = ctx.seq
        inp = torch.cat([Xs, Ms], dim=2)
        yi = ctx.yevent[ctx.tr]
        self.input = inp
        self.models = []
        for s in range(config.N_SEED):
            m = _GRU(inp.shape[2])
            self.models.append(_train_bce(m, inp[ctx.tr], yi, seed=ctx.repeat * 10 + s))
        return self

    def risk_sequence(self, ctx: TaskContext) -> np.ndarray:
        with torch.no_grad():
            preds = [m(self.input[ctx.te]).numpy() for m in self.models]
        return np.mean(preds, axis=0)


@register("gru_plain", family="sequence", role="main")
class GruPlainModel(SurvivalModel):
    """Value-only GRU; no mask channel."""

    def fit_sequence(self, ctx: TaskContext):
        Xs, _ = ctx.seq
        yi = ctx.yevent[ctx.tr]
        self.input = Xs
        self.models = []
        for s in range(config.N_SEED):
            m = _GRU(Xs.shape[2])
            self.models.append(_train_bce(m, Xs[ctx.tr], yi, seed=ctx.repeat * 10 + s))
        return self

    def risk_sequence(self, ctx: TaskContext) -> np.ndarray:
        with torch.no_grad():
            preds = [m(self.input[ctx.te]).numpy() for m in self.models]
        return np.mean(preds, axis=0)


class _DDHNet(torch.nn.Module):
    def __init__(self, n_feat, hidden=config.HIDDEN, dropout=config.DROPOUT, K=config.DDH_K):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.do = torch.nn.Dropout(dropout)
        self.risk = torch.nn.Linear(hidden, K)

    def forward(self, x):
        h, _ = self.gru(x)
        z = self.do(h[:, -1, :])
        return torch.nn.functional.softplus(self.risk(z))


def _ddh_loss(lam, t, e, tau):
    cum = torch.cumsum(lam, dim=1)
    H = torch.cat([torch.zeros_like(cum[:, :1]), cum], dim=1)
    S = torch.exp(-H)
    tt = t.clamp(min=1e-6, max=float(tau[-1]) - 1e-6)
    j = torch.searchsorted(tau, tt, right=True).clamp(1, lam.shape[1]) - 1
    S_b = torch.gather(S, 1, j.unsqueeze(1)).squeeze(1)
    S_n = torch.gather(S, 1, (j + 1).clamp(max=lam.shape[1]).unsqueeze(1)).squeeze(1)
    prob_die = (S_b - S_n).clamp(min=1e-12)
    lik = torch.where(e > 0.5, prob_die, S_b.clamp(min=1e-12))
    return -torch.log(lik).mean()


def _train_ddh(model, X, yt, ye, tau, epochs=config.DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tt = torch.tensor(yt, dtype=torch.float32)
    ee = torch.tensor(ye.astype(float))
    ta = torch.tensor(tau, dtype=torch.float32)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = _ddh_loss(model(X), tt, ee, ta); loss.backward(); opt.step()
    model.eval()
    return model


def _ddh_risk(model, X, at, tau):
    with torch.no_grad():
        lam = model(X)
    at = min(at, float(tau[-1]))
    j = int(np.searchsorted(tau, at, side="right")) - 1
    H = lam[:, :j + 1].sum(1)
    return (1.0 - np.exp(-H.numpy()))


@register("ddh", family="sequence", role="main")
class DDHModel(SurvivalModel):
    """Landmark-adapted Dynamic-DeepHit (single-event)."""

    def fit_sequence(self, ctx: TaskContext):
        Xs, Ms = ctx.seq
        inp = torch.cat([Xs, Ms], dim=2)
        max_t = max(float(ctx.ytime[ctx.tr].max()), float(ctx.at))
        self.tau = np.linspace(0.0, max_t * 1.05, config.DDH_K + 1)
        self.input = inp
        self.models = []
        for s in range(config.N_SEED):
            m = _DDHNet(inp.shape[2])
            self.models.append(_train_ddh(m, inp[ctx.tr], ctx.ytime[ctx.tr],
                                          ctx.yevent[ctx.tr], self.tau,
                                          seed=ctx.repeat * 10 + s))
        return self

    def risk_sequence(self, ctx: TaskContext) -> np.ndarray:
        preds = [_ddh_risk(m, self.input[ctx.te], ctx.at, self.tau) for m in self.models]
        return np.mean(preds, axis=0)
