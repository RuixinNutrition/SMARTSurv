# -*- coding: utf-8 -*-
"""benchmark_ddh.py
Landmark-adapted Dynamic-DeepHit for the small-cohort high-missingness dynamic-risk benchmark.

Protocol identical to benchmark_deep2_multitask.py part=lm (SEED=2026, B=5 repeated splits,
fair fixed-setup: 100 epochs, hidden=32, dropout=0.3, two-seed averaging, no inner tuning),
but only the DDH sequence model is run, producing benchmark_ddh_lm.csv with the same
row schema (dataset, landmark, setting, mechanism, rate, model=ddh, auc).

"Landmark-adapted": at each landmark t0, the RNN encoder consumes the observed history up to
t0 (value + missing-indicator via seq_tensors) and a cause-specific network outputs discrete
per-interval hazards over a grid covering (0, t0+h]; the risk score for AUC is 1 - S(t0+h).
Single-event (no competing-risk) version, consistent with the discrete-landmark protocol.
"""
import os, numpy as np, pandas as pd, torch
from sksurv.util import Surv
from benchmark_pipeline import (load_pbc2, load_aids, load_heartvalve, load_csl, load_epileptic,
    build_landmark, inject_missing, impute_pair, drop_constant, seq_tensors, timed_auc, DATA_DIR)

SEED = 2026; B = 5; DL_EPOCHS = 100; N_SEED = 2; K = 8
torch.set_num_threads(4)


class DDH(torch.nn.Module):
    """Landmark-adapted Dynamic-DeepHit (single-event): GRU encoder + cause-specific discrete hazards."""
    def __init__(self, n_feat, hidden=32, dropout=0.3, K=8):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.do = torch.nn.Dropout(dropout)
        self.risk = torch.nn.Linear(hidden, K)      # cause-specific discrete hazard logits

    def forward(self, x):
        h, _ = self.gru(x)
        z = self.do(h[:, -1, :])
        return torch.nn.functional.softplus(self.risk(z))  # (B, K) per-interval hazard > 0


def ddh_loss(lam, t, e, tau):
    # tau: (K+1,) ascending boundaries with tau[0]=0. lam: (B,K) hazard over (tau_j, tau_{j+1}]
    cum = torch.cumsum(lam, dim=1)
    H = torch.cat([torch.zeros_like(cum[:, :1]), cum], dim=1)   # (B, K+1) cumulative hazard at boundaries
    S = torch.exp(-H)                                            # survival at boundaries
    tt = t.clamp(min=1e-6, max=float(tau[-1]) - 1e-6)
    j = torch.searchsorted(tau, tt, right=True).clamp(1, K) - 1  # interval index 0..K-1
    S_b = torch.gather(S, 1, j.unsqueeze(1)).squeeze(1)
    S_n = torch.gather(S, 1, (j + 1).clamp(max=K).unsqueeze(1)).squeeze(1)
    prob_die = (S_b - S_n).clamp(min=1e-12)
    lik = torch.where(e > 0.5, prob_die, S_b.clamp(min=1e-12))
    return -torch.log(lik).mean()


def train_ddh(model, X, yt, ye, tau, epochs=DL_EPOCHS, seed=0):
    torch.manual_seed(int(seed) % (2 ** 31))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tt = torch.tensor(yt, dtype=torch.float32); ee = torch.tensor(ye.astype(float))
    ta = torch.tensor(tau, dtype=torch.float32)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = ddh_loss(model(X), tt, ee, ta); loss.backward(); opt.step()
    model.eval()


def ddh_risk(model, X, at, tau):
    with torch.no_grad():
        lam = model(X)
    at = min(at, float(tau[-1]))
    j = int(np.searchsorted(tau, at, side='right')) - 1
    H = lam[:, :j + 1].sum(1)                     # cumulative hazard up to 'at'
    return (1.0 - np.exp(-H.numpy()))


def pred_ddh(data, t0, tr, te, ytr_t, ytr_e, mech, rate, rng, seed, at):
    Xs, Ms = seq_tensors(data, t0, mech, rate, rng)
    inp = torch.cat([Xs, Ms], dim=2)
    max_t = max(float(ytr_t.max()), float(at))
    tau = np.linspace(0.0, max_t * 1.05, K + 1)
    m = DDH(inp.shape[2], hidden=32)
    train_ddh(m, inp[tr], ytr_t, ytr_e, tau, seed=seed)
    return ddh_risk(m, inp[te], at, tau)


def run_cells(key, data, out):
    rows = []
    settings = [("full", "-", 0.0), ("missing", "MNAR", 0.4), ("missing", "MNAR", 0.6)]
    for t0 in data["landmarks"]:
        X, ytime, yevent, at_risk = build_landmark(data, t0)
        at = t0 + data["horizon"]
        idx = np.where(at_risk)[0]
        if len(idx) < 40:
            print(f"[{key}] t0={t0} at-risk={len(idx)} <40, skip", flush=True); continue
        cols_last = [c for c in X.columns if c.endswith("_last")]
        Xfull = X[cols_last + data["baseline"]].copy()
        for r in range(B):
            rng = np.random.default_rng(SEED + r)
            perm = rng.permutation(idx); cut = int(0.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
            ytr_t, ytr_e = ytime[tr], yevent[tr]
            surv_tr = Surv.from_arrays(event=ytr_e.astype(bool), time=ytr_t)
            surv_te = Surv.from_arrays(event=yevent[te].astype(bool), time=ytime[te])
            for (setting, mech, rate) in settings:
                seq_mech, seq_rate = (None, 0.0) if setting == "full" else (mech, rate)
                preds = [pred_ddh(data, t0, tr, te, ytr_t, ytr_e, seq_mech, seq_rate, rng,
                                  seed=r * 10 + s, at=at) for s in range(N_SEED)]
                auc = timed_auc(np.mean(preds, 0), surv_tr, surv_te, at)
                rows.append(dict(dataset=key, landmark=t0, setting=setting, mechanism=mech,
                                 rate=rate, model="ddh", auc=float(auc)))
            print(f"[{key}] t0={t0} repeat {r} done", flush=True)
        tmp = pd.DataFrame(rows); tmp.to_csv(out, index=False)
        print(f"[{key}] t0={t0}: saved {len(rows)} rows", flush=True)
    return rows


def part_lm():
    out = os.path.join(DATA_DIR, "benchmark_ddh_lm.csv")
    all_rows = []
    for key, loader in [("PBC2", load_pbc2), ("AIDS", load_aids), ("HEART", load_heartvalve),
                        ("CSL", load_csl), ("EPI", load_epileptic)]:
        all_rows += run_cells(key, loader(), out)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print("PART lm done:", len(all_rows), "rows ->", out)


if __name__ == "__main__":
    part_lm()
