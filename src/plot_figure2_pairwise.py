# -*- coding: utf-8 -*-
"""Replacement Figure 2 artifacts: pairwise Wilcoxon + Holm (no Nemenyi).

Two renders:
  Figure2_CD_diagram.png         : twin-panel rank dot plot with non-significant
                                   clique bars in a top strip.
  Figure2_pairwise_heatmap.png   : twin-panel lower-triangle Holm p-value heatmap.

Inputs: results/pairwise_wilcoxon_{complete,mnar60}.csv, task_matrix_{tag}.csv
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
ROOT = os.path.join(HERE, "..", "..")

DISPLAY = {"cox": "Cox", "cox_en": "Cox-EN", "deepsurv": "DeepSurv", "rsf": "RSF",
           "gru_plain": "GRU-plain", "gru": "GRU-D", "trans": "Transformer",
           "ddh": "DDH", "xgb": "XGBoost"}


def maximal_cliques(edge):
    nodes = sorted(edge)
    cliques = []

    def bron(r, p, x):
        if not p and not x:
            cliques.append(sorted(r)); return
        for v in list(p):
            bron(r + [v], p & edge[v], x & edge[v])
            p = p - {v}; x = x | {v}

    bron([], set(nodes), set())
    return [c for c in cliques if not any(set(c) < set(o) for o in cliques)]


def load(tag):
    pt = pd.read_csv(os.path.join(RES, f"pairwise_wilcoxon_{tag}.csv"))
    mat = pd.read_csv(os.path.join(RES, f"task_matrix_{tag}.csv"), index_col=[0, 1])
    ranks = mat.rank(axis=1, ascending=False).mean().sort_values()
    return pt, ranks


# ---------- render 1: rank dot + clique strip ----------
def rank_panel(ax, tag, title):
    pt, ranks = load(tag)
    models = list(ranks.index)
    ypos = {m: len(models) - 1 - i for i, m in enumerate(models)}
    edge = {m: set() for m in models}
    for _, r in pt.iterrows():
        if r.p_holm >= 0.05:
            edge[r.model_a].add(r.model_b); edge[r.model_b].add(r.model_a)
    cliques = [c for c in maximal_cliques(edge) if len(c) >= 2]
    cliques.sort(key=lambda c: ranks[c].iloc[0])

    n_lanes = len(cliques)
    top = len(models) - 1
    ax.set_xlim(1, 9)
    ax.set_ylim(-0.7, top + 0.55 * n_lanes + 0.5)
    ax.set_yticks([ypos[m] for m in models])
    ax.set_yticklabels([DISPLAY[m] for m in models], fontsize=11)
    ax.set_xticks(range(1, 10))
    ax.grid(axis="x", color="#dddddd", linewidth=0.8); ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.set_title(title, fontsize=13, loc="left", pad=10)

    for k, cl in enumerate(cliques):
        y = top + 0.55 * (n_lanes - k)
        lo, hi = ranks[cl].min(), ranks[cl].max()
        ax.plot([lo, hi], [y, y], color="#c4c4c4", linewidth=4, solid_capstyle="butt")
        for m in cl:
            ax.plot(ranks[m], y, "|", color="#c4c4c4", markersize=11, mew=2)

    for m in models:
        y = ypos[m]
        ax.plot(ranks[m], y, "o", color="black", markersize=9, zorder=3)
        ax.text(ranks[m] + 0.12, y, f"{ranks[m]:.2f}", va="center", fontsize=10)
    ax.set_xlabel("Mean rank (1 = best)", fontsize=11)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6))
rank_panel(ax1, "complete", "A. Complete data")
rank_panel(ax2, "mnar60", "B. 60% MNAR missingness")
fig.tight_layout(w_pad=3.0)
fig.savefig(os.path.join(ROOT, "Figure2_CD_diagram.png"), dpi=200,
            bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(RES, "Figure2_pairwise_linkage.png"), dpi=200,
            bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- render 2: lower-triangle Holm p heatmap ----------
def heat_panel(ax, tag, title):
    pt, ranks = load(tag)
    models = list(ranks.index)
    n = len(models)
    pmat = pd.DataFrame(np.nan, index=models, columns=models)
    for _, r in pt.iterrows():
        pmat.loc[r.model_a, r.model_b] = r.p_holm
        pmat.loc[r.model_b, r.model_a] = r.p_holm
    pmat = pmat.loc[models, models]

    ax.set_title(title, fontsize=13, loc="left", pad=10)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([DISPLAY[m] for m in models], rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels([DISPLAY[m] for m in models], fontsize=9)
    ax.invert_yaxis()
    for i, a in enumerate(models):
        for j, b in enumerate(models):
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#eeeeee"))
                continue
            if j > i:
                continue
            p = pmat.loc[a, b]
            if p < 0.05:
                color = "#2c7fb8" if p < 0.01 else "#7fcdbb"
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=color))
                ax.text(j, i, f"{p:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if p < 0.01 else "black")
            else:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           facecolor="white", edgecolor="#dddddd"))
                ax.text(j, i, "ns", ha="center", va="center", fontsize=8, color="#888888")
    ax.set_aspect("equal")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4))
heat_panel(ax1, "complete", "A. Complete data")
heat_panel(ax2, "mnar60", "B. 60% MNAR missingness")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(RES, "Figure2_pairwise_heatmap.png"), dpi=200,
            bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved Figure2 renders")
