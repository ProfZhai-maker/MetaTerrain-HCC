"""FigS9 v2: cross-cancer unmixing + leakage-free method benchmark."""
from __future__ import annotations


import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from mtconfig import load

CFG = load()
A2 = CFG.work / "A2_pancancer_xenium_benchmark"
FIG = A2 / "figures"; FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 7.2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 7.2,
                     "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.0,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight"})
C = {"petrol": "#2B5B6C", "teal": "#33658A", "ochre": "#F6AE2D", "terracotta": "#B84A2C",
     "grey": "#B0B7BC", "sand": "#E8D5B7"}
STRAT = ["Raw_LD", "Raw_FAO", "DIFF", "Grid_400um_NMI", "MetaTerrain_NMI", "MetaTerrain_R"]
SCOL = {"Raw_LD": "#8C6D46", "Raw_FAO": "#B0A08C", "DIFF": C["ochre"],
        "Grid_400um_NMI": C["grey"], "MetaTerrain_NMI": C["terracotta"], "MetaTerrain_R": C["petrol"]}

U = pd.read_csv(A2 / "tables/tables_A2__pancancer_unmixing.tsv", sep="\t")
B = pd.read_csv(A2 / "tables/tables_A2__method_benchmark_orth.tsv", sep="\t")
V = pd.read_csv(A2 / "tables/tables_A2__visium_orth_supplement.tsv", sep="\t")
P80 = B[B.threshold == "P80"]

fig = plt.figure(figsize=(7.4, 6.8))
gs = fig.add_gridspec(3, 6, hspace=0.75, wspace=0.55, height_ratios=[1, 0.85, 0.95])

# ---- a stacked variance
ax = fig.add_subplot(gs[0, :3])
dss = ["PRAD", "OVCA"]
x = np.arange(len(dss)); w = 0.55
vc = [U[(U.dataset == d) & (U.metric == "NMI")].varC_frac.iloc[0] for d in dss]
vr = [U[(U.dataset == d) & (U.metric == "NMI")].varR_frac.iloc[0] for d in dss]
cv = [U[(U.dataset == d) & (U.metric == "NMI")].two_cov_frac.iloc[0] for d in dss]
ax.bar(x, vc, w, color=C["teal"], label="Var(C) composition")
ax.bar(x, vr, w, bottom=vc, color=C["terracotta"], label="Var(R) residual")
ax.bar(x, np.clip(cv, 0, None), w, bottom=np.array(vc) + np.array(vr), color=C["ochre"], label="2Cov(C,R)")
for i, d in enumerate(dss):
    r2 = U[(U.dataset == d) & (U.metric == "NMI")].r2_comp.iloc[0]
    ax.text(i, 1.02, f"R²$_{{comp}}$ = {r2:.3f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(dss); ax.set_ylim(0, 1.12); ax.set_ylabel("share of Var(Y)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=3, frameon=False, fontsize=5.8)
ax.set_title("a  NMI variance decomposition", loc="left", pad=26)

# ---- b Moran / LOO
ax = fig.add_subplot(gs[0, 3:])
mi = [U[(U.dataset == d) & (U.metric == "NMI")].moran_I.iloc[0] for d in dss]
lr = [U[(U.dataset == d) & (U.metric == "NMI")].loo_r.iloc[0] for d in dss]
xx = np.arange(len(dss))
ax.bar(xx - 0.19, mi, 0.36, color=C["petrol"], label="Moran's I")
ax.bar(xx + 0.19, lr, 0.36, color=C["ochre"], label="LOO r")
for i in range(len(dss)):
    ax.text(xx[i] - 0.19, mi[i] + 0.02, f"{mi[i]:.2f}", ha="center", fontsize=5.6)
    ax.text(xx[i] + 0.19, lr[i] + 0.02, f"{lr[i]:.2f}", ha="center", fontsize=5.6)
ax.set_xticks(xx); ax.set_xticklabels(dss); ax.set_ylim(0, 1.08)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=2, frameon=False, fontsize=5.8)
ax.set_title("b  residual spatial structure", loc="left", pad=26)

# ---- c AUROC grouped bars
ax = fig.add_subplot(gs[1, :])
sets = ["OVCA", "PRAD", "HCC_24", "HCC_31", "HCC_6", "HCC_11"]
bw = 0.13
for i, s in enumerate(STRAT):
    vals = [P80[(P80.dataset == d) & (P80.strategy == s)].auroc.mean() for d in sets]
    ax.bar(np.arange(len(sets)) + (i - 2.5) * bw, vals, bw, color=SCOL[s], label=s.replace("_", " "))
ax.axhline(0.5, color="k", ls="--", lw=0.5)
ax.set_xticks(range(len(sets))); ax.set_xticklabels(sets)
ax.set_ylabel("AUROC (mac_c3$_{orth}$ high vs rest)")
ax.set_ylim(0.35, 0.8)
ax.legend(ncol=6, frameon=False, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, 1.28))
ax.set_title("c  leakage-free LAM discrimination (P80)", loc="left", pad=24)

# ---- d partial rho grouped bars
ax = fig.add_subplot(gs[2, :4])
for i, s in enumerate(STRAT):
    vals = [P80[(P80.dataset == d) & (P80.strategy == s)].rho_partial.mean() for d in sets]
    ax.bar(np.arange(len(sets)) + (i - 2.5) * bw, vals, bw, color=SCOL[s])
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(sets))); ax.set_xticklabels(sets)
ax.set_ylabel("partial ρ (composition-adjusted)")
ax.set_title("d  composition-adjusted association", loc="left")
ax.set_ylim(-0.2, 0.2)

# ---- e Visium supplement
ax = fig.add_subplot(gs[2, 4:])
med = [V[V.strategy == s].rho_partial.median() for s in ["Raw_LD", "Raw_FAO", "DIFF", "MetaTerrain_NMI"]]
pos = [int((V[V.strategy == s].rho_partial > 0).sum()) for s in ["Raw_LD", "Raw_FAO", "DIFF", "MetaTerrain_NMI"]]
cols = [SCOL[s] for s in ["Raw_LD", "Raw_FAO", "DIFF", "MetaTerrain_NMI"]]
ax.barh(range(4), med, color=cols)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(range(4))
ax.set_yticklabels([f"Raw LD\n({pos[0]}/16+)", f"Raw FAO\n({pos[1]}/16+)",
                    f"DIFF\n({pos[2]}/16+)", f"MT NMI\n({pos[3]}/16+)"], fontsize=5.4)
ax.set_xlabel("median partial ρ (Visium, n=16)")
ax.set_title("e  whole-transcriptome check", loc="left")

fig.text(0.01, 0.005, "SpatialFusion (OVCA/PRAD) + private HCC Xenium; orthogonal mac_c3 score excludes PLIN2/LD/FAO genes.",
         fontsize=5.2, color="#444444")
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"FigS9_CrossCancer_Xenium_and_Method_Benchmark.{ext}")
print("figure written")
