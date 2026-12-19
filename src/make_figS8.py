"""FigS8: paired ST + SM biochemical validation (real data)."""
from __future__ import annotations


import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from mtconfig import load

CFG = load()
A1 = CFG.work / "A1_st_sm_validation"
FIG = A1 / "figures"; FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 7.2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 7.2,
                     "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.2,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight"})
TERRA = ["#2F4858", "#33658A", "#86BBD8", "#F6AE2D", "#F26419", "#B23A48"]
CMAP = LinearSegmentedColormap.from_list("terra", ["#2F4858", "#86BBD8", "#F1E3D3", "#F6AE2D", "#B23A48"])

PROG = ["glycolysis", "gluconeogenesis", "pentose_phosphate", "tca_cycle", "fatty_acid_oxidation",
        "lipid_droplet", "membrane_lipid_remodeling", "glutamine_metabolism", "glutathione_metabolism"]
SHORT = ["Gly", "Gng", "PPP", "TCA", "FAO", "LD", "MLip", "Gln", "GSH"]

st = pd.read_csv(A1 / "tables/A1_spot_table.tsv", sep="\t")
U = pd.read_csv(A1 / "tables/tables_A1__unmixing_summary.tsv", sep="\t")
C = pd.read_csv(A1 / "tables/tables_A1__st_sm_biochemical_concordance.tsv", sep="\t")
TOP = pd.read_csv(A1 / "tables/tables_A1__top_metabolites_per_sample.tsv", sep="\t")

fig = plt.figure(figsize=(7.09, 7.4))
gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.45], hspace=0.42, wspace=0.35)

# a) 9x9 collinearity
ax = fig.add_subplot(gs[0, 0])
R = st[PROG].corr(method="spearman").to_numpy()
im = ax.imshow(R, cmap=CMAP, vmin=-1, vmax=1)
ax.set_xticks(range(9)); ax.set_xticklabels(SHORT, rotation=90, fontsize=5.6)
ax.set_yticks(range(9)); ax.set_yticklabels(SHORT, fontsize=5.6)
ax.set_title("a  9-channel collinearity", loc="left", fontsize=7.6)
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

def spatial(ax, col, title, cmap=CMAP, sym=False):
    v = st[col].to_numpy(float)
    lim = np.nanpercentile(np.abs(v), 98) if sym else None
    sc = ax.scatter(st.x, -st.y, c=v, s=1.6, cmap=cmap,
                    vmin=-lim if sym else np.nanpercentile(v, 2), vmax=lim if sym else np.nanpercentile(v, 98))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, loc="left")
    fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01)
    return sc

spatial(fig.add_subplot(gs[0, 1]), "NMI", "b  NMI(LD–FAO), ST")
spatial(fig.add_subplot(gs[0, 2]), "R_NMI", "c  residual R (NMI)", sym=True)
spatial(fig.add_subplot(gs[0, 3]), "MS_axis", "d  MS lipid-vs-FAO axis", sym=True)

# e) variance decomposition
ax = fig.add_subplot(gs[1, :2])
mets = ["FAO", "LD", "DIFF", "NMI"]
x = np.arange(len(mets)); w = 0.26
vc = np.array([U.loc[U.metric == m, "varC_frac"].iloc[0] for m in mets])
vr = np.array([U.loc[U.metric == m, "varR_frac"].iloc[0] for m in mets])
cv = np.array([U.loc[U.metric == m, "two_cov_frac"].iloc[0] for m in mets])
ax.bar(x, vc, width=0.6, color="#33658A", label="Var(C) composition")
ax.bar(x, vr, bottom=vc, width=0.6, color="#F26419", label="Var(R) residual")
ax.bar(x, np.clip(cv, 0, None), bottom=vc + vr, width=0.6, color="#F6AE2D", label="2Cov(C,R)")
ax.set_ylim(0, 1.15)
ax.set_xticks(x); ax.set_xticklabels(mets); ax.set_ylabel("share of Var(Y)")
ax.legend(frameon=False, ncol=3, fontsize=5.6, loc="lower center", bbox_to_anchor=(0.5, 1.02))
ax.set_title("e  variance decomposition (1,914 spots)", loc="left", pad=16)
ax.text(0.01, 0.95, "composition proxy = marker-score softmax (no external reference)", transform=ax.transAxes,
        fontsize=5.2, va="top")

# f) MS concordance
ax = fig.add_subplot(gs[1, 2:])
Cc = C.copy()
labels = [c.replace("MS_axis_vs_", "") for c in Cc.contrast]
cols = [TERRA[4] if p < 0.05 else "#B0B7BC" for p in Cc.block_perm_p]
ax.barh(range(len(Cc)), Cc.rho, color=cols)
xmax = max(abs(Cc.rho).max(), 0.05)
ax.set_xlim(-xmax * 1.55, xmax * 1.55)
for i, r in enumerate(Cc.itertuples()):
    ax.text(np.sign(r.rho) * (xmax * 1.06), i, f"P={r.block_perm_p:.3f}", fontsize=5.4, va="center",
            ha="left" if r.rho >= 0 else "right")
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(range(len(Cc))); ax.set_yticklabels(labels, fontsize=5.8)
ax.margins(y=0.25)
ax.set_xlabel("Spearman ρ (block-permutation P)")
ax.set_title("f  physical MS axis vs ST metrics", loc="left")

# g) top positive + top negative m/z with putative annotations
ANN = {
 426.3577: "CAR 18:1 [M+H]+", 319.0915: "unassigned 319.09", 424.3420: "CAR 18:2 [M+H]+",
 398.3263: "CAR 16:1 [M+H]+", 258.1099: "GPC [M+H]+", 400.3421: "CAR 16:0 [M+H]+",
 175.1189: "Arg [M+H]+", 104.0710: "GABA/DMG [M+H]+", 133.0973: "Orn [M+H]+",
 291.0700: "Inosine [M+Na]+", 147.1129: "Lys [M+H]+", 130.0865: "Pipecolate [M+H]+",
 277.0894: "unassigned 277.09", 112.0870: "Histamine [M+H]+", 156.0769: "His [M+H]+",
 116.0708: "Pro [M+H]+", 137.0458: "Hypoxanthine [M+H]+", 169.0585: "Gln [M+Na]+",
 871.7132: "TG 50:1 [M+K]+", 869.6984: "TG 50:2 [M+K]+", 307.0438: "Inosine [M+K]+ (-0.32 ppm)",
}
pos = TOP[TOP.rho_partial_R > 0].head(6)
neg = TOP[TOP.rho_partial_R < 0].head(14)
g = pd.concat([pos, neg])
lbl = [f"{m:.4f}" for m in g.mz]
cols_g = [TERRA[5] if r > 0 else "#2B5B6C" for r in g.rho_partial_R]
ax = fig.add_subplot(gs[2, :])
ax.barh(range(len(g))[::-1], g.rho_partial_R, color=cols_g)
ax.set_yticks(range(len(g))[::-1]); ax.set_yticklabels(lbl, fontsize=5.0)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("partial Spearman ρ with R (controlling MB + composition)")
ax.set_title("g  Top positive & negative m/z features (all spatial-block P ≤ 0.015; putative <3 ppm)", loc="left")
ax.set_xlim(min(g.rho_partial_R.min() * 1.35, -0.05), max(g.rho_partial_R.max() * 1.35, 0.05))
for i, (r, p_, m) in enumerate(zip(g.rho_partial_R, g.block_perm_p, g.mz)):
    ann = ANN.get(round(m, 4), "unassigned")
    ax.text(r + (0.012 if r > 0 else -0.012), len(g) - 1 - i, f"{ann}  P={p_:.3f}",
            fontsize=4.2, va="center", ha="left" if r > 0 else "right")
ax.set_xlim(min(g.rho_partial_R.min() * 1.9, -0.05), max(g.rho_partial_R.max() * 1.9, 0.05))

fig.text(0.01, 0.005, "SpatialMETA Y7_T (ccRCC): 1,914 spots; ST Visium 36,404 genes; MALDI-MSI 1,299 m/z. Real data, no simulation.",
         fontsize=5.4, color="#444444")
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"FigS8_Paired_ST_SM_Biochemical_Validation.{ext}")
print("figure written")
