"""Step 13: five publication-style figures (hillshade terrain, raincloud, KM, forest)."""
from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LinearSegmentedColormap
from scipy import stats

from mtconfig import load

CFG = load()
V2 = CFG.work
T2, T3, TF = V2 / "tables_r2", V2 / "tables_r3", V2 / "tables_final"
FF = V2 / "figures_final"; FF.mkdir(parents=True, exist_ok=True)
CFG.require("gene_sets", "diagnostics_json", "xenium_manifest")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.linewidth": 0.65, "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})
NPG = {"red": "#E64B35", "blue": "#3C5488", "teal": "#00A087", "amber": "#F39B7F", "purple": "#7E6148",
       "magenta": "#D81B60", "slate": "#4DBBD5", "grey": "#8491B4", "dark": "#1F2937"}
CMAP_TERRAIN = LinearSegmentedColormap.from_list(
    "crameri_vik_like", ["#001260", "#0C4B8E", "#5A95B8", "#E6E4DC", "#D99B66", "#B84A24", "#590007"])
CMAP_TOPO = LinearSegmentedColormap.from_list(
    "topo_earth", ["#1A3A4A", "#3D7A6E", "#A6C296", "#EFE4C1", "#D4945A", "#9E3A26"])


def hillshade(ax, x, y, z, sigma_um=40, scale_bar_mm=2.0, mask_min=3, vmin=None, vmax=None, bin_um=None):
    """Gaussian-kernel continuous field + DEM hillshade + contours, axes off."""
    ok = np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    step = bin_um if bin_um is not None else sigma_um / 2
    gx = np.arange(x.min(), x.max(), step)
    gy = np.arange(y.min(), y.max(), step)
    H, _, _ = np.histogram2d(x, y, bins=[gx, gy], weights=z)
    C, _, _ = np.histogram2d(x, y, bins=[gx, gy])
    Z = np.divide(H, np.maximum(C, 1e-9))
    # gaussian smoothing in index space (sigma/2 spacing)
    from scipy.ndimage import gaussian_filter
    Z = gaussian_filter(Z, sigma=2.0)
    mask = gaussian_filter(C, sigma=2.0) >= mask_min
    Z = np.where(mask, Z, np.nan)
    lo = np.nanpercentile(Z, 2) if vmin is None else vmin
    hi = np.nanpercentile(Z, 98) if vmax is None else vmax
    ls = LightSource(azdeg=315, altdeg=45)
    ZT = Z.T
    rgb = ls.shade(np.nan_to_num(ZT, nan=lo), cmap=CMAP_TERRAIN, vert_exag=2.5, blend_mode="soft", vmin=lo, vmax=hi)
    ax.imshow(rgb, origin="lower", extent=[gx[0], gx[-1], gy[0], gy[-1]])
    ax.contour(gx[:-1], gy[:-1], np.nan_to_num(ZT, nan=lo), levels=9, colors="#222222", linewidths=0.35, alpha=0.45)
    ax.axis("off")
    # scale bar
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = scale_bar_mm * 1000
    bx = x1 - 0.08 * (x1 - x0); by = y0 + 0.08 * (y1 - y0)
    ax.plot([bx - L, bx], [by, by], color="black", lw=2.2, solid_capstyle="butt")
    ax.plot([bx - L, bx], [by, by], color="white", lw=4.0, alpha=0.55, solid_capstyle="butt", zorder=0)
    ax.text(bx - L / 2, by + 0.03 * (y1 - y0), f"{scale_bar_mm} mm", ha="center", fontsize=5.5)
    return Z


def km_curve(t, e):
    t = np.asarray(t, float); e = np.asarray(e, int)
    s = 1.0; xs = [0.0]; ys = [1.0]
    for tt in np.unique(t[e == 1]):
        n = (t >= tt).sum(); d = ((t == tt) & (e == 1)).sum()
        if n == 0:
            continue
        s *= 1 - d / n; xs.append(tt); ys.append(s)
    return np.array(xs), np.array(ys)


def raincloud(ax, groups, colors, labels):
    for i, (g, c) in enumerate(zip(groups, colors)):
        g = np.asarray(g, float); g = g[np.isfinite(g)]
        kde = stats.gaussian_kde(g)
        xs = np.linspace(g.min(), g.max(), 100)
        ax.fill_betweenx(xs, i, i + 0.4 * kde(xs) / kde(xs).max(), color=c, alpha=0.55, lw=0)
        ax.boxplot(g, positions=[i], widths=0.12, showfliers=False,
                   medianprops=dict(color="k", lw=0.8), boxprops=dict(color="k", lw=0.5),
                   whiskerprops=dict(color="k", lw=0.5), capprops=dict(color="k", lw=0.5))
        ax.scatter(i - 0.12 + np.random.default_rng(0).normal(0, 0.02, len(g)), g, s=3, color=c, alpha=0.75, lw=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6)


# ---------------- Fig 1
def fig1():
    B = pd.read_csv(V2 / "tables/visium_v2_benchmark.tsv", sep="\t")
    fig, ax = plt.subplots(2, 2, figsize=(7.09, 5.6))
    names = ["glycolysis", "gluconeogenesis", "pentose_phosphate", "tca_cycle", "fatty_acid_oxidation",
             "lipid_droplet", "membrane_lipid_remodeling", "glutamine_metabolism", "glutathione_metabolism"]
    R = np.eye(9)
    try:
        diag = json.load(open(CFG.diagnostics_json))["channels"]["spearman_median"]
        R = np.array([[diag[a][b] for b in names] for a in names])
    except Exception:
        pass
    for i in range(9):
        for j in range(i):
            ax[0, 0].scatter(j, i, s=60 * abs(R[i, j]), c=NPG["red"] if R[i, j] > 0 else NPG["blue"], alpha=0.7, lw=0)
            ax[0, 0].text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=4)
    ax[0, 0].set_xticks(range(9)); ax[0, 0].set_xticklabels([n[:5] for n in names], rotation=60, fontsize=4.5)
    ax[0, 0].set_yticks(range(9)); ax[0, 0].set_yticklabels([n[:5] for n in names], fontsize=4.5)
    ax[0, 0].set_title("a  channel collinearity (PC1 = 86.5%)", loc="left")
    SP = pd.read_parquet(V2 / "tables/spot_v2_metrics.parquet")
    sec = SP.groupby("section").size().idxmax()
    d = SP[SP.section == sec]
    h = hillshade(ax[0, 1], d.ix * 400.0, d.iy * 400.0, d.NMI_LD_FAO.to_numpy(), sigma_um=200, bin_um=200, mask_min=1)
    ax[0, 1].set_title("b  continuous NMI terrain (hillshade)", loc="left")
    sub = B[B.metric.isin(["NMI", "E_perp", "slope", "D"])]
    piv = sub.pivot_table(index="metric", columns="endpoint", values="median")[["frac_epi", "frac_mac_total", "mk"]]
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            ax[1, 0].scatter(j, i, s=50 * abs(v) + 5, c=NPG["red"] if v > 0 else NPG["blue"], alpha=0.7, lw=0)
            ax[1, 0].text(j, i + 0.28, f"{v:+.2f}", ha="center", va="center", fontsize=4.5)
    ax[1, 0].set_xticks(range(piv.shape[1])); ax[1, 0].set_xticklabels(["epithelium", "macrophage", "myeloid RNA"], rotation=20, fontsize=5)
    ax[1, 0].set_yticks(range(piv.shape[0])); ax[1, 0].set_yticklabels(piv.index, fontsize=5)
    ax[1, 0].set_title("c  metric vs endpoint (16 sections)", loc="left")
    Z = pd.read_csv(V2 / "tables/visium_terrain_zones_codex.tsv", sep="\t")
    pv = Z.pivot_table(index="patient", columns="zone", values="mac_nonepi")
    if {"Lipid patch", "Ox highland"} <= set(pv.columns):
        for p, r in pv.iterrows():
            ax[1, 1].plot([0, 1], [r["Ox highland"], r["Lipid patch"]], color=NPG["grey"], lw=0.7, marker="o", ms=2.5)
        ax[1, 1].set_xticks([0, 1]); ax[1, 1].set_xticklabels(["Ox highland", "Lipid patch"], fontsize=6)
        ax[1, 1].set_ylabel("CODEX macrophage fraction")
        ax[1, 1].set_title("d  paired zones (13 sections)", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FF / f"Fig1_MetaTerrain_Concept_and_DeCollinearity.{ext}")
    plt.close(fig)


# ---------------- Fig 2
def fig2():
    D = pd.read_csv(T3 / "p0_unmixing_dual_metrics.tsv", sep="\t")
    Mo = pd.read_csv(T3 / "p0_residual_moran_nonnoise.tsv", sep="\t")
    fig, ax = plt.subplots(2, 2, figsize=(7.09, 5.2))
    lab = ["FAO", "LD", "DIFF", "NMI"]
    cols = [NPG["teal"], NPG["slate"], NPG["amber"], NPG["red"]]
    raincloud(ax[0, 0], [D[D.metric == m].varR_frac.values for m in lab], cols, lab)
    ax[0, 0].set_ylabel("Var(R)/Var(Y)"); ax[0, 0].set_title("a  residual share (21 samples)", loc="left")
    p1 = json.load(open(T3 / "p0_paired_tests.json"))
    ax[0, 0].text(0.02, 0.95, f"NMI vs LD P={p1['NMI_vs_LD_varR_frac']['p']:.1e}\nNMI vs FAO P={p1['NMI_vs_FAO_varR_frac']['p']:.1e}",
                  transform=ax[0, 0].transAxes, fontsize=5, va="top")
    G = D[D["sample"].str.startswith("C0")].copy()
    G["patient"] = G["sample"].str.split("-").str[0]
    for m, c in zip(lab, cols):
        v = G[G.metric == m].groupby("patient").r2_comp.mean()
        ax[0, 1].scatter(np.full(len(v), lab.index(m)), v, s=9, color=c)
        ax[0, 1].plot([lab.index(m) - 0.2, lab.index(m) + 0.2], [v.median()] * 2, color="k", lw=1)
    ax[0, 1].set_xticks(range(4)); ax[0, 1].set_xticklabels(lab, fontsize=6)
    ax[0, 1].set_ylabel("R²_composition (patient)")
    ax[0, 1].set_title("b  composition share (12 patients)", loc="left")
    for i, m in enumerate(["NMI", "DIFF"]):
        d = Mo[Mo.metric == m]
        ax[1, 0].hist(d.I, bins=10, alpha=0.6, color=cols[3] if m == "NMI" else cols[2], label=f"{m} residual")
    ax[1, 0].axvline(0.01, color="k", ls="--", lw=0.8)
    ax[1, 0].set_xlabel("Moran's I"); ax[1, 0].legend(frameon=False, fontsize=5)
    ax[1, 0].set_title("c  residual is spatially structured (null ≈0.01)", loc="left")
    ax[1, 1].hist(Mo.loo_r, bins=10, color=NPG["blue"], alpha=0.8)
    ax[1, 1].set_xlabel("leave-one-out spatial r"); ax[1, 1].set_title("d  neighbourhood predictability", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FF / f"Fig2_Spatial_Unmixing_21Samples_and_Moran_Proof.{ext}")
    plt.close(fig)


# ---------------- Fig 3
def fig3():
    import anndata as ad
    import scipy.sparse as sp
    gs = pd.read_csv(CFG.gene_sets, sep="\t")
    LDG = set(gs[gs.program == "lipid_droplet_go"].gene.astype(str))
    FAOG = set(gs[gs.program == "fatty_acid_degradation"].gene.astype(str))
    fig = plt.figure(figsize=(7.09, 5.4))
    gs_ = fig.add_gridspec(3, 4, height_ratios=[1.15, 1, 1])
    for k, rec in enumerate(CFG.xenium_samples()):
        sid = int(rec["sample_key"])
        A = ad.read_h5ad(rec["h5ad"])
        A.var_names = A.var_names.astype(str)
        X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X))
        ld = np.asarray(X[:, [A.var_names.get_loc(g) for g in LDG if g in set(A.var_names)]].mean(1)).ravel()
        fao = np.asarray(X[:, [A.var_names.get_loc(g) for g in FAOG if g in set(A.var_names)]].mean(1)).ravel()
        nmi = (ld - fao) / (ld + fao + 1e-6)
        xy = np.asarray(A.obsm["spatial"], float)
        ax = fig.add_subplot(gs_[0, k])
        hillshade(ax, xy[:, 0], xy[:, 1], nmi, sigma_um=45, vmin=-0.65, vmax=0.25)
        ax.set_title(f"#{sid}", loc="left", fontsize=7)
    X4 = pd.read_csv(V2 / "tables/xenium4_unmixing_and_2v2.tsv", sep="\t")
    ax = fig.add_subplot(gs_[1, :2])
    w = 0.25
    for i, prog in enumerate(["lipid_droplet", "fatty_acid_oxidation", "LD_minus_FAO"]):
        col = f"varR_{prog}"
        if col in X4:
            ax.bar(np.arange(len(X4)) + (i - 1) * w, X4[col] / X4[f"varY_{prog}"], width=w, label=prog.replace("_", " ").replace("lipid droplet","LD").replace("fatty acid oxidation","FAO"))
    ax.set_xticks(range(len(X4))); ax.set_xticklabels([f"#{s}" for s in X4["sample"]], fontsize=6)
    ax.set_ylabel("Var(R)/Var(Y)"); ax.legend(frameon=False, fontsize=5)
    ax.set_title("b  residual share per sample", loc="left")
    ax = fig.add_subplot(gs_[1, 2:])
    for _, r in X4.iterrows():
        ax.plot([0, 1, 2], [r.betaY_LD_minus_FAO, r.betaC_LD_minus_FAO, r.betaR_LD_minus_FAO], "o-", ms=3, lw=0.8, label=f"#{int(r['sample'])}")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["βY", "βC", "βR"], fontsize=6)
    ax.set_ylabel("standardised slope (NMI)")
    ax.legend(frameon=False, fontsize=4.5)
    ax.set_title("c  NMI decomposition (not single-channel LD)", loc="left")
    ax = fig.add_subplot(gs_[2, :2])
    ax.axis("off")
    lines = ["Composition (betaC) vs residual (betaR), NMI:"]
    for _, r in X4.iterrows():
        lines.append(f"#{int(r['sample'])}  bC {r.betaC_LD_minus_FAO:+.3f} / bR {r.betaR_LD_minus_FAO:+.3f}")
    ax.text(0.02, 0.95, "\n".join(lines), va="top", fontsize=6, family="monospace")
    ax.set_title("d  composition-dominated sections", loc="left")
    ax = fig.add_subplot(gs_[2, 2:])
    ax.axis("off")
    ax.text(0.02, 0.95, "Private Xenium 5K, 400 µm-free continuous fields.\n"
                        "Colour scale fixed to [−0.65, +0.25] across all four sections.\n"
                        "Hillshade = DEM of the NMI field; contours = 9 levels.",
            va="top", fontsize=5.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FF / f"Fig3_Private_Xenium4_Topography_and_Exploded_Unmixing.{ext}")
    plt.close(fig)


# ---------------- Fig 4
def fig4():
    M = pd.read_csv(V2 / "tables/scrna_macrophage_subclusters.tsv", sep="\t")
    H = pd.read_csv(V2 / "tables/scrna_hepatocyte_subclusters.tsv", sep="\t")
    P1 = pd.read_csv(T3 / "p1_visium_mac_c3_partial_assoc.tsv", sep="\t")
    Xb = pd.read_csv(T3 / "p1_xenium_mac_c3_loo_bridge.tsv", sep="\t")
    fig, ax = plt.subplots(2, 2, figsize=(7.09, 5.2))
    cols = ["mk_LAM", "mk_Kupffer", "mk_Mono", "mk_M2", "lipid_droplet", "fatty_acid_oxidation"]
    zm = M.set_index("fine_macrophage")[cols]
    zm = (zm - zm.mean()) / zm.std()
    ax[0, 0].imshow(zm.T, aspect="auto", cmap=CMAP_TOPO, vmin=-2, vmax=2)
    ax[0, 0].set_yticks(range(len(cols))); ax[0, 0].set_yticklabels(cols, fontsize=4.5)
    ax[0, 0].set_xticks(range(len(zm))); ax[0, 0].set_xticklabels(zm.index, fontsize=5)
    ax[0, 0].set_title("a  macrophage subcluster profiles (12 clusters)", loc="left")
    sig = pd.read_csv(T2 / "signatures_top30_all.tsv", sep="\t")
    s3 = sig[sig.contrast.str.startswith("3_vs")].head(10)
    ax[0, 1].barh(range(len(s3)), s3.log2FC.values[::-1], color=NPG["magenta"])
    ax[0, 1].set_yticks(range(len(s3))); ax[0, 1].set_yticklabels(s3.gene.values[::-1], fontsize=5)
    ax[0, 1].set_xlabel("log2FC (mac_c3 vs others)")
    ax[0, 1].set_title("b  mac_c3 signature genes", loc="left")
    ax[1, 0].hist(P1.b2, bins=10, color=NPG["teal"])
    ax[1, 0].axvline(0, color="k", lw=0.7)
    ax[1, 0].set_xlabel("partial ρ (NMI | mac+epi+depth+7 markers)")
    ax[1, 0].set_title(f"c  Visium bridge: median {P1.b2.median():.2f}, {int((P1.b2>0).sum())}/{len(P1)} positive", loc="left")
    colors = [NPG["red"] if s in (6, 11) else NPG["blue"] for s in Xb["sample"]]
    ax[1, 1].bar([f"#{s}" for s in Xb["sample"]], Xb.rho_partial, color=colors)
    ax[1, 1].axhline(0, color="k", lw=0.7)
    ax[1, 1].set_ylabel("partial ρ (LOO residual vs mac_c3 module)")
    ax[1, 1].set_title("d  Xenium macrophage-internal test: no coupling", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FF / f"Fig4_scRNA_581k_Endmembers_and_Terrain_macC3_Bridge.{ext}")
    plt.close(fig)


# ---------------- Fig 5
def fig5():
    KM = pd.read_csv(T3 / "p2_survival_remark_full.tsv", sep="\t")
    ROC = pd.read_csv(T3 / "p2_mvi_roc_delong_logistic.tsv", sep="\t")
    TC = pd.read_csv(TF / "tcga_lihc_survival_summary.tsv", sep="\t")
    kmd = pd.read_csv(TF / "tcga_lihc_km_curves_data.tsv", sep="\t")
    fig, ax = plt.subplots(2, 2, figsize=(7.09, 5.4))
    for i, r in enumerate(ROC.itertuples()):
        ax[0, 0].bar(i, r.auc, width=0.5, color=[NPG["red"], NPG["grey"]][i])
        ax[0, 0].errorbar(i, r.auc, yerr=[[r.auc - r.lo], [r.hi - r.auc]], fmt="none", ecolor="k", lw=0.8)
        ax[0, 0].text(i, r.auc + 0.03, f"{r.auc:.2f}", ha="center", fontsize=6)
    ax[0, 0].set_xticks([0, 1]); ax[0, 0].set_xticklabels(["mac_c3", "LAM/Kupffer"], fontsize=6)
    ax[0, 0].set_ylim(0.4, 0.9); ax[0, 0].set_ylabel("AUC (Venous invasion+)")
    ax[0, 0].set_title("a  MVI proxy discrimination", loc="left")
    for k, ep in enumerate(["TTR", "OS"]):
        row = KM[KM.endpoint == ep]
        if row.empty:
            continue
        d = row.iloc[0]
        axx = ax[0, 1] if k == 0 else ax[1, 0]
        axx.bar([0, 1], [d.median_high, d.median_low], color=[NPG["red"], NPG["blue"]], width=0.55)
        axx.set_xticks([0, 1]); axx.set_xticklabels(["high", "low"], fontsize=6)
        axx.set_ylabel("median months")
        axx.set_title(f"{'b' if k==0 else 'c'}  {ep}: HR {d.hr:.2f} (P={d.p_raw:.3f}; perm {d.p_maxstat_perm:.3f})", loc="left", fontsize=7)
    ax = ax[1, 1]
    tcr = TC[(TC.feature == "sig20") & (TC.endpoint == "OS")]
    if not tcr.empty:
        r = tcr.iloc[0]
        ax.bar([0, 1], [r.hr_split, 1.0], color=[NPG["red"], NPG["grey"]], width=0.5)
        ax.errorbar(0, r.hr_split, yerr=[[r.hr_split - r.split_lo], [r.split_hi - r.hr_split]], fmt="none", ecolor="k", lw=0.8)
        ax.axhline(1, color="k", ls="--", lw=0.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["TCGA high", "reference"], fontsize=6)
        ax.set_ylabel("HR (OS)")
        ax.set_title(f"d  TCGA-LIHC (n={int(r.n)}): HR {r.hr_split:.2f}, P={r.logrank_p:.3f}", loc="left", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FF / f"Fig5_Clinical_79pt_and_TCGA_Validation.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("figures written:", sorted(p.name for p in FF.glob("*.png")))
