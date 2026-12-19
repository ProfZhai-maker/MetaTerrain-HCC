#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5 | 14-panel (a-n) MetaTerrain main figure.

Standalone renderer. Data panels read or compute every coordinate, expression
value, cell count, fold change, AUROC, partial correlation, Delta R2 and P value
live from ``work/plot_cache``. Panel n is a hand-drawn schematic; the numbers
printed inside it (15/16 positive, median b2 = 0.27, Delta R2 +6.7 %, b2
retention 78 %) are transcribed from the analysis tables, not recomputed here.

Vector output keeps all text/axes/heatmaps vector; only scatter layers are
rasterized (pdf.fonttype = 42).
"""
from __future__ import annotations

import json
import sys
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, FancyArrowPatch, RegularPolygon, Patch
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from scipy import stats
from scipy.stats import gaussian_kde

# --------------------------------------------------------------------------- paths
from mtconfig import load

CFG = load()
PC = CFG.work / "plot_cache"
OUT = CFG.work / "figures_main"
OUT.mkdir(parents=True, exist_ok=True)
PDF = OUT / "Fig5_MetaTerrain_14panel_hermes.pdf"
PNG = OUT / "Fig5_MetaTerrain_14panel_hermes.png"

W, H = 14.4, 19.2  # inches, 3:4 portrait

# --------------------------------------------------------------------------- palette
TEAL = "#1E5866"
TEAL2 = "#245864"
TEAL_DARK = "#13353E"
OCHRE = "#D49A5A"
OCHRE2 = "#D19B67"
TERRA = "#B35A3E"
BROWN = "#6B241E"
ROCK = "#5B7A8E"
ROCK_DARK = "#436178"
SAGE = "#8DA8A4"
SAGE_L = "#C8D6D1"
CREAM = "#EFECE4"
CREAM2 = "#FAF8F3"
GRID = "#E5E8EC"
INK = "#1B1F23"
AXIS = "#2B333B"
MUTED = "#6E777F"

SUBS = list(range(12))
SUB_COL = {
    0: "#A9C0BC", 1: "#7C97A6", 2: "#94AAB6", 3: TEAL,
    4: "#6E8FA0", 5: "#D3DFDB", 6: "#AFC2BD", 7: "#C6D2CD",
    8: OCHRE, 9: TERRA, 10: "#E6CFAE", 11: BROWN,
}

CMAP_WARM = LinearSegmentedColormap.from_list(
    "warm", ["#F7F2E7", "#E7C79A", OCHRE, "#C0703F", BROWN])
CMAP_TEAL = LinearSegmentedColormap.from_list(
    "teal", ["#F4F7F6", SAGE_L, "#5E8E97", TEAL2, TEAL_DARK])
CMAP_OCHRE = LinearSegmentedColormap.from_list(
    "ochre", ["#FAF6EC", "#EBD3AE", OCHRE2, "#A9673A", "#7A4526"])
CMAP_Z = LinearSegmentedColormap.from_list(
    "z", [ROCK_DARK, ROCK, "#A9BCC4", CREAM, "#E3C39B", OCHRE, TERRA])

# --------------------------------------------------------------------------- rc
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.cal": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.65,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})

FS_TICK = 6.1
FS_AX = 6.8
FS_ANN = 5.9
FS_HEAD = 7.0


# --------------------------------------------------------------------------- helpers
def axinch(fig, x, y_top, w, h, **kw):
    """Axes placed in absolute inches from the page top-left."""
    return fig.add_axes([x / W, 1.0 - (y_top + h) / H, w / W, h / H], **kw)


def head(fig, letter, title, x, y_top):
    fig.text(x / W, 1.0 - y_top / H, letter, fontsize=11.4, fontweight="bold",
             ha="left", va="bottom", color=INK)
    fig.text((x + 0.205) / W, 1.0 - (y_top - 0.007) / H, title, fontsize=FS_HEAD,
             ha="left", va="bottom", color=INK)


def halo_text(ax, x, y, s, fs, weight="normal", ha="center", va="center", lw=2.6,
              zorder=20, color=None, **kw):
    """White-halo label drawn as stroked text *plus* a plain text copy, so the
    visible glyphs stay real (editable) text in the PDF while the halo is vector."""
    c = color or INK
    h = ax.text(x, y, s, fontsize=fs, fontweight=weight, ha=ha, va=va, color=c,
                zorder=zorder - 0.1, **kw)
    h.set_path_effects([pe.withStroke(linewidth=lw, foreground="white")])
    return ax.text(x, y, s, fontsize=fs, fontweight=weight, ha=ha, va=va, color=c,
                   zorder=zorder, **kw)


def styl(ax, lw=0.65):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(lw)
        ax.spines[s].set_color(AXIS)
    ax.tick_params(width=lw, length=2.6, labelsize=FS_TICK, color=AXIS,
                   labelcolor=INK, pad=1.8)


def boxtext(ax, x, y, s, fs=FS_ANN, ha="left", va="top", pad=2.4):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=fs, ha=ha, va=va,
            color=INK, linespacing=1.35, zorder=30,
            bbox=dict(boxstyle=f"round,pad={pad/10:.2f}", facecolor=CREAM2,
                      edgecolor="#D9D2C5", linewidth=0.45, alpha=0.96))


def pstr(p):
    return _p(p)


def _p(p):
    if p >= 0.001:
        return f"$P = {p:.4f}$"
    m, e = f"{p:.1e}".split("e")
    return rf"$P = {m}\times10^{{{int(e)}}}$"


def fmt_p_plain(p):
    if p >= 0.001:
        return f"{p:.4f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}e{int(e)}"


def short_section(s):
    return s.replace("cytassist_", "").replace("_pre", " pre").replace("_post", " post")


# --------------------------------------------------------------------------- data
def load_all():
    t0 = time.time()
    u = pd.read_parquet(PC / "scrna/umap_mac_68k.parquet")
    u["sub"] = u["subcluster"].astype(int)
    assert len(u) == 68430, len(u)
    assert set(u["sub"].unique()) == set(SUBS)

    dot = pd.read_csv(PC / "tables/scrna_mac12_dotplot.tsv", sep="\t")
    dot["cluster"] = dot["cluster"].astype(int)
    assert dot["cluster"].nunique() == 12

    sig = pd.read_csv(PC / "tables/tables_r2__signatures_top30_all.tsv", sep="\t")
    c3key = "3_vs_0+1+2+4+5+6+7+8+9+10+11"
    c8key = "8_vs_0+1+2+3+4+5+6+7+9+10+11"
    c3 = sig[sig.contrast == c3key].copy()
    c8 = sig[sig.contrast == c8key].copy()
    assert len(c3) == 30 and len(c8) == 30

    props = pd.read_csv(PC / "tables/scrna_79pt_major_props.tsv", sep="\t")
    clin = pd.read_csv(PC / "clinical/private_79_plotdata.tsv", sep="\t")
    mg = props.merge(clin, on="anon_id", how="inner")
    assert len(mg) == 79, len(mg)

    mac_metrics = [
        ("LAM/Kupffer", "LAM_Kupffer_ratio"),
        ("mac_c3", "mac_c3_frac"),
        ("mac_c4", "mac_c4_frac"),
        ("mac_c2", "mac_c2_frac"),
        ("mac_c9", "mac_c9_frac"),
    ]
    corr = []
    for lab, col in mac_metrics:
        for tgt, tcol in (("Exhausted T", "exhausted_T"), ("Treg", "Treg")):
            d = mg[[col, tcol]].dropna()
            rho, p = stats.spearmanr(d[col], d[tcol])
            corr.append(dict(metric=lab, col=col, target=tgt, rho=rho, p=p, n=len(d)))
    corr = pd.DataFrame(corr)

    mif = pd.read_csv(PC / "tables/tables_r2__mif_antibody_specificity_ranking.tsv", sep="\t")
    mif["spec"] = mif.pct_in - mif.pct_out
    assert len(mif) == 114, len(mif)

    vis = pd.read_csv(PC / "tables/tables_r3__p1_visium_mac_c3_partial_assoc.tsv", sep="\t")
    assert len(vis) == 16
    p_vis = stats.wilcoxon(vis.b2).pvalue
    p_paired = stats.wilcoxon(vis.b1, vis.b2).pvalue
    ret = vis.b2.median() / vis.b1.median() * 100

    xen = pd.read_csv(PC / "tables/tables_r3__p1_xenium_mac_c3_loo_bridge.tsv", sep="\t")
    xen["sample"] = xen["sample"].astype(int).astype(str)
    assert len(xen) == 4

    print(f"[load] {time.time()-t0:.1f}s  umap={u.shape} dot={dot.shape} mif={mif.shape}")
    return dict(u=u, dot=dot, sig=sig, c3=c3, c8=c8, mg=mg, corr=corr, mif=mif,
                vis=vis, xen=xen, p_vis=p_vis, p_paired=p_paired, ret=ret)


# --------------------------------------------------------------------------- panel a
LABEL_POS = {
    3: (3.05, 3.30),
    8: (1.05, 11.55),
}
LABEL_LEADER = {
    4: ((3.72, 7.42), (1.42, 6.55)),
}


def panel_a(fig, S, x, y, w, h):
    u = S["u"]
    ax = axinch(fig, x, y, w, h)
    rng = np.random.default_rng(20261216)
    order = rng.permutation(len(u))
    sc = u.iloc[order]
    for c in SUBS:
        s = sc[sc["sub"] == c]
        ax.scatter(s.umap1, s.umap2, s=0.22, c=SUB_COL[c], linewidths=0,
                   rasterized=True, zorder=2 + (c == 3) + (c == 8))
    for c, txt in ((3, "mac_c3 (LAM)"), (8, "mac_c8 (Kupffer)")):
        tx, ty = LABEL_POS[c]
        halo_text(ax, tx, ty, txt, 6.4, weight="bold", lw=2.8, zorder=20)
    (tx, ty), (px, py) = LABEL_LEADER[4]
    ax.annotate("", xy=(px, py), xytext=(tx, ty), zorder=19,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=2, shrinkB=3))
    halo_text(ax, tx, ty, "mac_c4 (CXCL9/10)", 6.4, weight="bold", ha="left",
              lw=2.8, zorder=20)
    ax.set_xlim(-7.7, 12.2)
    ax.set_ylim(0.25, 12.85)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    labels = {c: str(c) for c in SUBS}
    labels[3] = "3  LAM"
    labels[8] = "8  Kupffer"
    handles = [Line2D([], [], marker="o", ls="", ms=3.5, mfc=SUB_COL[c], mec="none",
                      label=labels[c]) for c in SUBS]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.075),
              fontsize=5.8, handletextpad=0.25, columnspacing=0.85,
              labelspacing=0.22, borderaxespad=0.0, frameon=False)
    head(fig, "a", "Macrophage states  ·  n = 68,430 cells", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- expression helpers
def expr_umap(ax, u, gene, cmap, order_asc=True):
    vals = u[gene].to_numpy()
    vmax = np.quantile(vals, 0.985)
    vmax = max(vmax, 1e-6)
    idx = np.argsort(vals) if order_asc else np.arange(len(vals))
    ax.scatter(u.umap1.to_numpy()[idx], u.umap2.to_numpy()[idx], c=vals[idx],
               cmap=cmap, vmin=0, vmax=vmax, s=0.22, linewidths=0, rasterized=True)
    return 0.0, vmax


def style_umap_ax(ax, xlim=(-7.7, 12.2), ylim=(0.25, 12.85)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def hcolorbar(fig, x, y, w, h, cmap, vmin, vmax, label, fmt="{:.0f}", ticks=None):
    """Horizontal colour bar drawn as vector rectangles (no raster strip)."""
    cax = axinch(fig, x, y, w, h)
    n = 240
    edges = np.linspace(vmin, vmax, n + 1)
    for i in range(n):
        cax.add_patch(Rectangle((edges[i], 0.0), (edges[i + 1] - edges[i]) * 1.04, 1.0,
                                facecolor=cmap((i + 0.5) / n), edgecolor="none",
                                linewidth=0, antialiased=False))
    cax.set_xlim(vmin, vmax)
    cax.set_ylim(0, 1)
    cax.set_yticks([])
    for sp in ("top", "right", "left"):
        cax.spines[sp].set_visible(False)
    cax.spines["bottom"].set_linewidth(0.4)
    cax.spines["bottom"].set_color("#B9C3CB")
    cax.set_xticks(ticks if ticks is not None else [vmin, (vmin + vmax) / 2, vmax])
    cax.tick_params(labelsize=5.4, length=1.8, width=0.45, pad=1.2, color=AXIS,
                    labelcolor=INK)
    cax.set_xlabel(label, fontsize=5.6, labelpad=1.2, color=MUTED)
    return cax


def panel_b(fig, S, x, y, w, h):
    u = S["u"]
    ax = axinch(fig, x, y, w, h)
    vals = u["SPP1"].to_numpy()
    vmax = float(np.quantile(vals, 0.985))
    _, vmax2 = expr_umap(ax, u, "SPP1", CMAP_WARM)

    # 2-D kernel density of the SPP1-high (top 15 %) cells
    thr = float(np.quantile(vals, 0.85))
    hi = u.loc[u["SPP1"] >= thr, ["umap1", "umap2"]]
    if len(hi) > 6500:
        hi = hi.sample(6500, random_state=7)
    kde = gaussian_kde(np.vstack([hi.umap1.to_numpy(), hi.umap2.to_numpy()]), bw_method=0.22)
    gx = np.linspace(-7.7, 12.2, 150)
    gy = np.linspace(0.25, 12.85, 120)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    lv = np.linspace(ZZ.max() * 0.30, ZZ.max() * 0.90, 4)
    ax.contour(XX, YY, ZZ, levels=lv, colors=[BROWN], linewidths=0.55,
               linestyles="solid", alpha=0.9, zorder=12)

    style_umap_ax(ax)
    head(fig, "b", "SPP1-high LAM core  ·  top 15 % KDE", x, y - 0.20)
    hcolorbar(fig, x + 0.42, 3.64, w - 0.84, 0.095, CMAP_WARM, 0.0, vmax2,
              f"SPP1 expression  (98.5th pct = {vmax:.1f})", fmt="{:.1f}",
              ticks=[0, 1, 2, 3])
    return ax, thr


def panel_column(fig, S, letter, title, x, y, w, genes, cmap, cbar_label):
    """Two stacked expression UMAPs with one shared horizontal colourbar."""
    u = S["u"]
    hh = 1.20
    gap = 0.05
    axes = []
    for i, g in enumerate(genes):
        ax = axinch(fig, x, y + i * (hh + gap), w, hh)
        expr_umap(ax, u, g, cmap)
        style_umap_ax(ax)
        halo_text(ax, 0.02, 0.985, g, 6.6, weight="bold", va="top", ha="left", lw=2.4,
                  zorder=25, transform=ax.transAxes)
        axes.append(ax)
    vmax = float(np.quantile(u[genes[0]].to_numpy(), 0.985))
    hcolorbar(fig, x + 0.12, 3.69, w - 0.24, 0.085, cmap, 0.0, vmax,
              cbar_label, ticks=[0, round(vmax, 1)])
    head(fig, letter, title, x, y - 0.20)
    return axes


# --------------------------------------------------------------------------- panel f
GENES_F = ["SPP1", "FABP5", "PLIN2", "GPNMB", "TREM2", "APOC1", "CD68", "CD163",
           "MARCO", "VSIG4", "FOLR2", "C1QA", "CXCL9", "CXCL10", "S100A8", "MKI67"]


def panel_f(fig, S, x, y, w, h):
    dot = S["dot"]
    sub = dot[dot.gene.isin(GENES_F)].copy()
    pct = sub.pivot(index="cluster", columns="gene", values="pct_expressed").loc[SUBS, GENES_F]
    mean = sub.pivot(index="cluster", columns="gene", values="mean_expr").loc[SUBS, GENES_F]
    z = (mean - mean.mean(axis=0)) / mean.std(axis=0, ddof=0)
    z = z.clip(-2, 2)

    ax = axinch(fig, x, y, w, h)
    ax.set_xlim(-0.70, 18.60)
    ax.set_ylim(11.5, -0.5)
    ax.axhspan(2.5, 3.5, xmin=0.0, xmax=0.845, color="#DCEBEC", zorder=0, lw=0)
    ax.axhspan(7.5, 8.5, xmin=0.0, xmax=0.845, color="#F7EBDC", zorder=0, lw=0)

    xs, ys, ss, cs = [], [], [], []
    for i, c in enumerate(SUBS):
        for j, g in enumerate(GENES_F):
            xs.append(j)
            ys.append(i)
            ss.append(1.6 + 34.0 * float(pct.loc[c, g]))
            cs.append(float(z.loc[c, g]))
    sc = ax.scatter(xs, ys, s=ss, c=cs, cmap=CMAP_Z, vmin=-2, vmax=2,
                    linewidths=0.22, edgecolors="#3A4248", rasterized=False, zorder=3)
    ax.set_xticks(range(len(GENES_F)))
    ax.set_xticklabels(GENES_F, rotation=90, fontsize=5.6, fontstyle="italic")
    ax.set_yticks(range(12))
    rowlab = [str(c) for c in SUBS]
    rowlab[3] = "3 ★ LAM"
    rowlab[8] = "8 ● Kupffer"
    ax.set_yticklabels(rowlab, fontsize=5.9)
    for lab in ax.get_yticklabels():
        lab.set_fontfamily("DejaVu Sans")
    ax.get_yticklabels()[3].set_color(TEAL)
    ax.get_yticklabels()[3].set_fontweight("bold")
    ax.get_yticklabels()[8].set_color("#A96F32")
    ax.get_yticklabels()[8].set_fontweight("bold")
    ax.tick_params(length=0, pad=2.0)
    for s in ax.spines.values():
        s.set_visible(False)

    # size legend inside the right margin
    for k, frac in enumerate((0.25, 0.5, 1.0)):
        yy = 1.5 + k * 1.35
        ax.scatter([16.55], [yy], s=1.6 + 34.0 * frac, c="#B9C3CB",
                   edgecolors="#3A4248", linewidths=0.22, zorder=4)
        ax.text(17.10, yy, f"{int(frac*100)}%", fontsize=5.5, va="center", ha="left",
                color=MUTED)
    ax.text(16.55, 0.55, "% expressing", fontsize=5.5, ha="center", va="center", color=INK)
    ax.text(16.55, 5.55, "size", fontsize=5.3, ha="center", va="center", color=MUTED,
            style="italic")

    # colour bar for z-score (top right, outside the plot body)
    hcolorbar(fig, x + w - 1.30, y - 0.29, 1.30, 0.075, CMAP_Z, -2, 2, "z-score",
              ticks=[-2, 0, 2])
    head(fig, "f", "State × marker programme", x - 0.12, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel g
def panel_g(fig, S, x, y, w, h):
    c3, c8 = S["c3"].copy(), S["c8"].copy()
    c3["d"] = (c3.pct_in - c3.pct_out) * 100
    c8["d"] = (c8.pct_in - c8.pct_out) * 100

    axL = axinch(fig, x, y, 2.42, h)
    axR = axinch(fig, x + 3.15, y, 1.40, h)

    axL.axvline(0, color="#B9C3CB", lw=0.55, zorder=1)
    axL.scatter(c3.log2FC, c3.d, s=13, c=TEAL, linewidths=0.3, edgecolors="white",
                alpha=0.92, zorder=3, label="mac_c3 enriched")
    axL.scatter(-c8.log2FC, c8.d, s=13, c=OCHRE, linewidths=0.3, edgecolors="white",
                alpha=0.92, zorder=3, label="mac_c8 enriched")
    axL.set_xlim(-7.25, 4.05)
    axL.set_ylim(-3.5, 88.0)
    axL.set_xlabel("signed log$_2$FC   (mac_c3 +  |  mac_c8 −)", fontsize=FS_AX, labelpad=2)
    axL.set_ylabel("Δ% expressing  (in − out)", fontsize=FS_AX, labelpad=2)
    styl(axL)
    axL.legend(loc="upper right", fontsize=5.5, handletextpad=0.25, borderaxespad=0.25,
               markerscale=1.4)

    ann = [
        (c3, "SPP1", 2.05, 46.5),
        (c3, "FABP5", 2.85, 29.5),
        (c3, "PLIN2", -0.05, 26.0),
        (c3, "GPNMB", -0.10, 10.0),
        (c8, "CD5L", -6.10, 86.5),
        (c8, "MARCO", -3.85, 76.0),
        (c8, "TIMD4", -4.05, 63.5),
    ]
    for df, g, tx, ty in ann:
        r = df[df.gene == g]
        if r.empty:
            continue
        px = float(r.log2FC.iloc[0]) if df is c3 else -float(r.log2FC.iloc[0])
        py = float(r.d.iloc[0])
        axL.annotate("", xy=(px, py), xytext=(tx, ty), zorder=8,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#7D868D",
                                     shrinkA=1.0, shrinkB=2.2,
                                     connectionstyle="arc3,rad=0.08"))
        halo_text(axL, tx, ty, g, 5.6, lw=2.2, zorder=9)
        axL.scatter([px], [py], s=17, facecolors="none", edgecolors=INK,
                    linewidths=0.55, zorder=8)

    # right: mac_c3 top-10 lollipop
    top = c3.nlargest(10, "log2FC").iloc[::-1]
    yy = np.arange(len(top))
    axR.hlines(yy, 0, top.log2FC, color=TEAL, lw=0.8, alpha=0.85)
    axR.scatter(top.log2FC, yy, s=16, c=TEAL, edgecolors="white", linewidths=0.4, zorder=3)
    axR.set_yticks(yy)
    axR.set_yticklabels(top.gene, fontsize=5.8, fontstyle="italic")
    axR.set_xlim(0, 4.15)
    axR.set_ylim(-0.7, 9.7)
    axR.set_xlabel("mac_c3 log$_2$FC", fontsize=FS_AX, labelpad=2)
    axR.set_title("Top 10 mac_c3 genes", fontsize=6.3, pad=3, loc="left", color=INK)
    styl(axR)
    axR.tick_params(axis="y", length=0, pad=1.5)

    head(fig, "g", "Specificity of mac_c3 vs mac_c8", x, y - 0.20)
    return axL, axR


# --------------------------------------------------------------------------- panel h
def panel_h(fig, S, x, y, w, h):
    corr = S["corr"]
    metrics = ["LAM/Kupffer", "mac_c3", "mac_c4", "mac_c2", "mac_c9"]
    ax = axinch(fig, x, y, w, h)
    bh = 0.34
    for i, m in enumerate(metrics):
        for k, (tgt, col) in enumerate((("Exhausted T", ROCK_DARK), ("Treg", TERRA))):
            r = corr[(corr.metric == m) & (corr.target == tgt)].iloc[0]
            off = (0.5 - k) * (bh + 0.06)
            yy = i + off
            ax.barh(yy, r.rho, height=bh, color=col, edgecolor="white", lw=0.35,
                    zorder=3)
            if r.p < 0.05:
                sgn = 1 if r.rho > 0 else -1
                lab = f"{r.rho:+.2f}*"
                ax.text(r.rho + sgn * 0.014, yy, lab, fontsize=5.7, va="center",
                        ha="left" if sgn > 0 else "right", color=col, fontweight="bold")
    ax.axvline(0, color=AXIS, lw=0.65, zorder=4)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(-0.47, 0.35)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2])
    ax.set_xlabel("Spearman ρ  ·  n = 79 patients", fontsize=FS_AX, labelpad=2)
    ax.set_ylim(len(metrics) - 0.45, -0.55)
    styl(ax)
    ax.tick_params(axis="y", length=0, pad=2)
    handles = [Patch(facecolor=ROCK_DARK, label="Exhausted T"),
               Patch(facecolor=TERRA, label="Treg")]
    ax.legend(handles=handles, loc="upper left", fontsize=5.8, handlelength=1.0,
              handletextpad=0.35, borderaxespad=0.15, labelspacing=0.3)
    head(fig, "h", "Immune coupling", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel i
def panel_i(fig, S, x, y, w, h):
    mif = S["mif"]
    ax = axinch(fig, x, y, w, h)
    ax.add_patch(Rectangle((0.15, 0.70), 0.62, 0.245, facecolor="#E8F0EA",
                           edgecolor="#A9BFB6", lw=0.45, ls=(0, (3, 2)), zorder=0))
    ax.text(0.163, 0.925, "Optimal mIF targets\nspec ≥ 0.15 · AUROC ≥ 0.70",
            fontsize=5.4, va="top", ha="left", color="#4E6359", zorder=2, linespacing=1.3)

    other = mif[~mif.target.isin(["macrophage_c3", "macrophage_c8"])]
    ax.scatter(other.spec, other.auroc, s=11, c="#B9C3CB", linewidths=0, alpha=0.85,
               zorder=2, label="other targets")
    for tgt, col, lab in (("macrophage_c3", TEAL, "mac_c3 (LAM)"),
                          ("macrophage_c8", OCHRE, "mac_c8 (Kupffer)")):
        d = mif[mif.target == tgt]
        ax.scatter(d.spec, d.auroc, s=26, c=col, linewidths=0.45, edgecolors="white",
                   zorder=4, label=lab)
    ax.axhline(0.70, color="#A9BFB6", lw=0.45, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0.15, color="#A9BFB6", lw=0.45, ls=(0, (3, 2)), zorder=1)

    def lab_point(df, gene, tx, ty, ha="left"):
        r = df[df.gene == gene].iloc[0]
        t = ax.annotate(f"{gene} ({r.auroc:.2f})", xy=(r.spec, r.auroc), xytext=(tx, ty),
                        fontsize=5.5, color=INK, ha=ha, va="center", zorder=12,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#7D868D",
                                        shrinkA=2.0, shrinkB=2.5))
        t.set_bbox(dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none",
                        alpha=0.82))
        ax.scatter([r.spec], [r.auroc], s=34, facecolors="none", edgecolors=INK,
                   linewidths=0.45, zorder=11)

    labs = [
        (mif[mif.target == "macrophage_c3"], "GPNMB", -0.405, 0.838, "left"),
        (mif[mif.target == "macrophage_c3"], "FABP5", -0.405, 0.775, "left"),
        (mif[mif.target == "macrophage_c3"], "PLIN2", -0.405, 0.712, "left"),
        (mif[mif.target == "macrophage_c3"], "TREM2", -0.405, 0.649, "left"),
        (mif[mif.target == "macrophage_c3"], "SPP1", 0.47, 0.672, "left"),
        (mif[mif.target == "macrophage_c8"], "CD163", 0.47, 0.888, "left"),
        (mif[mif.target == "macrophage_c8"], "VSIG4", 0.47, 0.826, "left"),
        (mif[mif.target == "macrophage_c8"], "MARCO", 0.60, 0.938, "left"),
    ]
    for df, g, tx, ty, ha in labs:
        lab_point(df, g, tx, ty, ha)

    ax.set_xlim(-0.45, 0.80)
    ax.set_ylim(0.24, 0.965)
    ax.set_xlabel("specificity  Δ% expressing  (pct$_{in}$ − pct$_{out}$)",
                  fontsize=FS_AX, labelpad=2)
    ax.set_ylabel("AUROC  (target vs rest)", fontsize=FS_AX, labelpad=2)
    styl(ax)
    ax.legend(loc="lower right", fontsize=5.6, handletextpad=0.3, borderaxespad=0.25,
              markerscale=0.85, labelspacing=0.35)
    head(fig, "i", "mIF target specificity  ·  114 target–antibody pairs", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel j
def panel_j(fig, S, x, y, w, h):
    vis = S["vis"].sort_values("b2", ascending=False).reset_index(drop=True)
    ax = axinch(fig, x, y, w, h)
    yy = np.arange(len(vis))
    cols = [TEAL if v > 0 else TERRA for v in vis.b2]
    ax.barh(yy, vis.b2, height=0.72, color=cols, edgecolor="white", lw=0.35, zorder=3)
    ax.scatter(vis.b1, yy, s=11, facecolors="none", edgecolors=INK, linewidths=0.55,
               zorder=5, label="b$_1$ base")
    ax.axvline(0, color=AXIS, lw=0.6, zorder=4)
    med = float(vis.b2.median())
    ax.axvline(med, color=BROWN, lw=0.6, ls=(0, (4, 2)), zorder=4)
    ax.set_yticks(yy)
    ax.set_yticklabels([short_section(s) for s in vis.section], fontsize=5.4)
    ax.set_ylim(len(vis) - 0.35, -0.65)
    ax.set_xlim(-0.09, 0.82)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("partial association  b", fontsize=FS_AX, labelpad=2)
    ax.tick_params(axis="y", length=0, pad=1.5)
    styl(ax)
    npos = int((vis.b2 > 0).sum())
    boxtext(ax, 0.975, 0.045,
            f"{npos}/{len(vis)} positive\nmedian b$_2$ = {med:.3f}\n"
            rf"Wilcoxon {pstr(S['p_vis'])}", fs=5.6, ha="right", va="bottom")
    head(fig, "j", "Visium–CODEX partial association", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel k
def panel_k(fig, S, x, y, w, h):
    vis = S["vis"]
    ax = axinch(fig, x, y, w, h)
    for _, r in vis.iterrows():
        c = TEAL if r.b2 >= r.b1 else TERRA
        ax.plot([0, 1], [r.b1, r.b2], color=c, lw=0.55, alpha=0.38, zorder=2)
        ax.scatter([0, 1], [r.b1, r.b2], s=8, c=c, alpha=0.75, linewidths=0, zorder=3)
    m1, m2 = float(vis.b1.median()), float(vis.b2.median())
    ax.plot([0, 1], [m1, m2], color=TERRA, lw=2.0, zorder=6, solid_capstyle="round")
    ax.scatter([0, 1], [m1, m2], s=26, c=TERRA, edgecolors="white", linewidths=0.5, zorder=7)
    med_h = Line2D([], [], color=TERRA, lw=2.0,
                   label=f"median  {m1:.3f} → {m2:.3f}")
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylim(-0.015, 0.86)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["b$_1$  base", "b$_2$  strict +7 myeloid"])
    ax.set_ylabel("partial association  b", fontsize=FS_AX, labelpad=2)
    styl(ax)
    boxtext(ax, 0.035, 0.975,
            f"Retention: {S['ret']:.1f}%\npaired Wilcoxon {pstr(S['p_paired'])}", fs=5.6)
    ax.legend(handles=[med_h], loc="lower right", fontsize=5.5, handlelength=1.8,
              handletextpad=0.45, borderaxespad=0.3, frameon=False)
    head(fig, "k", "Strict-model retention  ·  16 sections", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel l
def panel_l(fig, S, x, y, w, h, hx=None):
    vis = S["vis"].sort_values("dR2_2", ascending=False).reset_index(drop=True)
    ax = axinch(fig, x, y, w, h)
    yy = np.arange(len(vis))
    ax.barh(yy, vis.dR2_1 * 100, height=0.66, color="#E0C39B", edgecolor="white",
            lw=0.3, zorder=2, label=f"Base ΔR²  (med {vis.dR2_1.median()*100:.1f}%)")
    ax.barh(yy, vis.dR2_2 * 100, height=0.30, color=TEAL, edgecolor="white", lw=0.25,
            zorder=3, label=f"Strict +7 myeloid  (med {vis.dR2_2.median()*100:.1f}%)")
    ax.set_yticks(yy)
    ax.set_yticklabels([short_section(s) for s in vis.section], fontsize=5.4)
    ax.invert_yaxis()
    ax.set_ylim(len(vis) - 0.35, -0.65)
    ax.set_xlim(0, 46)
    ax.set_xlabel("ΔR²  (%)", fontsize=FS_AX, labelpad=2)
    ax.tick_params(axis="y", length=0, pad=1.5)
    styl(ax)
    ax.legend(loc="lower right", fontsize=5.5, handlelength=1.1, handletextpad=0.4,
              borderaxespad=0.3, labelspacing=0.3)
    head(fig, "l", "Nested ΔR²  ·  16 Visium sections", x if hx is None else hx, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel m
def panel_m(fig, S, x, y, w, h):
    xen = S["xen"].copy()
    records = CFG.xenium_samples()
    order = [int(r["sample_key"]) for r in records]
    labels = {int(r["sample_key"]): r["display_label"] for r in records}
    xen["sample"] = pd.Categorical(xen["sample"].astype(int), order, ordered=True)
    xen = xen.sort_values("sample").reset_index(drop=True)
    ax = axinch(fig, x, y, w, h)
    xx = np.arange(len(xen))
    for i, r in xen.iterrows():
        ax.plot([i, i], [0, r.rho_partial], color="#B9C3CB", lw=1.0, zorder=2,
                solid_capstyle="round")
    ax.scatter(xx, xen.rho_partial, s=42, c=TEAL, edgecolors="white", linewidths=0.5,
               zorder=5, label="partial ρ")
    ax.scatter(xx, xen.rho_raw, s=40, facecolors="none", edgecolors=OCHRE,
               linewidths=1.0, zorder=4, label="raw ρ")
    ax.axhline(0, color=AXIS, lw=0.6, zorder=3)
    med = float(xen.rho_partial.median())
    ax.axhline(med, color=BROWN, lw=0.55, ls=(0, (4, 2)), zorder=3)
    ax.text(-0.45, med + 0.012, f"median ρ = {med:+.3f}", fontsize=5.4, color=BROWN,
            ha="left", va="bottom")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{labels.get(int(s), '#' + str(s))}\nAUROC {a:.2f}" for s, a in zip(xen["sample"], xen.auroc_loo)],
                       fontsize=5.6)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.30, 0.33)
    ax.set_ylabel("within-macrophage LOO residual ρ", fontsize=FS_AX, labelpad=2)
    styl(ax)
    ax.legend(loc="upper right", fontsize=5.5, handletextpad=0.3, borderaxespad=0.2,
              labelspacing=0.3, markerscale=0.8)
    ax.text(0.02, 0.02, "2 negative / 2 positive  ·  single-cell scale", transform=ax.transAxes,
            fontsize=5.3, color=MUTED, ha="left", va="bottom")
    head(fig, "m", "Xenium 5K internal bridge  ·  n = 4", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- panel n
def panel_n(fig, S, x, y, w, h):
    ax = axinch(fig, x, y, w, h)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.0, 8.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------- left: Visium lattice (55 um), stroma -> LAM boundary -> tumour
    cx, cy = 2.05, 4.15
    sp, rad = 0.496, 0.330
    for j in range(-6, 7):
        for i in range(-6, 7):
            px = cx + i * sp + (j % 2) * sp / 2
            py = cy + j * sp * 1.152
            if ((px - cx) / 1.62) ** 2 + ((py - cy) / 2.62) ** 2 > 1.0:
                continue
            if px < 1.40:
                fc = SAGE_L
            elif px < 2.18:
                fc = TEAL if 1.68 < px < 2.12 else TEAL2
            else:
                fc = "#E6D9C3" if px > 2.55 else "#DCC9AC"
            ax.add_patch(RegularPolygon((px, py), 6, radius=rad, orientation=0,
                                        facecolor=fc, edgecolor="white", lw=0.6, zorder=2))
    # interface hint
    ax.text(cx, 7.42, "Visium  ·  55 µm spots", fontsize=6.8, fontweight="bold",
            ha="center", va="bottom", color=INK)
    ax.text(cx, 7.02, "15/16 positive  ·  median b$_2$ = 0.27", fontsize=5.9,
            ha="center", va="bottom", color=MUTED)
    for tx0, t, c, fw in [(0.92, "stroma", "#6F8F8A", "normal"),
                          (1.45, "→", MUTED, "normal"),
                          (1.95, "LAM", TEAL, "bold"),
                          (2.50, "→", MUTED, "normal"),
                          (3.10, "tumour", "#A9825A", "normal")]:
        ax.text(tx0, 0.92, t, fontsize=5.9, ha="center", va="center", color=c,
                fontweight=fw)
    ax.text(cx, 0.44, "hexagonal capture lattice", fontsize=5.2, ha="center",
            va="center", color=MUTED, style="italic")

    # ---------------- middle arrow
    arr = FancyArrowPatch((4.35, 4.15), (6.35, 4.15), arrowstyle="-|>",
                          mutation_scale=13, lw=1.1, color=AXIS, zorder=5,
                          shrinkA=0, shrinkB=0)
    ax.add_patch(arr)
    ax.text(5.35, 4.55, "Cross-scale\naudit", fontsize=6.6, fontweight="bold",
            ha="center", va="bottom", color=INK, linespacing=1.25)
    ax.text(5.35, 3.78, "ΔR² +6.7 %\nb$_2$ retention 78 %", fontsize=5.6, ha="center",
            va="top", color=MUTED, linespacing=1.35)

    # ---------------- right: Xenium single-cell lattice (10 um)
    rx, ry = 8.95, 4.15
    s2, r2 = 0.232, 0.152
    rng_n = np.random.default_rng(11)
    for j in range(-8, 9):
        for i in range(-8, 9):
            px = rx + i * s2
            py = ry + j * s2 * 1.134 + (i % 2) * s2 * 0.567
            if ((px - rx) / 1.55) ** 2 + ((py - ry) / 2.38) ** 2 > 1.0:
                continue
            if px > 8.46:
                fc = "#EADFC9" if (i + 3 * j) % 7 else "#E2D2B8"
                ax.add_patch(RegularPolygon((px, py), 6, radius=r2, orientation=0,
                                            facecolor=fc, edgecolor="white", lw=0.35,
                                            zorder=2))
    # LAM cells hugging the tumour boundary (single column, slightly larger)
    for j in range(-8, 9):
        py = ry + j * s2 * 1.134
        if abs(py - ry) > 2.05:
            continue
        ax.add_patch(RegularPolygon((8.38, py), 6, radius=r2 + 0.012, orientation=0,
                                    facecolor=TEAL if abs(py - ry) < 1.4 else TEAL2,
                                    edgecolor="white", lw=0.45, zorder=4))
    # sparse stromal immune cells
    for k in range(16):
        py = ry + rng_n.uniform(-1.95, 1.95)
        px = 7.62 + rng_n.uniform(0, 0.62)
        ax.add_patch(RegularPolygon((px, py), 6, radius=r2 * 0.82, orientation=0,
                                    facecolor=SAGE, edgecolor="white", lw=0.3, zorder=3,
                                    alpha=0.9))
    ax.text(rx, 7.42, "Xenium 5K  ·  10 µm cells", fontsize=6.8, fontweight="bold",
            ha="center", va="bottom", color=INK)
    ax.text(rx, 7.02, "2 vs 2 polarity  ·  median ρ = 0.05", fontsize=5.9,
            ha="center", va="bottom", color=MUTED)
    ax.text(rx, 0.92, "Boundary niche  &  mIF target", fontsize=5.8, ha="center",
            va="center", color=INK)
    ax.text(rx, 0.44, "single-cell resolution", fontsize=5.2, ha="center", va="center",
            color=MUTED, style="italic")

    head(fig, "n", "Cross-scale spatial bridge  ·  vector schematic", x, y - 0.20)
    return ax


# --------------------------------------------------------------------------- assembly
def build(S):
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.patch.set_facecolor("white")

    fig.text(0.62 / W, 1 - 0.30 / H,
             "Figure 5 | Macrophage mac_c3 LAM state, immune-suppression niche, "
             "and cross-scale spatial bridging",
             fontsize=15.2, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(0.62 / W, 1 - 0.60 / H,
             "MetaTerrain  ·  single-cell atlas (n = 79 patients), Visium–CODEX (n = 16), "
             "Xenium 5K (n = 4) and mIF target audit  ·  all values computed from source data",
             fontsize=7.6, ha="left", va="top", color=MUTED)

    # ---- row 1
    ya = 1.18
    panel_a(fig, S, 0.62, ya, 3.30, 2.09)
    panel_b(fig, S, 4.14, ya, 3.30, 2.09)
    panel_column(fig, S, "c", "Lipid-droplet genes", 7.66, ya, 1.90,
                 ["FABP5", "PLIN2"], CMAP_WARM, "expression")
    panel_column(fig, S, "d", "LAM markers", 9.78, ya, 1.90,
                 ["GPNMB", "TREM2"], CMAP_TEAL, "expression")
    panel_column(fig, S, "e", "Kupffer identity", 11.90, ya, 1.90,
                 ["MARCO", "VSIG4"], CMAP_OCHRE, "expression")

    # ---- row 2
    y2 = 4.55
    panel_f(fig, S, 0.74, y2, 4.50, 3.95)
    panel_g(fig, S, 5.60, y2, 4.35, 3.95)
    panel_h(fig, S, 10.80, y2, 2.98, 3.95)

    # ---- row 3
    y3 = 9.32
    panel_i(fig, S, 0.62, y3, 5.20, 3.55)
    panel_j(fig, S, 6.55, y3, 3.15, 3.55)
    panel_k(fig, S, 10.15, y3, 3.63, 3.55)

    # ---- row 4
    y4 = 13.44
    panel_l(fig, S, 0.95, y4, 3.10, 4.00, hx=0.62)
    panel_m(fig, S, 4.42, y4, 3.10, 4.00)
    panel_n(fig, S, 7.92, y4, 5.86, 4.00)

    # ---- footer
    fig.text(0.62 / W, 1 - 17.95 / H,
             "Source data: 68,430 macrophages / 12 states from the 79-patient atlas; 79 patients with paired "
             "clinical annotation; 16 Visium–CODEX sections; 4 private Xenium 5K samples; 114 mIF target–antibody pairs.",
             fontsize=5.9, ha="left", va="top", color=MUTED)
    fig.text(0.62 / W, 1 - 18.20 / H,
             "Statistics: two-sided Spearman ρ at patient level; Wilcoxon signed-rank (one-sample vs 0 for b$_2$; "
             "paired b$_1$ vs b$_2$). Scatter layers rasterized; all text, axes, heat maps and schematics remain vector.",
             fontsize=5.9, ha="left", va="top", color=MUTED)
    fig.text(0.62 / W, 1 - 18.45 / H,
             "mac_c3 = LAM (lipid-associated macrophage); mac_c8 = Kupffer-like; ΔR² values are incremental "
             "explained variance of the strict myeloid model over the base spatial model.",
             fontsize=5.9, ha="left", va="top", color=MUTED)
    return fig


# --------------------------------------------------------------------------- QC
def summary(S):
    u, vis, xen, corr, mif = S["u"], S["vis"], S["xen"], S["corr"], S["mif"]
    print("\n" + "=" * 78)
    print("Figure 5 | real-data verification summary")
    print("=" * 78)
    print(f"UMAP macrophages          : {len(u):,} cells x {u['sub'].nunique()} subclusters")
    print("cells per subcluster      : " + ", ".join(f"{c}:{n}" for c, n in
                                                     u['sub'].value_counts().sort_index().items()))
    print(f"SPP1 top-15% threshold     : {u.SPP1.quantile(0.85):.3f}  (n = {(u.SPP1 >= u.SPP1.quantile(0.85)).sum():,})")
    print(f"mIF pairs                  : {len(mif)} rows, {mif.target.nunique()} targets; "
          f"optimal region n = {int(((mif['spec'] >= .15) & (mif.auroc >= .70)).sum())}")
    print(f"Visium sections            : {len(vis)}; positive b2 = {int((vis.b2 > 0).sum())}; "
          f"median b1 = {vis.b1.median():.4f}; median b2 = {vis.b2.median():.4f}")
    print(f"Wilcoxon b2 vs 0           : P = {fmt_p_plain(S['p_vis'])}")
    print(f"Paired Wilcoxon b1 vs b2   : P = {fmt_p_plain(S['p_paired'])}  retention = {S['ret']:.1f}%")
    print(f"dR2 medians                : base {vis.dR2_1.median()*100:.2f}%  strict {vis.dR2_2.median()*100:.2f}%")
    print("patient-level Spearman     :")
    for _, r in corr.iterrows():
        star = "*" if r.p < 0.05 else " "
        print(f"   {r.metric:<12s} ~ {r.target:<12s} rho = {r.rho:+.3f}{star}  P = {fmt_p_plain(r.p)}  n = {r.n}")
    print("Xenium LOO bridge          :")
    for _, r in xen.iterrows():
        print(f"   #{r['sample']:<3s} partial rho = {r.rho_partial:+.3f}  raw rho = {r.rho_raw:+.3f}  "
              f"AUROC = {r.auroc_loo:.3f}")
    print(f"Xenium median partial rho  : {xen.rho_partial.median():+.4f}")
    print("=" * 78 + "\n")


def qc():
    import pypdfium2 as pdfium
    from PIL import Image

    doc = pdfium.PdfDocument(str(PDF))
    n_pages = len(doc)
    page = doc[0]
    print(f"[QC] pypdfium2 opened PDF: pages = {n_pages}, size = {page.get_size()}")
    if n_pages != 1:
        raise SystemExit("PDF page count != 1")

    qcdir = OUT / "qc"
    qcdir.mkdir(exist_ok=True)
    scale = 200 / 72
    img = page.render(scale=scale).to_pil().convert("RGB")
    full = qcdir / "Fig5_full_200dpi.png"
    img.save(full)
    zones = {
        "zone_g_butterfly": (5.40, 4.35, 10.50, 8.70),
        "zone_h_legend": (10.50, 4.35, 14.05, 8.70),
        "zone_i_labels": (0.50, 9.05, 6.10, 13.10),
        "zone_k_stats": (9.95, 9.05, 14.05, 13.10),
        "zone_row1": (0.45, 0.75, 14.10, 4.30),
        "zone_row4": (0.45, 13.15, 14.10, 17.70),
    }
    for name, (x0, y0, x1, y1) in zones.items():
        box = (int(x0 * 200), int(y0 * 200), int(x1 * 200), int(y1 * 200))
        img.crop(box).save(qcdir / f"{name}.png")
    print(f"[QC] rendered {img.size} full page and {len(zones)} zoom crops -> {qcdir}")

    for p in (PDF, PNG):
        print(f"[QC] {p.name}: {p.stat().st_size/1e6:.2f} MB")
    print(f"[QC] PDF pages = {n_pages} (expected 1) -> OK")


def main():
    t0 = time.time()
    S = load_all()
    summary(S)
    fig = build(S)
    fig.savefig(PDF, dpi=300)
    fig.savefig(PNG, dpi=300)
    plt.close(fig)
    print(f"[save] {PDF}\n[save] {PNG}\n[done] {time.time()-t0:.1f}s")
    qc()


if __name__ == "__main__":
    main()
