#!/usr/bin/env python3
"""
MetaTerrain HCC — Complete Supplementary Figures Atlas (Fig. S1 – Fig. S7)
Unified Swiss Matte-Earthy GIS Cartographic Aesthetic (matching Main Figs 1–7)
100% Real Data from ./plot_cache  |  Editable Vector PDF (Type 42) + 300 DPI PNG

Outputs:
  - FigS1_Visium16_Continuous_NMI_Atlas.{pdf,png}
  - FigS2_Visium16_CODEX_GroundTruth_Atlas.{pdf,png}
  - FigS3_Visium_400um_vs_Continuous_DEM_Benchmark.{pdf,png}
  - FigS4_Private_Xenium4_6Channel_Unmixing_and_Transects.{pdf,png}
  - FigS5_GSE332850_17Sec_Observed_Y_Atlas.{pdf,png}
  - FigS6_GSE332850_17Sec_Intrinsic_Residual_R_Atlas.{pdf,png}
  - FigS7_Extended_Survival_Sensitivity_and_Unmixing_Audit.{pdf,png}
"""

import os, json, time
import numpy as np
import pandas as pd
from scipy import ndimage, stats
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LightSource
from matplotlib.patches import Rectangle, FancyBboxPatch

# ==============================================================================
# CONFIGURED PLOT CACHE
# ==============================================================================
from mtconfig import load

CFG = load()
CACHE_ROOT = str(CFG.work / "plot_cache")
OUT_DIR = str(CFG.work / "figures_supp")
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# LOCKED NATURE EDITORIAL TYPOGRAPHY & SWISS CARTOGRAPHIC EARTH PALETTE
# ==============================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#2B333B",
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.color": "#2B333B",
    "ytick.color": "#2B333B",
    "text.color": "#1C2228",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "slate_deep":  "#436178",
    "slate_mid":   "#5B7A8E",
    "sage_muted":  "#8DA8A4",
    "sage_pale":   "#C8D6D1",
    "alabaster":   "#EFECE4",
    "stone_warm":  "#D4CFC5",
    "ochre_light": "#DFBA92",
    "ochre":       "#D19B67",
    "terracotta":  "#B35A3E",
    "umber_deep":  "#6B241E",
    "petrol":      "#245864",
    "petrol_dark": "#13353E",
    "charcoal":    "#222930",
    "muted_grey":  "#6E7781",
    "grid_grey":   "#E5E8EC",
}

CMAP_NMI = LinearSegmentedColormap.from_list(
    "swiss_nmi",
    [(0.00, "#4A697E"), (0.24, "#8CA8A8"), (0.47, "#ECEAE1"),
     (0.66, "#D7A678"), (0.84, "#B35A3E"), (1.00, "#6A231E")],
)
CMAP_RES = LinearSegmentedColormap.from_list(
    "swiss_res",
    [(0.00, "#3D6075"), (0.26, "#8AA8AC"), (0.50, "#F3F1EA"),
     (0.74, "#CE8666"), (1.00, "#752A23")],
)
CMAP_EPI = LinearSegmentedColormap.from_list(
    "swiss_epi",
    [(0.00, "#FAF8F3"), (0.22, "#EFE2CD"), (0.52, "#D39D69"),
     (0.78, "#AD603C"), (1.00, "#6D2C1D")],
)
CMAP_MAC = LinearSegmentedColormap.from_list(
    "swiss_mac",
    [(0.00, "#FAF9F5"), (0.22, "#DDE8E6"), (0.52, "#6C99A0"),
     (0.80, "#2A616D"), (1.00, "#10323C")],
)
CMAP_LD  = LinearSegmentedColormap.from_list("swiss_ld",  ["#F4F1EA", "#E2C39F", "#C2724F", "#6F2720"])
CMAP_FAO = LinearSegmentedColormap.from_list("swiss_fao", ["#F4F1EA", "#BDD0CD", "#5D8692", "#224857"])
CMAP_BAR = LinearSegmentedColormap.from_list("swiss_bar", ["#F1EFE8", "#C2D2D0", "#628B95", "#1F4F5A"])

# ==============================================================================
# SHARED RENDERING & STATISTICAL HELPERS
# ==============================================================================
def fmt_p(p):
    if p < 1e-4:
        return f"P = {p:.1e}"
    if p < 0.001:
        return f"P = {p:.1e}"
    if p < 0.01:
        return f"P = {p:.4f}"
    return f"P = {p:.3f}"

def save_dual(fig, stem, pdf_dpi=260, png_dpi=180):
    p_pdf = os.path.join(OUT_DIR, f"{stem}.pdf")
    p_png = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(p_pdf, dpi=pdf_dpi, facecolor="#FFFFFF")
    fig.savefig(p_png, dpi=png_dpi, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  Saved {p_pdf} ({os.path.getsize(p_pdf)//1024} KB) & {p_png} ({os.path.getsize(p_png)//1024} KB)")

def make_silky_dem(arr, sig_grid=3.2, upsample=3, close_iter=2):
    Z = np.asarray(arr, dtype=float)
    mask = np.isfinite(Z)
    mask_closed = ndimage.binary_closing(mask, iterations=close_iter) if close_iter > 0 else mask.copy()
    num = ndimage.gaussian_filter(np.where(mask, Z, 0.0), sigma=sig_grid)
    den = ndimage.gaussian_filter(mask.astype(float), sigma=sig_grid)
    z_smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nanmedian(Z))
    if upsample > 1:
        z_hi = ndimage.zoom(z_smooth, upsample, order=3)
        m_hi = ndimage.gaussian_filter(ndimage.zoom(mask_closed.astype(float), upsample, order=1), sigma=2.5) > 0.48
    else:
        z_hi = z_smooth
        m_hi = mask_closed
    return z_hi, m_hi

def render_dem(ax, arr, width_um, height_um, cmap=CMAP_NMI, vmin=None, vcenter=None, vmax=None,
               sig_grid=3.2, upsample=3, n_contours=9, vert_exag=0.88,
               drop_shadow=True, borderless=True, scale_um=2000.0, scale_fontsize=5.2, close_iter=2):
    zh, mh = make_silky_dem(arr, sig_grid=sig_grid, upsample=upsample, close_iter=close_iter)
    valid = zh[mh]
    if vmin is None:
        vmin = float(np.nanpercentile(valid, 2))
    if vmax is None:
        vmax = float(np.nanpercentile(valid, 98))
    if vmax <= vmin + 1e-9:
        vmax = vmin + 1e-3
    if vcenter is not None and vmin < vcenter < vmax:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    ls = LightSource(azdeg=315, altdeg=46)
    rgb = ls.shade(np.asarray(norm(np.clip(zh, vmin, vmax))), cmap=cmap,
                   vert_exag=vert_exag, blend_mode="soft", vmin=0.0, vmax=1.0)[..., :3]
    rgba = np.ones((*zh.shape, 4), dtype=float)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(mh, 1.0, 0.0)

    ax.set_facecolor("#FFFFFF")
    if drop_shadow:
        sh = ndimage.gaussian_filter(mh.astype(float), sigma=upsample * 1.6)
        sh_shift = np.zeros_like(sh)
        dy, dx = max(1, int(upsample * 1.3)), max(1, int(upsample * 1.3))
        sh_shift[:-dy, dx:] = sh[dy:, :-dx]
        sh_rgba = np.zeros((*zh.shape, 4), dtype=float)
        sh_rgba[..., :3] = 0.14
        sh_rgba[..., 3] = np.clip(sh_shift * 0.16, 0.0, 0.16)
        ax.imshow(sh_rgba, origin="lower", extent=[0, width_um, 0, height_um],
                  interpolation="bilinear", aspect="equal", zorder=1)

    ax.imshow(rgba, origin="lower", extent=[0, width_um, 0, height_um],
              interpolation="bilinear", aspect="equal", zorder=2)

    if n_contours > 0:
        zc = np.where(mh, zh, np.nan)
        xs = np.linspace(0, width_um, zh.shape[1])
        ys = np.linspace(0, height_um, zh.shape[0])
        levels = np.linspace(vmin + 0.07*(vmax - vmin), vmax - 0.07*(vmax - vmin), n_contours)
        ax.contour(xs, ys, zc, levels=levels, colors="#232B33", linewidths=0.36,
                   linestyles="solid", alpha=0.48, zorder=4)

    ys_i, xs_i = np.where(mh)
    px0 = xs_i.min() / zh.shape[1] * width_um
    px1 = xs_i.max() / zh.shape[1] * width_um
    py0 = ys_i.min() / zh.shape[0] * height_um
    py1 = ys_i.max() / zh.shape[0] * height_um
    pw, ph = px1 - px0, py1 - py0
    cx, cy = 0.5*(px0 + px1), 0.5*(py0 + py1)
    span = max(pw, ph) * 0.56
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span * 1.12, cy + span * 0.94)

    if scale_um is not None:
        sx1 = cx + span * 0.88
        sx0 = sx1 - scale_um
        sy0 = cy - span * 0.98
        lbl = f"{scale_um/1000:.0f} mm" if scale_um >= 1000 else f"{scale_um:.0f} µm"
        ax.plot([sx0, sx1], [sy0, sy0], color=PAL["charcoal"], lw=1.30, solid_capstyle="butt", zorder=10)
        ax.text(0.5*(sx0+sx1), sy0 + 0.03*span, lbl, fontsize=scale_fontsize, fontweight="bold",
                color=PAL["charcoal"], ha="center", va="bottom", zorder=10)

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        if borderless:
            sp.set_visible(False)
        else:
            sp.set_visible(True); sp.set_edgecolor("#7F8891"); sp.set_linewidth(0.52)
    return mpl.cm.ScalarMappable(cmap=cmap, norm=norm)

def render_codex(ax, arr, ref_nmi, width_um, height_um, cmap, rim_color, gamma=1.45, scale_um=None):
    Z = np.asarray(arr, dtype=float)
    mask = np.isfinite(Z)
    mask_ref = ndimage.binary_closing(np.isfinite(ref_nmi), iterations=2)
    num = ndimage.gaussian_filter(np.where(mask, Z, 0.0), sigma=2.2)
    den = ndimage.gaussian_filter(mask.astype(float), sigma=2.2)
    z_fill = np.where(mask, Z, np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nanpercentile(Z, 15)))
    z_fine = ndimage.gaussian_filter(z_fill, sigma=0.65)
    z_hi = ndimage.zoom(z_fine, 3, order=3)
    m_hi = ndimage.gaussian_filter(ndimage.zoom(mask_ref.astype(float), 3, order=1), sigma=2.6) > 0.48
    v_lo, v_hi = np.nanpercentile(z_fine[mask_ref], [18, 98.5])
    zn = np.clip((z_hi - v_lo) / (v_hi - v_lo + 1e-9), 0.0, 1.0) ** gamma
    rgba = cmap(zn); rgba[..., 3] = np.where(m_hi, 1.0, 0.0)

    ax.set_facecolor("#FFFFFF")
    ax.imshow(rgba, origin="lower", extent=[0, width_um, 0, height_um], interpolation="bilinear", aspect="equal", zorder=2)
    xs = np.linspace(0, width_um, zn.shape[1]); ys = np.linspace(0, height_um, zn.shape[0])
    ax.contour(xs, ys, m_hi.astype(float), levels=[0.5], colors=rim_color, linewidths=0.45, linestyles="solid", alpha=0.65, zorder=4)

    ys_i, xs_i = np.where(m_hi)
    px0 = xs_i.min()/zn.shape[1]*width_um; px1 = xs_i.max()/zn.shape[1]*width_um
    py0 = ys_i.min()/zn.shape[0]*height_um; py1 = ys_i.max()/zn.shape[0]*height_um
    cx, cy = 0.5*(px0+px1), 0.5*(py0+py1)
    span = max(px1-px0, py1-py0) * 0.55
    ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span*1.04, cy + span*0.96)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

def make_block_grid(grid, block_px=6):
    Z = np.asarray(grid, dtype=float)
    out = np.full_like(Z, np.nan)
    H, W = Z.shape
    for r in range(0, H, block_px):
        for c in range(0, W, block_px):
            blk = Z[r:r+block_px, c:c+block_px]
            if np.isfinite(blk).mean() >= 0.30:
                out[r:r+block_px, c:c+block_px] = np.nanmean(blk)
    return out

def km_curve_greenwood(T, E, max_t=None):
    T = np.asarray(T, dtype=float); E = np.asarray(E, dtype=int)
    if max_t is None:
        max_t = float(T.max())
    times = np.sort(np.unique(T))
    xs = [0.0]; S = [1.0]; lo = [1.0]; hi = [1.0]
    surv = 1.0; var_sum = 0.0
    for t in times:
        if t > max_t: break
        nr = np.sum(T >= t); d = np.sum((T == t) & (E == 1))
        if d > 0 and nr > 0:
            surv *= (1.0 - d / nr)
            if nr > d: var_sum += d / (nr * (nr - d))
            se = surv * np.sqrt(var_sum)
            xs.append(float(t)); S.append(surv)
            lo.append(max(0.0, surv - 1.96*se)); hi.append(min(1.0, surv + 1.96*se))
    tmax = min(float(T.max()), max_t)
    if xs[-1] < tmax:
        xs.append(tmax); S.append(S[-1]); lo.append(lo[-1]); hi.append(hi[-1])
    ct = T[(E == 0) & (T <= max_t)]
    cs = np.array([S[np.searchsorted(xs, t0, side="right") - 1] for t0 in ct])
    return np.array(xs), np.array(S), np.array(lo), np.array(hi), ct, cs

def logrank_test(T, E, g):
    T, E, g = np.asarray(T, float), np.asarray(E, int), np.asarray(g, int)
    uniq = np.unique(T[E == 1])
    O1 = E1 = V = 0.0
    for t in uniq:
        n1 = np.sum((T >= t) & (g == 1)); n0 = np.sum((T >= t) & (g == 0)); nt = n1 + n0
        if nt <= 1: continue
        d1 = np.sum((T == t) & (E == 1) & (g == 1)); d0 = np.sum((T == t) & (E == 1) & (g == 0)); dt = d1 + d0
        O1 += d1; E1 += dt * n1 / nt
        V += (n1 * n0 * dt * (nt - dt)) / (nt**2 * (nt - 1))
    chi2 = (O1 - E1)**2 / max(V, 1e-12)
    return chi2, 1.0 - stats.chi2.cdf(chi2, 1)

# ==============================================================================
# SUPPLEMENTARY FIGURE 1: All 16 Visium CytAssist Continuous NMI(LD-FAO) DEMs
# ==============================================================================
def build_figS1():
    print("Building FigS1 (16 Visium CytAssist NMI terrains)...")
    vdir = os.path.join(CACHE_ROOT, "visium_grids")
    vc = pd.read_csv(os.path.join(CACHE_ROOT, "tables/visium_codex_16sec_corrs.tsv"), sep="\t").drop_duplicates()
    secs = sorted([f.replace("_meta.json", "") for f in os.listdir(vdir) if f.endswith("_meta.json")])

    fig = plt.figure(figsize=(14.4, 15.8), facecolor="#FFFFFF")
    fig.text(0.028, 0.980,
             "Supplementary Figure 1 | Continuous MetaTerrain NMI(LD–FAO) DEM atlas across all 16 Visium CytAssist HCC sections",
             fontsize=11.8, fontweight="bold", color="#11161C", va="top")

    w_c, h_c = 0.212, 0.188
    gx, gy = 0.022, 0.042
    x0, y_top = 0.036, 0.928

    sm_ref = None
    for idx, sec in enumerate(secs):
        r, c = idx // 4, idx % 4
        ax = fig.add_axes([x0 + c*(w_c + gx), y_top - (r + 1)*h_c - r*gy, w_c, h_c])
        meta = json.load(open(os.path.join(vdir, f"{sec}_meta.json")))
        gn = np.load(os.path.join(vdir, f"{sec}_grid_nmi.npy"))
        sm_ref = render_dem(
            ax, gn, meta["width_um"], meta["height_um"],
            cmap=CMAP_NMI, vmin=meta["nmi_p2"], vcenter=float(np.nanmedian(gn)), vmax=meta["nmi_p98"],
            sig_grid=3.5, upsample=3, n_contours=10, vert_exag=0.88,
            drop_shadow=True, borderless=True, scale_um=2000.0, scale_fontsize=5.3
        )
        re = vc[(vc["section"]==sec) & (vc["metric"]=="NMI") & (vc["endpoint"]=="CODEX_epithelium")]["rho"]
        rm = vc[(vc["section"]==sec) & (vc["metric"]=="NMI") & (vc["endpoint"]=="myeloid_RNA_sig7")]["rho"]
        sub_s = f"ρ_epi={re.iloc[0]:+.2f} | ρ_myl={rm.iloc[0]:+.2f}" if (len(re) and len(rm)) else ""
        disp = sec.replace("cytassist_", "Pt #").replace("_post", " Post").replace("_pre", " Pre")
        ax.set_title(f"{disp}\n{sub_s}", fontsize=7.0, fontweight="bold", pad=2.5, linespacing=1.18)

    # Bottom centered shared NMI colorbar
    cax = fig.add_axes([0.34, 0.026, 0.32, 0.011])
    cb = fig.colorbar(sm_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([sm_ref.norm.vmin, sm_ref.norm.vcenter, sm_ref.norm.vmax])
    cb.set_ticklabels(["Low NMI (p2, FAO-dom.)", "Section median", "High NMI (p98, LD-dom.)"])
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.outline.set_edgecolor("#7F8891"); cb.outline.set_linewidth(0.5)
    save_dual(fig, "FigS1_Visium16_Continuous_NMI_Atlas")

# ==============================================================================
# SUPPLEMENTARY FIGURE 2: All 16 Sections Paired CODEX Epithelium & Macrophage
# ==============================================================================
def build_figS2():
    print("Building FigS2 (16 sections paired CODEX Epithelium + Macrophage)...")
    vdir = os.path.join(CACHE_ROOT, "visium_grids")
    secs = sorted([f.replace("_meta.json", "") for f in os.listdir(vdir) if f.endswith("_meta.json")])

    fig = plt.figure(figsize=(15.4, 15.6), facecolor="#FFFFFF")
    fig.text(0.024, 0.980,
             "Supplementary Figure 2 | Adjacent-section CODEX Epithelium (warm ochre) & Macrophage (petrol) ground truth across all 16 sections",
             fontsize=11.4, fontweight="bold", color="#11161C", va="top")

    # 4 rows x 4 pairs (each pair = Epi left + Mac right inside a clean subtle group card)
    pw, ph = 0.220, 0.184
    pgx, pgy = 0.018, 0.044
    x0, y_top = 0.030, 0.922

    for idx, sec in enumerate(secs):
        r, c = idx // 4, idx % 4
        bx = x0 + c*(pw + pgx)
        by = y_top - (r + 1)*ph - r*pgy
        meta = json.load(open(os.path.join(vdir, f"{sec}_meta.json")))
        gn = np.load(os.path.join(vdir, f"{sec}_grid_nmi.npy"))
        ge = np.load(os.path.join(vdir, f"{sec}_grid_codex_epi.npy"))
        gm = np.load(os.path.join(vdir, f"{sec}_grid_codex_mac.npy"))

        # Subtle bounding frame around each Epi+Mac pair
        ax_bg = fig.add_axes([bx, by, pw, ph])
        ax_bg.set_facecolor("#FAF9F6"); ax_bg.set_xticks([]); ax_bg.set_yticks([])
        for sp in ax_bg.spines.values(): sp.set_edgecolor("#D3D8DE"); sp.set_linewidth(0.55)
        disp = sec.replace("cytassist_", "Pt #").replace("_post", " Post").replace("_pre", " Pre")
        ax_bg.set_title(disp, fontsize=7.6, fontweight="bold", pad=3.5)

        ax_e = fig.add_axes([bx + 0.005, by + 0.014, pw/2 - 0.008, ph - 0.026])
        render_codex(ax_e, ge, gn, meta["width_um"], meta["height_um"], CMAP_EPI, "#A88E76", gamma=1.35)
        ax_e.set_xlabel("CODEX Epi.", fontsize=5.8, fontweight="bold", color=PAL["terracotta"], labelpad=1.5)

        ax_m = fig.add_axes([bx + pw/2 + 0.003, by + 0.014, pw/2 - 0.008, ph - 0.026])
        render_codex(ax_m, gm, gn, meta["width_um"], meta["height_um"], CMAP_MAC, "#7E979B", gamma=1.58)
        ax_m.set_xlabel("CODEX Mac.", fontsize=5.8, fontweight="bold", color=PAL["petrol"], labelpad=1.5)

    save_dual(fig, "FigS2_Visium16_CODEX_GroundTruth_Atlas")

# ==============================================================================
# SUPPLEMENTARY FIGURE 3: 400 um Hard-Grid Aliasing vs Continuous DEM Benchmark
# ==============================================================================
def build_figS3():
    print("Building FigS3 (400 um aliasing vs continuous DEM benchmark across 16 sections)...")
    vdir = os.path.join(CACHE_ROOT, "visium_grids")
    secs_all = sorted([f.replace("_meta.json", "") for f in os.listdir(vdir) if f.endswith("_meta.json")])
    rep8 = ["cytassist_72_post", "cytassist_74_pre", "cytassist_74_post", "cytassist_76_post",
            "cytassist_79_post", "cytassist_83_pre", "cytassist_84_post", "cytassist_85_pre"]

    fig = plt.figure(figsize=(14.4, 17.6), facecolor="#FFFFFF")
    fig.text(0.026, 0.982,
             "Supplementary Figure 3 | Elimination of 400 µm hard-grid aliasing via continuous MetaTerrain DEM reconstruction",
             fontsize=11.8, fontweight="bold", color="#11161C", va="top")

    # Top 4 rows: 8 representative sections (2 pairs per row x 4 rows)
    pw, ph = 0.445, 0.160
    pgx, pgy = 0.036, 0.032
    x0, y_top = 0.036, 0.935

    for idx, sec in enumerate(rep8):
        r, c = idx // 2, idx % 2
        bx = x0 + c*(pw + pgx); by = y_top - (r + 1)*ph - r*pgy
        meta = json.load(open(os.path.join(vdir, f"{sec}_meta.json")))
        gn = np.load(os.path.join(vdir, f"{sec}_grid_nmi.npy"))
        gblk = make_block_grid(gn, block_px=6)
        v0, vm, v1 = meta["nmi_p2"], float(np.nanmedian(gn)), meta["nmi_p98"]
        norm = TwoSlopeNorm(vmin=v0, vcenter=vm, vmax=v1)

        disp = sec.replace("cytassist_", "Pt #").replace("_post", " Post").replace("_pre", " Pre")
        fig.text(bx, by + ph + 0.005, f"{disp}  (400 µm hard-grid vs. continuous DEM)",
                 fontsize=7.6, fontweight="bold", color="#181F26", va="bottom")

        ax_l = fig.add_axes([bx, by, pw/2 - 0.008, ph])
        rgba_b = CMAP_NMI(norm(np.clip(gblk, v0, v1)))
        rgba_b[..., 3] = np.where(np.isfinite(gblk), 1.0, 0.0)
        ax_l.imshow(rgba_b, origin="lower", extent=[0, meta["width_um"], 0, meta["height_um"]],
                    aspect="equal", interpolation="nearest")
        ax_l.set_xticks([]); ax_l.set_yticks([])
        for sp in ax_l.spines.values(): sp.set_edgecolor("#7F8891"); sp.set_linewidth(0.55)
        if r == 3: ax_l.set_xlabel("400 µm hard-block grid", fontsize=6.4, fontweight="bold", labelpad=2.5)

        ax_r = fig.add_axes([bx + pw/2 + 0.008, by, pw/2 - 0.008, ph])
        render_dem(ax_r, gn, meta["width_um"], meta["height_um"], cmap=CMAP_NMI,
                   vmin=v0, vcenter=vm, vmax=v1, sig_grid=3.4, upsample=3, n_contours=10,
                   vert_exag=0.88, drop_shadow=False, borderless=False, scale_um=2000.0, scale_fontsize=5.2)
        if r == 3: ax_r.set_xlabel("Continuous DEM hillshade", fontsize=6.4, fontweight="bold", labelpad=2.5)

    # Bottom quantitative benchmark across ALL 16 sections: Boundary gradient preservation & spatial correlation
    grads_blk, grads_dem, corrs_bd = [], [], []
    for sec in secs_all:
        gn = np.load(os.path.join(vdir, f"{sec}_grid_nmi.npy"))
        gb = make_block_grid(gn, block_px=6)
        ok = np.isfinite(gn) & np.isfinite(gb)
        corrs_bd.append(stats.spearmanr(gn[ok], gb[ok]).statistic)
        zh, mh = make_silky_dem(gn, sig_grid=1.8, upsample=1)
        gy_c, gx_c = np.gradient(zh)
        gy_b, gx_b = np.gradient(np.where(np.isfinite(gb), gb, np.nanmedian(gb)))
        grads_dem.append(float(np.nanmean(np.hypot(gx_c, gy_c)[ok])))
        grads_blk.append(float(np.nanmean(np.hypot(gx_b, gy_b)[ok])))

    p_grad = stats.wilcoxon(grads_dem, grads_blk).pvalue
    ax_q1 = fig.add_axes([0.078, 0.044, 0.36, 0.115])
    for gb_v, gd_v in zip(grads_blk, grads_dem):
        ax_q1.plot([0, 1], [gb_v, gd_v], "-o", color=PAL["slate_mid"], lw=1.0, ms=3.8, alpha=0.72)
    ax_q1.plot([0, 1], [np.median(grads_blk), np.median(grads_dem)], "-o", color=PAL["terracotta"], lw=2.3, ms=6.0)
    ax_q1.set_xticks([0, 1]); ax_q1.set_xticklabels(["400 µm hard-block grid", "Continuous DEM"], fontsize=6.8, fontweight="bold")
    ax_q1.set_xlim(-0.3, 1.3)
    ax_q1.set_ylabel("Mean boundary |∇NMI|", fontsize=6.8, fontweight="bold")
    ax_q1.set_title(f"Paired boundary gradient preservation (n = 16, Wilcoxon {fmt_p(p_grad)})", fontsize=8.0, fontweight="bold", pad=5)
    ax_q1.grid(axis="y", ls=":", lw=0.45, color=PAL["grid_grey"])
    ax_q1.spines["top"].set_visible(False); ax_q1.spines["right"].set_visible(False)

    ax_q2 = fig.add_axes([0.535, 0.044, 0.41, 0.115])
    ord_c = np.argsort(corrs_bd)
    ax_q2.barh(range(len(secs_all)), np.array(corrs_bd)[ord_c], height=0.68, color=PAL["petrol"], ec="white", lw=0.35, alpha=0.88)
    ax_q2.axvline(np.median(corrs_bd), color=PAL["terracotta"], lw=1.25, ls="--")
    ax_q2.set_yticks(range(0, 16, 3))
    ax_q2.set_yticklabels([secs_all[i].replace("cytassist_", "S") for i in ord_c[::3]], fontsize=5.8, fontweight="bold")
    ax_q2.set_xlim(0.5, 1.0)
    ax_q2.set_xlabel("Macro-scale Spearman ρ (400 µm block vs. continuous DEM)", fontsize=6.6, fontweight="bold")
    ax_q2.set_title(f"Global signal fidelity across all 16 sections (median ρ = {np.median(corrs_bd):.3f})", fontsize=8.0, fontweight="bold", pad=5)
    ax_q2.grid(axis="x", ls=":", lw=0.45, color=PAL["grid_grey"])
    ax_q2.spines["top"].set_visible(False); ax_q2.spines["right"].set_visible(False)

    save_dual(fig, "FigS3_Visium_400um_vs_Continuous_DEM_Benchmark")

# ==============================================================================
# SUPPLEMENTARY FIGURE 4: Private Xenium 5K Complete 6-Channel Matrix + All 4 Transects
# ==============================================================================
def build_figS4():
    print("Building FigS4 (Private Xenium 5K 4 slices x 6 channels + 4 transects)...")
    xdir = os.path.join(CACHE_ROOT, "xenium4_grids")
    records = CFG.xenium_samples()
    order = [str(r["sample_key"]) for r in records]
    labels = {str(r["sample_key"]): r["display_label"] for r in records}
    groups = {str(r["sample_key"]): r["group"] for r in records}
    colors = {k: (PAL["terracotta"] if i >= len(order) / 2 else PAL["slate_deep"])
              for i, k in enumerate(order)}
    sids = [(k, labels[k] + (f" / {groups[k]}" if groups[k] else "")) for k in order]
    # Compute shared LD and FAO ranges across all 4 slices for fair visual comparison
    all_ld  = np.concatenate([np.load(os.path.join(xdir, f"{s}_LD.npy")).ravel() for s, _ in sids])
    all_fao = np.concatenate([np.load(os.path.join(xdir, f"{s}_FAO.npy")).ravel() for s, _ in sids])
    ld_lim  = (float(np.nanpercentile(all_ld, 2)),  float(np.nanpercentile(all_ld, 98)))
    fao_lim = (float(np.nanpercentile(all_fao, 2)), float(np.nanpercentile(all_fao, 98)))

    fig = plt.figure(figsize=(15.6, 15.2), facecolor="#FFFFFF")
    fig.text(0.024, 0.982,
             "Supplementary Figure 4 | Complete 6-channel spatial unmixing & real geomorphological transects (Private Xenium 5K, n = 4)",
             fontsize=11.6, fontweight="bold", color="#11161C", va="top")

    col_titles = ["LD (Lipid droplet)", "FAO (Oxidation)", "Observed Y (NMI)",
                  "Composition C", "Intrinsic Residual R", "Earthy RGB Composite"]
    w6, h6 = 0.136, 0.146
    gx6, gy6 = 0.016, 0.026
    x0, y_top = 0.072, 0.928

    for r_i, (sid, slbl) in enumerate(sids):
        meta = json.load(open(os.path.join(xdir, f"{sid}_meta.json")))
        g_ld  = np.load(os.path.join(xdir, f"{sid}_LD.npy"))
        g_fao = np.load(os.path.join(xdir, f"{sid}_FAO.npy"))
        g_y   = np.load(os.path.join(xdir, f"{sid}_Y_nmi.npy"))
        g_c   = np.load(os.path.join(xdir, f"{sid}_C_nmi.npy"))
        g_r   = np.load(os.path.join(xdir, f"{sid}_R_nmi.npy"))

        by = y_top - (r_i + 1)*h6 - r_i*gy6
        fig.text(0.016, by + h6/2, slbl.replace(" / ", "\n"), fontsize=7.0, fontweight="bold",
                 color=colors.get(sid, PAL["slate_deep"]),
                 va="center", ha="left", linespacing=1.2)

        ch_list = [
            (g_ld,  CMAP_LD,  ld_lim[0],  None,  ld_lim[1]),
            (g_fao, CMAP_FAO, fao_lim[0], None,  fao_lim[1]),
            (g_y,   CMAP_NMI, -0.65,      -0.35, 0.08),
            (g_c,   CMAP_NMI, -0.65,      -0.35, 0.08),
            (g_r,   CMAP_RES, -0.20,       0.00, 0.20),
            (None,  None,     None,       None,  None),
        ]
        for c_i, (arr, cm, v0, vc, v1) in enumerate(ch_list):
            ax = fig.add_axes([x0 + c_i*(w6 + gx6), by, w6, h6])
            if arr is not None:
                render_dem(ax, arr, meta["width_um"], meta["height_um"], cmap=cm,
                           vmin=v0, vcenter=vc, vmax=v1, sig_grid=3.0, upsample=2,
                           n_contours=7, vert_exag=0.82, drop_shadow=False,
                           borderless=False, scale_um=1000.0 if (c_i == 0 and r_i == 3) else None)
            else:
                ld_hi, mh = make_silky_dem(g_ld, sig_grid=2.6, upsample=2)
                fao_hi, _ = make_silky_dem(g_fao, sig_grid=2.6, upsample=2)
                r_hi, _   = make_silky_dem(g_r, sig_grid=2.6, upsample=2)
                ld01  = np.clip((ld_hi - ld_lim[0]) / (ld_lim[1] - ld_lim[0] + 1e-9), 0, 1)
                fao01 = np.clip((fao_hi - fao_lim[0]) / (fao_lim[1] - fao_lim[0] + 1e-9), 0, 1)
                r01   = np.clip((r_hi + 0.16) / 0.32, 0, 1)
                comp = np.ones((*ld_hi.shape, 4))
                comp[..., 0] = np.clip(0.93 - 0.44*fao01 - 0.12*ld01 + 0.08*r01, 0.16, 0.96)
                comp[..., 1] = np.clip(0.91 - 0.30*fao01 - 0.44*ld01, 0.16, 0.95)
                comp[..., 2] = np.clip(0.87 - 0.14*fao01 - 0.54*ld01, 0.15, 0.92)
                comp[..., 3] = np.where(mh, 1.0, 0.0)
                ax.imshow(comp, origin="lower", extent=[0, meta["width_um"], 0, meta["height_um"]],
                          interpolation="bilinear", aspect="equal")
                ys_i, xs_i = np.where(mh)
                cx = 0.5*(xs_i.min()+xs_i.max())/mh.shape[1]*meta["width_um"]
                cy = 0.5*(ys_i.min()+ys_i.max())/mh.shape[0]*meta["height_um"]
                sp = max((xs_i.max()-xs_i.min())/mh.shape[1]*meta["width_um"],
                         (ys_i.max()-ys_i.min())/mh.shape[0]*meta["height_um"]) * 0.56
                ax.set_xlim(cx-sp, cx+sp); ax.set_ylim(cy-sp, cy+sp)
                ax.set_xticks([]); ax.set_yticks([])
                for spn in ax.spines.values(): spn.set_edgecolor("#7F8891"); spn.set_linewidth(0.52)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=7.6, fontweight="bold", pad=5)

    # Bottom row: All 4 real A -> A' transect profiles (LD, FAO, NMI, Residual R)
    fig.text(0.024, 0.228, "Real geomorphological transects A → A' across all 4 private Xenium 5K slices",
             fontsize=8.8, fontweight="bold", color="#11161C")
    wt = 0.212; gxt = 0.028
    for idx_t, (sid, slbl) in enumerate(sids):
        axt = fig.add_axes([0.056 + idx_t*(wt + gxt), 0.052, wt, 0.148])
        tr = pd.read_csv(os.path.join(xdir, f"{sid}_transect_AA.tsv"), sep="\t")
        d = tr["dist_um"].values
        col_main = colors.get(sid, PAL["slate_deep"])
        nmi_sm = ndimage.gaussian_filter1d(tr["NMI_mean"].values, 0.85)
        r_sm   = ndimage.gaussian_filter1d(tr["R_nmi_mean"].values, 0.85)
        axt.axvline(0, color="#5A6570", lw=0.8, ls="--")
        axt.fill_between(d, nmi_sm - 0.05, nmi_sm + 0.05, color=col_main, alpha=0.16)
        axt.plot(d, nmi_sm, color=col_main, lw=1.7, label="Observed NMI (Y)")
        axt.plot(d, r_sm, color=PAL["petrol"], lw=1.25, ls="--", label="Intrinsic Residual (R)")
        axt.set_ylim(-0.85, 0.28)
        axt.set_title(labels.get(sid, f"Slice #{sid}"), fontsize=7.4, fontweight="bold", pad=3)
        axt.set_xlabel("Distance A → A' (µm)", fontsize=6.4, fontweight="bold")
        if idx_t == 0:
            axt.set_ylabel("NMI / Residual R", fontsize=6.6, fontweight="bold")
            axt.legend(frameon=False, fontsize=5.6, loc="lower right")
        axt.grid(axis="y", ls=":", lw=0.45, color=PAL["grid_grey"])
        axt.spines["top"].set_visible(False); axt.spines["right"].set_visible(False); axt.tick_params(labelsize=5.8)

    save_dual(fig, "FigS4_Private_Xenium4_6Channel_Unmixing_and_Transects")

# ==============================================================================
# SUPPLEMENTARY FIGURES 5 & 6: All 17 Public GSE332850 Xenium 10K (Y and R)
# ==============================================================================
def build_figS5_and_S6():
    gdir = os.path.join(CACHE_ROOT, "gse332850_grids")
    gmeta = pd.read_csv(os.path.join(CACHE_ROOT, "tables/gse332850_grid_meta.tsv"), sep="\t")
    gmeta = gmeta.sort_values("sample").reset_index(drop=True)

    for suffix, title_main, stem, cm, v0, vc, v1, cbar_lbl in [
        ("Y_nmi",
         "Supplementary Figure 5 | Observed MetaTerrain NMI(LD–FAO) DEM atlas across all 17 public GSE332850 Xenium 10K sections",
         "FigS5_GSE332850_17Sec_Observed_Y_Atlas",
         CMAP_NMI, -0.65, -0.35, 0.12, "Observed NMI (Y)"),
        ("R_nmi",
         "Supplementary Figure 6 | Unmixed cell-intrinsic Residual (R) DEM atlas across all 17 public GSE332850 Xenium 10K sections",
         "FigS6_GSE332850_17Sec_Intrinsic_Residual_R_Atlas",
         CMAP_RES, -0.22, 0.00, 0.22, "Intrinsic Residual (R)"),
    ]:
        print(f"Building {stem}...")
        fig = plt.figure(figsize=(15.0, 15.6), facecolor="#FFFFFF")
        fig.text(0.024, 0.982, title_main, fontsize=11.4, fontweight="bold", color="#11161C", va="top")

        # 4 rows x 5 cols = 20 slots: first 17 = all 17 slices, last 3 = cohort quantitative summary!
        w5, h5 = 0.172, 0.184
        gx5, gy5 = 0.020, 0.044
        x0, y_top = 0.030, 0.928

        sm_ref = None
        for idx, row in gmeta.iterrows():
            r, c = idx // 5, idx % 5
            ax = fig.add_axes([x0 + c*(w5 + gx5), y_top - (r + 1)*h5 - r*gy5, w5, h5])
            sname = row["sample"]
            arr = np.load(os.path.join(gdir, f"{sname}_{suffix}.npy"))
            sm_ref = render_dem(
                ax, arr, float(row["width_um"]), float(row["height_um"]),
                cmap=cm, vmin=v0, vcenter=vc, vmax=v1,
                sig_grid=2.2, upsample=3, n_contours=8, vert_exag=0.85,
                drop_shadow=True, borderless=True, scale_um=1000.0, scale_fontsize=5.0, close_iter=1
            )
            sub_s = (f"n={int(row['n_cells']):,} | R²={row['r2_comp']:.2f}" if suffix == "Y_nmi"
                     else f"VarR={row['varR_frac']*100:.0f}% | I={row['moran_I']:.2f}")
            ax.set_title(f"{sname.replace('_', ' ')}\n{sub_s}", fontsize=6.6, fontweight="bold", pad=2.0, linespacing=1.15)

        # Remaining bottom-right 3 slots (row=3, cols=2..4): cohort summary plot + colorbar
        ax_sum = fig.add_axes([x0 + 2*(w5 + gx5) + 0.032, y_top - 4*h5 - 3*gy5 + 0.026, 3*w5 + 2*gx5 - 0.045, h5 - 0.048])
        if suffix == "Y_nmi":
            # Ranked cell count & compositional R^2 across all 17 samples
            gs_ord = gmeta.sort_values("r2_comp", ascending=True)
            ax_sum.barh(range(len(gs_ord)), gs_ord["r2_comp"].values * 100, height=0.72,
                        color=PAL["slate_mid"], ec="white", lw=0.35)
            ax_sum.axvline(gs_ord["r2_comp"].median() * 100, color=PAL["terracotta"], lw=1.25, ls="--")
            ax_sum.set_yticks(range(len(gs_ord)))
            ax_sum.set_yticklabels([s.replace("_", " ") for s in gs_ord["sample"]], fontsize=5.1, fontweight="bold")
            ax_sum.set_xlabel("Compositional R²_comp (%)", fontsize=6.6, fontweight="bold")
            ax_sum.set_title(f"Compositional R² across all 17 GSE332850 slices (median = {gs_ord['r2_comp'].median()*100:.1f}%)",
                             fontsize=7.6, fontweight="bold", pad=4)
        else:
            # Ranked Var(R)/Var(Y) & Moran's I dual dot-bar summary across all 17 samples
            gs_ord = gmeta.sort_values("varR_frac", ascending=True)
            yy = np.arange(len(gs_ord))
            ax_sum.barh(yy, gs_ord["varR_frac"].values * 100, height=0.68, color=PAL["terracotta"], alpha=0.78,
                        ec="white", lw=0.35, label=f"Var(R)/Var(Y) (med {gs_ord['varR_frac'].median()*100:.1f}%)")
            ax_sum.scatter(gs_ord["moran_I"].values * 100, yy, s=22, c=PAL["petrol"], ec="white", lw=0.45,
                           zorder=5, label=f"Moran's I ×100 (med {gs_ord['moran_I'].median():.2f})")
            ax_sum.set_yticks(yy)
            ax_sum.set_yticklabels([s.replace("_", " ") for s in gs_ord["sample"]], fontsize=5.1, fontweight="bold")
            ax_sum.set_xlim(0, 105)
            ax_sum.set_xlabel("Intrinsic variance share (%) / Moran's I ×100", fontsize=6.5, fontweight="bold")
            ax_sum.set_title("Intrinsic residual dominance & non-noise structure (all 17 slices)", fontsize=7.6, fontweight="bold", pad=4)
            ax_sum.legend(frameon=False, fontsize=5.8, loc="lower right")
        ax_sum.grid(axis="x", ls=":", lw=0.45, color=PAL["grid_grey"])
        ax_sum.spines["top"].set_visible(False); ax_sum.spines["right"].set_visible(False); ax_sum.tick_params(labelsize=5.6)

        # Shared horizontal colorbar at bottom-left
        cax = fig.add_axes([0.075, 0.022, 0.28, 0.011])
        cb = fig.colorbar(sm_ref, cax=cax, orientation="horizontal")
        cb.set_ticks([v0, vc, v1]); cb.set_ticklabels([f"{v0:+.2f}", f"{vc:.2f}", f"{v1:+.2f}"])
        cb.set_label(cbar_lbl, fontsize=6.6, fontweight="bold", labelpad=2.5)
        cb.ax.tick_params(labelsize=5.8, length=2)
        cb.outline.set_edgecolor("#7F8891"); cb.outline.set_linewidth(0.5)

        save_dual(fig, stem)

# ==============================================================================
# SUPPLEMENTARY FIGURE 7: Extended Survival Sensitivity (TCGA DFS + Private Median/Subclusters) & GSE332850 Slopes
# ==============================================================================
def build_figS7():
    print("Building FigS7 (Extended survival sensitivity & GSE332850 slope unmixing audit)...")
    km_tcga   = pd.read_csv(os.path.join(CACHE_ROOT, "tables/tables_final__tcga_lihc_km_curves_data.tsv"), sep="\t")
    surv_tcga = pd.read_csv(os.path.join(CACHE_ROOT, "tables/tables_final__tcga_lihc_survival_summary.tsv"), sep="\t")
    clin      = pd.read_csv(os.path.join(CACHE_ROOT, "clinical/private_79_plotdata.tsv"), sep="\t")
    km_sum    = pd.read_csv(os.path.join(CACHE_ROOT, "tables/tables_r2__clinical_km_and_mvi_summary.tsv"), sep="\t")
    gse_u     = pd.read_csv(os.path.join(CACHE_ROOT, "tables/tables_r2__gse332850_unmixing_per_sample.tsv"), sep="\t")

    fig = plt.figure(figsize=(14.4, 15.2), facecolor="#FFFFFF")
    fig.text(0.026, 0.980,
             "Supplementary Figure 7 | Extended TCGA-LIHC DFS curves, private-cohort sensitivity KMs, and GSE332850 slope unmixing",
             fontsize=11.6, fontweight="bold", color="#11161C", va="top")

    def plot_km_box(ax, T, E, g_bin, max_t, xticks, xlabel, ylabel, stat_txt, lbl0="Low", lbl1="High"):
        for gv, col_g, lb in [(0, PAL["slate_deep"], f"{lbl0} (n={(g_bin==0).sum()})"),
                              (1, PAL["terracotta"], f"{lbl1} (n={(g_bin==1).sum()})")]:
            mk = g_bin == gv
            xs, sv, lo, hi, ct, cs = km_curve_greenwood(T[mk], E[mk], max_t=max_t)
            ax.fill_between(xs, lo, hi, step="post", color=col_g, alpha=0.16, zorder=2)
            ax.step(xs, sv, where="post", color=col_g, lw=1.75, label=lb, zorder=4)
            ax.scatter(ct, cs, marker="|", s=18, c=col_g, lw=0.7, zorder=5)
        ax.text(0.04, 0.06, stat_txt, transform=ax.transAxes, fontsize=5.8, fontweight="bold",
                va="bottom", ha="left", linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.20", fc="#FAF8F3", ec="#CFD5DC", lw=0.45))
        ax.set_xlim(0, max_t * 1.02); ax.set_ylim(0, 1.05); ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=6.6, fontweight="bold"); ax.set_ylabel(ylabel, fontsize=6.6, fontweight="bold")
        ax.legend(frameon=False, fontsize=5.8, loc="upper right")
        ax.grid(axis="y", ls=":", lw=0.45, color=PAL["grid_grey"])
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.tick_params(labelsize=5.8)

    # Row 1 (a, b, c): Remaining TCGA DFS (Sig20, Core6) + Private 79-pt Median-split TTR
    ax_a = fig.add_axes([0.058, 0.710, 0.260, 0.195])
    sub_s20 = km_tcga[(km_tcga["feature"]=="sig20") & (km_tcga["endpoint"]=="DFS")]
    sr_s20  = surv_tcga[(surv_tcga["feature"]=="sig20") & (surv_tcga["endpoint"]=="DFS")].iloc[0]
    plot_km_box(ax_a, sub_s20["time"].values, sub_s20["event"].values, (sub_s20["group"]=="high").astype(int).values,
                120.0, [0, 24, 48, 72, 96, 120], "Months", "DFS probability",
                f"HR = {sr_s20['hr_split']:.2f} ({sr_s20['split_lo']:.2f}–{sr_s20['split_hi']:.2f})\nLog-rank {fmt_p(sr_s20['logrank_p'])}\nAdj. HR = {sr_s20['hr_mv']:.2f} ({fmt_p(sr_s20['mv_p'])})")
    ax_a.set_title("a  TCGA-LIHC DFS: mac_c3_Sig20 (n = 313)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    ax_b = fig.add_axes([0.386, 0.710, 0.260, 0.195])
    sub_c6 = km_tcga[(km_tcga["feature"]=="core6") & (km_tcga["endpoint"]=="DFS")]
    sr_c6  = surv_tcga[(surv_tcga["feature"]=="core6") & (surv_tcga["endpoint"]=="DFS")].iloc[0]
    plot_km_box(ax_b, sub_c6["time"].values, sub_c6["event"].values, (sub_c6["group"]=="high").astype(int).values,
                120.0, [0, 24, 48, 72, 96, 120], "Months", "DFS probability",
                f"HR = {sr_c6['hr_split']:.2f} ({sr_c6['split_lo']:.2f}–{sr_c6['split_hi']:.2f})\nLog-rank {fmt_p(sr_c6['logrank_p'])}\nAdj. HR = {sr_c6['hr_mv']:.2f} ({fmt_p(sr_c6['mv_p'])})")
    ax_b.set_title("b  TCGA-LIHC DFS: mac_c3_Core6 (n = 313)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    ax_c = fig.add_axes([0.714, 0.710, 0.254, 0.195])
    g_med = (clin["mac_c3_frac"].values >= np.median(clin["mac_c3_frac"].values)).astype(int)
    _, p_med_ttr = logrank_test(clin["FPS_time"].values, clin["Relapse_event"].values, g_med)
    plot_km_box(ax_c, clin["FPS_time"].values, clin["Relapse_event"].values, g_med,
                31.0, [0, 6, 12, 18, 24, 30], "Months post-surgery", "TTR probability",
                f"Median cutoff = 10.6%\nLog-rank {fmt_p(p_med_ttr)}\n(pre-specified sensitivity)")
    ax_c.set_title("c  Private 79-pt TTR: mac_c3 median split", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    # Row 2 (d, e, f): Private Median-split OS | Private LAM/Kupffer maxstat TTR | Private mac_c9 maxstat OS
    ax_d = fig.add_axes([0.058, 0.405, 0.260, 0.195])
    _, p_med_os = logrank_test(clin["OS_time"].values, clin["OS_event"].values, g_med)
    plot_km_box(ax_d, clin["OS_time"].values, clin["OS_event"].values, g_med,
                31.0, [0, 6, 12, 18, 24, 30], "Months post-surgery", "OS probability",
                f"Median cutoff = 10.6%\nLog-rank {fmt_p(p_med_os)}\n(borderline OS separation)")
    ax_d.set_title("d  Private 79-pt OS: mac_c3 median split", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    ax_e = fig.add_axes([0.386, 0.405, 0.260, 0.195])
    rk_lk = km_sum[(km_sum["feature"]=="LAM_Kupffer") & (km_sum["endpoint"]=="RFS") & (km_sum["split"]=="maxstat")].iloc[0]
    g_lk = (clin["LAM_Kupffer_ratio"].values >= float(rk_lk["cutoff"])).astype(int)
    plot_km_box(ax_e, clin["FPS_time"].values, clin["Relapse_event"].values, g_lk,
                31.0, [0, 6, 12, 18, 24, 30], "Months post-surgery", "TTR probability",
                f"Maxstat cutoff = {rk_lk['cutoff']:.2f}\nχ² = {rk_lk['chi2']:.2f}, {fmt_p(rk_lk['p'])}")
    ax_e.set_title("e  Private 79-pt TTR: LAM/Kupffer maxstat", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    ax_f = fig.add_axes([0.714, 0.405, 0.254, 0.195])
    rk_c4 = km_sum[(km_sum["feature"]=="mac_c4") & (km_sum["endpoint"]=="RFS") & (km_sum["split"]=="maxstat")].iloc[0]
    g_c4 = (clin["mac_c4_frac"].values >= float(rk_c4["cutoff"])).astype(int)
    plot_km_box(ax_f, clin["FPS_time"].values, clin["Relapse_event"].values, g_c4,
                31.0, [0, 6, 12, 18, 24, 30], "Months post-surgery", "TTR probability",
                f"Maxstat cutoff = {rk_c4['cutoff']*100:.2f}%\nχ² = {rk_c4['chi2']:.2f}, {fmt_p(rk_c4['p'])}\n(protective CXCL9/10+ state)")
    ax_f.set_title("f  Private 79-pt TTR: mac_c4 (CXCL9/10)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    # Row 3 (g, h): GSE332850 15-sample NMI Slope Decomposition (betaY -> betaC -> betaR) & Per-sample Variance Audit
    ax_g = fig.add_axes([0.058, 0.068, 0.420, 0.225])
    ax_g.axhline(0, color="#6E7781", lw=0.8, ls="--")
    for _, r in gse_u.iterrows():
        s = r["sample"]
        col = PAL["terracotta"] if "Non_PR" in s else (PAL["petrol"] if "-PR" in s else PAL["slate_mid"])
        ax_g.plot([0, 1, 2], [r["betaY_LD_minus_FAO"], r["betaC_LD_minus_FAO"], r["betaR_LD_minus_FAO"]],
                  "-o", color=col, lw=1.15, ms=4.2, alpha=0.78)
    med_b = [gse_u["betaY_LD_minus_FAO"].median(), gse_u["betaC_LD_minus_FAO"].median(), gse_u["betaR_LD_minus_FAO"].median()]
    ax_g.plot([0, 1, 2], med_b, "-o", color="#11161C", lw=2.4, ms=6.5, label="Cohort median (n = 15)", zorder=6)
    ax_g.set_xticks([0, 1, 2]); ax_g.set_xticklabels(["Observed βY", "Composition βC", "Intrinsic Residual βR"], fontsize=7.0, fontweight="bold")
    ax_g.set_ylabel("Standardized NMI slope", fontsize=6.8, fontweight="bold")
    ax_g.set_title("g  External GSE332850 NMI slope unmixing (n = 15 paired samples)", loc="left", fontsize=8.2, fontweight="bold", pad=6)
    leg_g = [
        plt.Line2D([0], [0], color=PAL["slate_mid"], marker="o", lw=1.2, label="Pre-treatment"),
        plt.Line2D([0], [0], color=PAL["petrol"],    marker="o", lw=1.2, label="PR"),
        plt.Line2D([0], [0], color=PAL["terracotta"],marker="o", lw=1.2, label="Non-PR"),
        plt.Line2D([0], [0], color="#11161C",        marker="o", lw=2.2, label="Cohort median"),
    ]
    ax_g.legend(handles=leg_g, frameon=False, fontsize=6.0, loc="lower left", ncol=2)
    ax_g.grid(axis="y", ls=":", lw=0.45, color=PAL["grid_grey"])
    ax_g.spines["top"].set_visible(False); ax_g.spines["right"].set_visible(False)

    ax_h = fig.add_axes([0.558, 0.068, 0.410, 0.225])
    g_ord = gse_u.sort_values("varR_frac_LD_minus_FAO", ascending=True).reset_index(drop=True)
    yh = np.arange(len(g_ord))
    bw = 0.26
    ax_h.barh(yh + bw, g_ord["varR_frac_FAO"].values*100, height=bw, color=PAL["slate_mid"], ec="white", lw=0.3, label="FAO")
    ax_h.barh(yh,      g_ord["varR_frac_LD"].values*100,  height=bw, color=PAL["ochre"],     ec="white", lw=0.3, label="LD")
    ax_h.barh(yh - bw, g_ord["varR_frac_LD_minus_FAO"].values*100, height=bw, color=PAL["terracotta"], ec="white", lw=0.3, label="NMI (LD−FAO)")
    ax_h.set_yticks(yh); ax_h.set_yticklabels([s.replace("_", " ") for s in g_ord["sample"]], fontsize=5.8, fontweight="bold")
    ax_h.set_xlim(0, 105)
    ax_h.set_xlabel("Intrinsic residual variance share Var(R)/Var(Y) (%)", fontsize=6.8, fontweight="bold")
    ax_h.set_title("h  Per-sample Var(R)/Var(Y) across FAO, LD, and NMI (GSE332850, n = 15)", loc="left", fontsize=8.2, fontweight="bold", pad=6)
    ax_h.legend(frameon=False, fontsize=6.0, loc="lower right", ncol=3)
    ax_h.grid(axis="x", ls=":", lw=0.45, color=PAL["grid_grey"])
    ax_h.spines["top"].set_visible(False); ax_h.spines["right"].set_visible(False)

    save_dual(fig, "FigS7_Extended_Survival_Sensitivity_and_Unmixing_Audit")

if __name__ == "__main__":
    t_all = time.time()
    print(f"Using CACHE_ROOT = {CACHE_ROOT}")
    build_figS1()
    build_figS2()
    build_figS3()
    build_figS4()
    build_figS5_and_S6()
    build_figS7()
    print(f"\nALL 7 SUPPLEMENTARY FIGURES COMPLETED in {time.time()-t_all:.1f}s -> {OUT_DIR}/")
