"""Step 14 (Phase A): export real plot data into plot_cache/. No simulated values anywhere.

Run stages:  python step14_export_real_plot_cache.py [visium|xenium|gse|scrna|clinical|manifest|all]
"""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import ndimage, stats
from scipy.spatial import cKDTree, ConvexHull

from mtconfig import load

CFG = load()
V2 = CFG.work
PC = V2 / "plot_cache"
for sub in ("visium_grids", "xenium4_grids", "gse332850_grids", "scrna", "clinical", "tables"):
    (PC / sub).mkdir(parents=True, exist_ok=True)
GSE = CFG.gse332850_dir
K = int(CFG.params.get("knn", 20))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def save_npy(name, arr):
    np.save(PC / name, arr.astype(np.float32))


def hull_mask(x, y, gx, gy, rad_um=260.0):
    """Tissue mask from real spot/cell geometry: distance to the nearest observed point <= rad_um.

    (Distance-threshold mask; convex hull is not used because its half-plane test is orientation
    dependent and previously produced empty masks.)
    """
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    d, _ = tree.query(np.column_stack([X.ravel(), Y.ravel()]))
    return (d.reshape(X.shape) <= rad_um)


def gauss_grid(x, y, v, gx, gy, sigma_um, mask):
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    ix = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 1)
    iy = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 1)
    s = np.zeros((len(gx), len(gy))); c = np.zeros_like(s)
    np.add.at(s, (ix, iy), v); np.add.at(c, (ix, iy), 1.0)
    sd = sigma_um / (gx[1] - gx[0])
    s = ndimage.gaussian_filter(s, sd); c = ndimage.gaussian_filter(c, sd)
    out = np.divide(s, c, out=np.full_like(s, np.nan), where=c > 1e-6)
    return np.where(mask, out, np.nan)


# ---------------------------------------------------------------- Visium
def stage_visium():
    CFG.require("p1a03_features", "visium_spots", "legacy_terrain_tiles")
    SP = pd.read_parquet(V2 / "tables/spot_v2_metrics.parquet")
    T = pd.read_parquet(V2 / "tables/tile_v2_metrics.parquet")
    P = pd.read_csv(CFG.p1a03_features, sep="\t", dtype={"barcode": str})
    P["patient"] = pd.to_numeric(P.patient).astype(int).astype(str)
    P["section"] = "cytassist_" + P.patient + "_" + P.state.astype(str).str.lower()
    P["spot"] = P["section"] + "@" + P.barcode
    epi = P["n_Epithelium (INOS+)_100um"].fillna(0) + P["n_Epithelium (INOS-)_100um"].fillna(0)
    tot = pd.to_numeric(P["n_cells_100um"], errors="coerce")
    P["epi"] = np.where(tot > 0, epi / tot, np.nan)
    P["mac"] = np.where(tot - epi > 0, pd.to_numeric(P["n_Macrophages_100um"], errors="coerce") / (tot - epi), np.nan)
    S = pd.read_csv(CFG.visium_spots, sep="\t",
                    dtype={"patient": str, "section": str, "spot": str})
    S = S.merge(P[["spot", "epi", "mac"]], on="spot", how="left")
    SP = SP.merge(S[["spot", "x_um", "y_um"]], on="spot", how="left")

    # 1) 9-channel correlation matrix (median across sections)
    PROG = ["glycolysis", "gluconeogenesis", "pentose_phosphate", "tca_cycle", "fatty_acid_oxidation",
            "lipid_droplet", "membrane_lipid_remodeling", "glutamine_metabolism", "glutathione_metabolism"]
    Tt = pd.read_parquet(CFG.legacy_terrain_tiles)
    Tt = Tt[Tt.rule == "extended"]
    mats = []
    for sec, d in Tt.groupby("section"):
        if len(d) >= 30:
            mats.append(d[PROG].corr(method="spearman").to_numpy())
    R = np.nanmedian(np.stack(mats), axis=0)
    pd.DataFrame(R, index=PROG, columns=PROG).to_csv(PC / "tables/visium_9ch_corr_matrix.tsv", sep="\t")

    # 2) PCA scree (9 channels, within-section z)
    Z = Tt.groupby("section")[PROG].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) or 1)).dropna().to_numpy()
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    var = (s ** 2) / (s ** 2).sum() * 100
    pd.DataFrame({"PC": [f"PC{i+1}" for i in range(len(var))], "variance_explained_pct": var}).to_csv(
        PC / "tables/visium_pca_scree.tsv", sep="\t", index=False)

    # 3) per-section metric-endpoint correlations
    rows = []
    for sec, d in T.groupby("section"):
        if len(d) < 30:
            continue
        for m in ("MB", "NMI", "E_perp", "slope", "D"):
            for e, col in (("CODEX_epithelium", "frac_epi"), ("CODEX_macrophage", "frac_mac_nonepi"),
                           ("myeloid_RNA_sig7", "mk")):
                dd = d[[m, col]].dropna()
                if len(dd) >= 10:
                    rows.append(dict(section=sec, metric=m, endpoint=e, rho=float(stats.spearmanr(dd[m], dd[col]).correlation), n=len(dd)))
            dd = d[["MB", "NMI"]].dropna()
            if len(dd) >= 10:
                rows.append(dict(section=sec, metric="DIFF", endpoint="CODEX_epithelium", rho=float(stats.spearmanr(d.MB, d.NMI).correlation), n=len(dd)))
    pd.DataFrame(rows).to_csv(PC / "tables/visium_codex_16sec_corrs.tsv", sep="\t", index=False)

    # 4) paired zones
    Zt = pd.read_csv(V2 / "tables/visium_terrain_zones_codex.tsv", sep="\t")
    pv = Zt.pivot_table(index=["section", "patient"], columns="zone",
                        values=["mac_nonepi", "epi", "mk"]).reset_index()
    pv.columns = ["_".join([c for c in col if c]).strip("_") for col in pv.columns.to_flat_index()]
    pv.to_csv(PC / "tables/visium_paired_zones_13.tsv", sep="\t", index=False)

    # 5) zone proportions across all sections with programme scores
    zrows = []
    for sec, d in Tt.groupby("section"):
        if len(d) < 30:
            continue
        z = d.copy()
        mb = z[PROG].mean(1)
        nmi = (z.lipid_droplet - z.fatty_acid_oxidation) / (z.lipid_droplet + z.fatty_acid_oxidation + 1e-6)
        q = mb.quantile([1/3, 2/3]).to_numpy()
        lab = np.full(len(z), "other", dtype=object)
        lab[(mb <= q[0]).to_numpy()] = "Low_MB_stroma"
        hi = (mb >= q[1]).to_numpy()
        lab[hi & (nmi >= nmi.median()).to_numpy()] = "Lipid_Patch"
        lab[hi & (nmi < nmi.median()).to_numpy()] = "Oxidative_Highland"
        vc = pd.Series(lab).value_counts(normalize=True)
        zrows.append(dict(section=sec, cohort=z.cohort.iloc[0], n_tiles=len(z),
                          **{k: float(vc.get(k, 0.0)) for k in ("Oxidative_Highland", "Lipid_Patch", "Low_MB_stroma", "other")}))
    ZP = pd.DataFrame(zrows)
    ZP.to_csv(PC / "tables/visium_48sec_zone_props.tsv", sep="\t", index=False)

    # 6) per-section 120x120 grids
    paired = [s for s in S.section.unique() if S[S.section == s][["epi", "mac"]].notna().any().any()]
    metas = []
    for sec in sorted(paired):
        d = SP[SP.section == sec].dropna(subset=["x_um", "y_um"])
        if len(d) < 50:
            continue
        x, y = d.x_um.to_numpy(), d.y_um.to_numpy()
        pad = 400
        gx = np.linspace(x.min() - pad, x.max() + pad, 120)
        gy = np.linspace(y.min() - pad, y.max() + pad, 120)
        mask = hull_mask(x, y, gx, gy)
        # raw 400um binning
        ix = np.floor((x - gx[0]) / 400).astype(int); iy = np.floor((y - gy[0]) / 400).astype(int)
        raw = np.full((120, 120), np.nan); cnt = np.zeros((120, 120))
        acc = np.zeros((120, 120));
        for xx, yy, v in zip(ix, iy, d.NMI_LD_FAO.to_numpy()):
            if 0 <= xx < 120 and 0 <= yy < 120:
                acc[xx, yy] += v; cnt[xx, yy] += 1
        raw = np.where(cnt >= 3, acc / np.maximum(cnt, 1), np.nan)
        nmi = gauss_grid(x, y, d.NMI_LD_FAO.to_numpy(float), gx, gy, 100.0, mask)
        mm = S[S.section == sec]
        epi_f = gauss_grid(mm.x_um.to_numpy(), mm.y_um.to_numpy(), mm.epi.to_numpy(float), gx, gy, 100.0, mask)
        mac_f = gauss_grid(mm.x_um.to_numpy(), mm.y_um.to_numpy(), mm.mac.to_numpy(float), gx, gy, 100.0, mask)
        save_npy(f"visium_grids/{sec}_grid_raw400.npy", raw)
        save_npy(f"visium_grids/{sec}_grid_nmi.npy", nmi)
        save_npy(f"visium_grids/{sec}_grid_codex_epi.npy", epi_f)
        save_npy(f"visium_grids/{sec}_grid_codex_mac.npy", mac_f)
        meta = dict(section=sec, width_um=float(gx[-1] - gx[0]), height_um=float(gy[-1] - gy[0]),
                    n_spots=int(len(d)), x_min=float(gx[0]), x_max=float(gx[-1]), y_min=float(gy[0]), y_max=float(gy[-1]),
                    nmi_p2=float(np.nanpercentile(nmi, 2)), nmi_p98=float(np.nanpercentile(nmi, 98)),
                    n_codex_spots=int(mm[["epi", "mac"]].notna().any(axis=1).sum()))
        json.dump(meta, open(PC / f"visium_grids/{sec}_meta.json", "w"), indent=1)
        metas.append(meta)
    log(f"visium grids {len(metas)}")


# ---------------------------------------------------------------- Xenium
def stage_xenium():
    CFG.require("gene_sets", "xenium_manifest")
    gs = pd.read_csv(CFG.gene_sets, sep="\t")
    LDG = [g for g in gs[gs.program == "lipid_droplet_go"].gene.astype(str)]
    FAOG = [g for g in gs[gs.program == "fatty_acid_degradation"].gene.astype(str)]
    META = pd.read_csv(V2 / "tables/xenium4_unmixing_and_2v2.tsv", sep="\t")
    rows = []
    for rec in CFG.xenium_samples():
        sid = int(rec["sample_key"])
        A = ad.read_h5ad(rec["h5ad"])
        A.var_names = A.var_names.astype(str)
        X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X))
        ld = np.asarray(X[:, [A.var_names.get_loc(g) for g in LDG if g in set(A.var_names)]].mean(1)).ravel()
        fao = np.asarray(X[:, [A.var_names.get_loc(g) for g in FAOG if g in set(A.var_names)]].mean(1)).ravel()
        nmi = (ld - fao) / (ld + fao + 1e-6)
        xy = np.asarray(A.obsm["spatial"], float)
        ct = A.obs["major_cell_type"].astype(str).to_numpy()
        n = len(xy)
        tree = cKDTree(xy); kk = min(K + 1, n)
        dist, idx = tree.query(xy, k=kk)
        rows_i = np.repeat(np.arange(n), kk - 1); cols = idx[:, 1:].ravel()
        W = sp.csr_matrix((np.ones(len(rows_i)), (rows_i, cols)), shape=(n, n))
        deg = np.asarray(W.sum(1)).ravel(); deg[deg == 0] = 1
        W = sp.diags(1 / deg) @ W
        tt = sorted(set(ct)); T = np.column_stack([(ct == t).astype(float) for t in tt])
        F = np.asarray(W @ T); mu = np.array([nmi[ct == t].mean() for t in tt])
        Y = np.asarray(W @ nmi).ravel(); C = F @ mu; R = Y - C
        # mac_c3 proxy: top-quartile mac module score among macrophages (real expression, not classifier)
        mod = ["SPP1", "FABP5", "PLIN2", "GPNMB", "CSTB", "S100A6"]
        mi = [A.var_names.get_loc(g) for g in mod if g in set(A.var_names)]
        ms = np.asarray(X[:, mi].mean(1)).ravel()
        mac = ct == "Macrophages"
        thr = np.quantile(ms[mac], 0.75) if mac.sum() > 20 else np.inf
        is3 = mac & (ms >= thr)
        # grids
        pad = 300
        gx = np.linspace(xy[:, 0].min() - pad, xy[:, 0].max() + pad, 200)
        gy = np.linspace(xy[:, 1].min() - pad, xy[:, 1].max() + pad, 200)
        mask = hull_mask(xy[:, 0], xy[:, 1], gx, gy, rad_um=120)
        Yg = None
        for nm, v in (("Y_nmi", Y), ("C_nmi", C), ("R_nmi", R), ("LD", ld), ("FAO", fao)):
            gg = gauss_grid(xy[:, 0], xy[:, 1], v, gx, gy, 45.0, mask)
            if nm == "Y_nmi":
                Yg = gg
            save_npy(f"xenium4_grids/{sid}_{nm}.npy", gg)
        # ROI: 800x800 window with max (mac_c3 count x |grad NMI|)
        gyx, gyy = np.gradient(ndimage.gaussian_filter(np.nan_to_num(Yg, nan=0.0), 1.0))
        grad = np.hypot(gyx, gyy)
        best, roi = -1, None
        step = max(1, int(800 / (gx[1] - gx[0])))
        ix3 = np.digitize(xy[is3, 0], gx) - 1; iy3 = np.digitize(xy[is3, 1], gy) - 1
        dens = np.zeros((len(gx), len(gy)))
        for a, b in zip(ix3, iy3):
            if 0 <= a < len(gx) and 0 <= b < len(gy):
                dens[a, b] += 1
        for i in range(0, len(gx) - step, step // 2):
            for j in range(0, len(gy) - step, step // 2):
                sc = dens[i:i + step, j:j + step].sum() * (grad[i:i + step, j:j + step].mean() + 1e-6)
                if sc > best:
                    best, roi = sc, (gx[i], gx[min(i + step, len(gx) - 1)], gy[j], gy[min(j + step, len(gy) - 1)])
        meta = dict(section=int(sid), width_um=float(gx[-1] - gx[0]), height_um=float(gy[-1] - gy[0]),
                    n_cells=int(n), x_min=float(gx[0]), x_max=float(gx[-1]), y_min=float(gy[0]), y_max=float(gy[-1]),
                    roi_box_um=[float(v) for v in roi], mac_c3_frac=float(is3.sum() / max(mac.sum(), 1)),
                    n_mac_c3=int(is3.sum()))
        json.dump(meta, open(PC / f"xenium4_grids/{sid}_meta.json", "w"), indent=1)
        # cells (all macrophages + 30k stratified others + 100% inside ROI)
        inroi = (xy[:, 0] >= roi[0]) & (xy[:, 0] <= roi[1]) & (xy[:, 1] >= roi[2]) & (xy[:, 1] <= roi[3])
        keep = mac | inroi
        others = np.where(~keep)[0]
        rng = np.random.default_rng(0)
        if len(others) > 30000:
            others = rng.choice(others, 30000, replace=False)
        sel = np.sort(np.concatenate([np.where(keep)[0], others]))
        pd.DataFrame(dict(x_um=xy[sel, 0], y_um=xy[sel, 1], cell_type=ct[sel], is_mac_c3=is3[sel].astype(int),
                          LD=ld[sel], FAO=fao[sel], NMI=nmi[sel], R_nmi=R[sel])).to_parquet(
            PC / f"xenium4_grids/{sid}_cells_real.parquet")
        # transect through ROI centre along steepest gradient
        cx, cy = (roi[0] + roi[1]) / 2, (roi[2] + roi[3]) / 2
        i0 = np.argmin(np.abs(gx - cx)); j0 = np.argmin(np.abs(gy - cy))
        gi, gj = gyx[i0, j0], gyy[i0, j0]
        ang = np.arctan2(gj, gi)
        L = 1250
        t = np.linspace(-L, L, 60)
        ax_, ay_ = cx + t * np.cos(ang), cy + t * np.sin(ang)
        band = 60.0
        recs = []
        for dd, px, py in zip(t, ax_, ay_):
            m = ((xy[:, 0] - px) ** 2 + (xy[:, 1] - py) ** 2) <= band ** 2
            if m.sum() == 0:
                continue
            recs.append(dict(dist_um=float(dd), FAO_mean=float(fao[m].mean()), LD_mean=float(ld[m].mean()),
                             NMI_mean=float(nmi[m].mean()), R_nmi_mean=float(R[m].mean()),
                             mac_c3_count=int(is3[m].sum()), mac_total_count=int(mac[m].sum()),
                             x_um=float(px), y_um=float(py)))
        pd.DataFrame(recs).to_csv(PC / f"xenium4_grids/{sid}_transect_AA.tsv", sep="\t", index=False)
        meta.update(Ax=float(ax_[0]), Ay=float(ay_[0]), Apx=float(ax_[-1]), Apy=float(ay_[-1]))
        json.dump(meta, open(PC / f"xenium4_grids/{sid}_meta.json", "w"), indent=1)
        m0 = META[META["sample"] == sid].iloc[0]
        for metric, pre in (("LD_minus_FAO", ""), ("lipid_droplet", ""), ("fatty_acid_oxidation", "")):
            rows.append(dict(sample=int(sid), metric=metric,
                             betaY=float(m0[f"betaY_{metric}"]), betaC=float(m0[f"betaC_{metric}"]),
                             betaR=float(m0[f"betaR_{metric}"]),
                             varR_frac=float(m0[f"varR_{metric}"] / m0[f"varY_{metric}"]),
                             r2_comp=np.nan,
                             mac_LD_high=float(m0.get("mac_LD_highSlope", np.nan)),
                             mac_LD_low=float(m0.get("mac_LD_lowSlope", np.nan)),
                             mac_LD_0_30=float(m0.get("mac_LD_dist_0_30", np.nan)),
                             mac_LD_30_60=float(m0.get("mac_LD_dist_30_60", np.nan)),
                             mac_LD_60_120=float(m0.get("mac_LD_dist_60_120", np.nan)),
                             mac_LD_gt120=float(m0.get("mac_LD_dist_120_1000000000.0", np.nan))))
        log(f"xenium {sid} done")
    pd.DataFrame(rows).to_csv(PC / "tables/xenium4_slope_and_zones.tsv", sep="\t", index=False)


# ---------------------------------------------------------------- GSE332850
def stage_gse():
    CFG.require("gene_sets", "gse332850_dir", "scrna_atlas")
    ann = pd.read_parquet(V2 / "tables_r2/gse332850_cell_annotation.parquet")
    Mo = pd.read_csv(V2 / "tables_r3/p0_residual_moran_nonnoise.tsv", sep="\t")
    with h5py.File(GSE / "matrix/cell_feature_matrix1.h5", "r") as f:
        panel = [g.decode() for g in f["matrix/features/name"][:]]
    gs = pd.read_csv(CFG.gene_sets, sep="\t")
    LDG = [g for g in gs[gs.program == "lipid_droplet_go"].gene.astype(str) if g in panel]
    FAOG = [g for g in gs[gs.program == "fatty_acid_degradation"].gene.astype(str) if g in panel]
    rows = []
    for smp, d in ann[ann["sample"] != "unassigned"].groupby("sample"):
        if len(d) < 500:
            continue
        xy = d[["x", "y"]].to_numpy(float)
        if not np.isfinite(xy).all():
            continue
        ld = d.LD.to_numpy(float); fao = d.FAO.to_numpy(float)
        nmi = (ld - fao) / (ld + fao + 1e-6)
        n = len(d)
        tree = cKDTree(xy); kk = min(K + 1, n)
        dist, idx = tree.query(xy, k=kk)
        rows_i = np.repeat(np.arange(n), kk - 1); cols = idx[:, 1:].ravel()
        W = sp.csr_matrix((np.ones(len(rows_i)), (rows_i, cols)), shape=(n, n))
        deg = np.asarray(W.sum(1)).ravel(); deg[deg == 0] = 1
        W = sp.diags(1 / deg) @ W
        ct = d.major.astype(str).to_numpy()
        tt = sorted(set(ct)); T = np.column_stack([(ct == t).astype(float) for t in tt])
        F = np.asarray(W @ T); mu = np.array([nmi[ct == t].mean() for t in tt])
        Y = np.asarray(W @ nmi).ravel(); C = F @ mu; R = Y - C
        gx = np.linspace(xy[:, 0].min() - 200, xy[:, 0].max() + 200, 120)
        gy = np.linspace(xy[:, 1].min() - 200, xy[:, 1].max() + 200, 120)
        mask = hull_mask(xy[:, 0], xy[:, 1], gx, gy, rad_um=80)
        save_npy(f"gse332850_grids/{smp}_Y_nmi.npy", gauss_grid(xy[:, 0], xy[:, 1], Y, gx, gy, 60.0, mask))
        save_npy(f"gse332850_grids/{smp}_R_nmi.npy", gauss_grid(xy[:, 0], xy[:, 1], R, gx, gy, 60.0, mask))
        mor = Mo[(Mo["sample"] == smp) & (Mo.metric == "NMI")]
        vc = C.var(); vr = R.var(); cov = np.cov(C, R)[0, 1]
        meta = dict(sample=smp, width_um=float(gx[-1] - gx[0]), height_um=float(gy[-1] - gy[0]), n_cells=int(n),
                    varR_frac=float(vr / Y.var()) if Y.var() > 0 else None,
                    r2_comp=float((vc + cov) ** 2 / (vc * Y.var())) if vc > 0 and Y.var() > 0 else None,
                    moran_I=float(mor.I.iloc[0]) if len(mor) else None,
                    mac_c3_of_mac_pct=float((d["sub"] == "3").sum() / max((d.major == "macrophage").sum(), 1) * 100))
        json.dump(meta, open(PC / f"gse332850_grids/{smp}_meta.json", "w"), indent=1)
        rows.append(meta)
    pd.DataFrame(rows).to_csv(PC / "tables/gse332850_grid_meta.tsv", sep="\t", index=False)
    # CV confusion matrix: real re-run of the grouped 5-fold model on the same features
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    A = ad.read_h5ad(CFG.scrna_atlas)
    gi = [A.var_names.get_loc(g) for g in panel if g in set(A.var_names)]
    genes = [g for g in panel if g in set(A.var_names)]
    rng = np.random.default_rng(1)
    idx = []
    for ct, dd in A.obs.groupby("cell_type_provisional"):
        ii = dd.index.to_numpy()
        idx.append(rng.choice(ii, min(2000, len(ii)), replace=False))
    sel = np.sort(np.concatenate(idx))
    sub = A[sel]
    X = sub.layers["counts"][:, gi].tocsr()
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    X = X.multiply((1e4 / lib)[:, None]).tocsr(); X.data = np.log1p(X.data)
    Xd = X.toarray().astype(np.float32)
    y = sub.obs.cell_type_provisional.astype(str).to_numpy(); pat = sub.obs.patient.astype(str).to_numpy()
    cm = None; labels = sorted(set(y))
    for tr, te in GroupKFold(n_splits=5).split(Xd, y, pat):
        mu, sd = Xd[tr].mean(0), Xd[tr].std(0); sd[sd == 0] = 1
        clf = LogisticRegression(C=1.0, max_iter=200, tol=1e-3).fit((Xd[tr] - mu) / sd, y[tr])
        pr = clf.predict((Xd[te] - mu) / sd)
        m = pd.crosstab(pd.Series(y[te], name="true"), pd.Series(pr, name="pred"))
        cm = m if cm is None else cm.add(m, fill_value=0)
    cm = cm.reindex(index=labels, columns=labels, fill_value=0).astype(int)
    cm.to_csv(PC / "tables/endmember_cv_confusion_matrix.tsv", sep="\t")
    log(f"gse grids {len(rows)}; confusion {cm.values.sum()}")





# ---------------------------------------------------------------- scRNA
def stage_scrna():
    CFG.require("scrna_atlas", "gene_sets")
    import scanpy as sc
    A = ad.read_h5ad(CFG.scrna_atlas)
    # macrophage UMAP
    mac_obs = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")
    hep_obs = pd.read_parquet(V2 / "tables/scrna_hepatocyte_fine_obs.parquet")
    gs = pd.read_csv(CFG.gene_sets, sep="\t")

    def embed(sub, label_col, out, extra_genes):
        sub = sub.copy()
        sub.X = sub.layers["counts"].copy()
        sc.pp.normalize_total(sub, target_sum=1e4); sc.pp.log1p(sub)
        sc.pp.highly_variable_genes(sub, n_top_genes=2000)
        H = sub[:, sub.var.highly_variable].copy()
        sc.pp.scale(H, max_value=10); sc.tl.pca(H, n_comps=30, svd_solver="arpack")
        sc.external.pp.harmony_integrate(H, key="patient", basis="X_pca", max_iter_harmony=10)
        sc.pp.neighbors(H, n_neighbors=15, use_rep="X_pca_harmony")
        sc.tl.umap(H, min_dist=0.35, random_state=0)
        df = pd.DataFrame({"umap1": H.obsm["X_umap"][:, 0], "umap2": H.obsm["X_umap"][:, 1],
                           "subcluster": sub.obs[label_col].astype(str).to_numpy()}, index=sub.obs_names)
        for g in extra_genes:
            if g in sub.var_names:
                v = sub[:, g].X
                df[g] = (v.toarray().ravel() if sp.issparse(v) else np.asarray(v).ravel())
        df.to_parquet(PC / out)
        return df

    mac = A[np.where((A.obs.cell_type_provisional == "macrophage").to_numpy())[0]].copy()
    mac.obs["fine"] = mac_obs["fine_macrophage"].reindex(mac.obs_names).astype(str).to_numpy()
    for p in ["lipid_droplet", "fatty_acid_oxidation"]:
        mac.obs[p] = mac_obs[p].reindex(mac.obs_names).to_numpy()
    dm = embed(mac, "fine", "scrna/umap_mac_68k.parquet", ["SPP1", "FABP5", "PLIN2", "GPNMB", "TREM2", "MARCO", "VSIG4", "CD68"])
    log(f"mac umap {dm.shape}")
    hep = A[np.where((A.obs.cell_type_provisional == "hepatocyte").to_numpy())[0]].copy()
    hep.obs["fine"] = hep_obs["fine_hepatocyte"].reindex(hep.obs_names).astype(str).to_numpy()
    for p in ["lipid_droplet", "fatty_acid_oxidation"]:
        hep.obs[p] = hep_obs[p].reindex(hep.obs_names).to_numpy()
    dh = embed(hep, "fine", "scrna/umap_hep_78k.parquet", ["EPCAM", "GPC3", "HNF4A", "APOC1"])
    log(f"hep umap {dh.shape}")
    # global 80k stratified sample
    rng = np.random.default_rng(0)
    idx = []
    for ct, d in A.obs.groupby("cell_type_provisional"):
        ii = d.index.to_numpy()
        k = int(round(80000 * len(ii) / len(A.obs)))
        idx.append(rng.choice(ii, min(k, len(ii)), replace=False))
    sel = np.sort(np.concatenate(idx))
    G = A[sel].copy()
    G.X = G.layers["counts"].copy()
    sc.pp.normalize_total(G, target_sum=1e4); sc.pp.log1p(G)
    sc.pp.highly_variable_genes(G, n_top_genes=2000)
    G = G[:, G.var.highly_variable].copy()
    sc.pp.scale(G, max_value=10); sc.tl.pca(G, n_comps=30, svd_solver="arpack")
    sc.pp.neighbors(G, n_neighbors=15)
    sc.tl.umap(G, min_dist=0.3, random_state=0)
    pd.DataFrame({"umap1": G.obsm["X_umap"][:, 0], "umap2": G.obsm["X_umap"][:, 1],
                  "major_type": G.obs.cell_type_provisional.astype(str).to_numpy()}).to_parquet(PC / "scrna/umap_global_80k.parquet")
    log("global umap done")
    # patient proportions
    prop = A.obs.groupby(["patient", "cell_type_provisional"]).size().unstack(fill_value=0)
    prop = prop.div(prop.sum(1), axis=0).reset_index().rename(columns={"patient": "patient_raw"})
    pats = sorted(prop.patient_raw.astype(str))
    prop["anon_id"] = [f"P{i+1:02d}" for i in range(len(prop))]
    prop.drop(columns=["patient_raw"]).to_csv(PC / "tables/scrna_79pt_major_props.tsv", sep="\t", index=False)
    # dotplots
    def dot(df_obs, sub, col, genes, out):
        rows = []
        for cl, d in sub.obs.groupby(col):
            cells = sub[d.index]
            X = cells[:, [g for g in genes if g in cells.var_names]].X
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            gl = [g for g in genes if g in cells.var_names]
            for j, g in enumerate(gl):
                rows.append(dict(cluster=cl, gene=g, mean_expr=float(X[:, j].mean()), pct_expressed=float((X[:, j] > 0).mean())))
        pd.DataFrame(rows).to_csv(PC / f"tables/{out}", sep="\t", index=False)
    msub = A[np.where((A.obs.cell_type_provisional == "macrophage").to_numpy())[0]].copy()
    msub.obs["fine"] = mac_obs["fine_macrophage"].reindex(msub.obs_names).astype(str).to_numpy()
    dot(mac_obs, msub, "fine", ["CD68", "CD163", "TREM2", "SPP1", "GPNMB", "PLIN2", "FABP5", "APOC1", "MARCO", "VSIG4",
                                "C1QA", "FOLR2", "MRC1", "FCN1", "S100A8", "S100A9", "CXCL9", "CXCL10", "MKI67", "TOP2A"],
        "scrna_mac12_dotplot.tsv")
    hsub = A[np.where((A.obs.cell_type_provisional == "hepatocyte").to_numpy())[0]].copy()
    hsub.obs["fine"] = hep_obs["fine_hepatocyte"].reindex(hsub.obs_names).astype(str).to_numpy()
    dot(hep_obs, hsub, "fine", ["ALB", "APOB", "HNF4A", "GPC3", "AFP", "SPP1", "EPCAM", "MKI67", "TOP2A",
                                "CYP3A4", "ASGR1", "TTR", "SLC2A1", "HK2", "PKM", "CPT1A", "FABP1", "APOC3", "PLIN2", "ACACA"],
        "scrna_hep8_dotplot.tsv")
    log("scrna tables done")


# ---------------------------------------------------------------- clinical
def stage_clinical():
    if os.environ.get("METATERRAIN_ALLOW_PATIENT_LEVEL") != "1":
        raise RuntimeError(
            "stage_clinical writes a per-patient table. Set METATERRAIN_ALLOW_PATIENT_LEVEL=1 "
            "to run it locally; never commit or redistribute the output."
        )
    CFG.require("clinical_mash", "clinical_nonmash")

    def rd(path, c):
        d = pd.read_excel(path, header=1)
        d.columns = [str(x).replace("\n", " ").strip() for x in d.columns]
        d["cohort"] = c
        return d
    C = pd.concat([rd(CFG.clinical_mash, "MASH"),
                   rd(CFG.clinical_nonmash, "nonMASH")], ignore_index=True)
    C["raw"] = C["Patient"].astype(str).str.strip()
    C = C.drop_duplicates("raw").set_index("raw")
    F = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")
    H = pd.read_parquet(V2 / "tables/scrna_hepatocyte_fine_obs.parquet")
    pm = F.groupby(["patient", "fine_macrophage"]).size().unstack(fill_value=0); pm = pm.div(pm.sum(1), axis=0)
    ph = H.groupby(["patient", "fine_hepatocyte"]).size().unstack(fill_value=0); ph = ph.div(ph.sum(1), axis=0)
    D = pd.DataFrame(index=pm.index)
    D["mac_c3_frac"] = pm.get("3", 0.0)
    D["mac_c2_frac"] = pm.get("2", 0.0)
    D["mac_c9_frac"] = pm.get("9", 0.0)
    D["mac_c4_frac"] = pm.get("4", 0.0)
    D["LAM_Kupffer_ratio"] = pm.get("3", 0.0) / pm.get("8", pd.Series(1e-6, index=pm.index)).replace(0, 1e-6)
    D["hep_c6_frac"] = ph.get("6", 0.0)
    D = D.join(C, how="inner")
    out = pd.DataFrame({
        "MASH_status": np.where(D["cohort"] == "MASH", "MASH", "nonMASH"),
        "MVI": pd.to_numeric(D["Venous_invasion"], errors="coerce"),
        "BCLC_stage": D["BCLC_stage"].astype(str),
        "mac_c3_frac": D["mac_c3_frac"], "LAM_Kupffer_ratio": D["LAM_Kupffer_ratio"],
        "hep_c6_frac": D["hep_c6_frac"], "mac_c2_frac": D["mac_c2_frac"],
        "mac_c9_frac": D["mac_c9_frac"], "mac_c4_frac": D["mac_c4_frac"],
        "FPS_time": pd.to_numeric(D["FPS_time"], errors="coerce"),
        "Relapse_event": (pd.to_numeric(D["Relapse_state (Yes=0)"], errors="coerce") == 0).astype(int),
        "OS_time": pd.to_numeric(D["OS_time"], errors="coerce"),
        "OS_event": (pd.to_numeric(D["OS_state (Yes=0)"], errors="coerce") == 0).astype(int),
    })
    order = np.random.default_rng(2026).permutation(len(out))
    out = out.iloc[order].reset_index(drop=True)
    out.insert(0, "anon_id", [f"P{i+1:02d}" for i in range(len(out))])
    out.to_csv(PC / "clinical/private_79_plotdata.tsv", sep="\t", index=False)
    # copy prior tables
    n = 0
    for d in ("tables_r2", "tables_r3", "tables_final"):
        src = V2 / d
        for f in list(src.glob("*.tsv")) + list(src.glob("*.json")):
            shutil.copy2(f, PC / "tables" / f"{d}__{f.name}")
            n += 1
    log(f"clinical rows {len(out)}; copied {n} tables")


# ---------------------------------------------------------------- manifest
def stage_manifest():
    entries, missing = [], []
    for f in sorted(PC.rglob("*")):
        if f.is_dir() or f.name == "manifest.json":
            continue
        rec = dict(path=str(f.relative_to(PC)), bytes=f.stat().st_size)
        if f.suffix == ".npy":
            a = np.load(f, mmap_mode="r")
            rec["shape"] = list(a.shape)
            rec["nan_frac"] = float(np.isnan(a).mean())
        elif f.suffix in (".tsv", ".csv"):
            try:
                d = pd.read_csv(f, sep="\t")
                rec["rows"], rec["cols"] = int(d.shape[0]), int(d.shape[1])
                rec["columns"] = list(map(str, d.columns))[:20]
            except Exception:
                rec["rows"] = None
        elif f.suffix == ".json":
            rec["json_keys"] = sorted(list(json.load(open(f)).keys()))[:15]
        elif f.suffix == ".parquet":
            d = pd.read_parquet(f)
            rec["rows"], rec["cols"] = int(d.shape[0]), int(d.shape[1])
            rec["columns"] = list(map(str, d.columns))
        entries.append(rec)
    # explicit missing checks
    expect = []
    for rec in CFG.xenium_samples():
        sid = int(rec["sample_key"])
        expect += [f"xenium4_grids/{sid}_Y_nmi.npy", f"xenium4_grids/{sid}_C_nmi.npy",
                   f"xenium4_grids/{sid}_R_nmi.npy", f"xenium4_grids/{sid}_transect_AA.tsv"]
    always = ["tables/visium_9ch_corr_matrix.tsv", "tables/visium_pca_scree.tsv",
              "tables/visium_codex_16sec_corrs.tsv", "tables/visium_paired_zones_13.tsv",
              "tables/visium_48sec_zone_props.tsv", "tables/endmember_cv_confusion_matrix.tsv",
              "tables/xenium4_slope_and_zones.tsv", "tables/scrna_79pt_major_props.tsv",
              "tables/scrna_mac12_dotplot.tsv", "tables/scrna_hep8_dotplot.tsv",
              "clinical/private_79_plotdata.tsv", "scrna/umap_mac_68k.parquet",
              "scrna/umap_hep_78k.parquet", "scrna/umap_global_80k.parquet"]
    for e in always + expect:
        if not (PC / e).exists():
            missing.append(e)
    man = dict(generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               root=str(PC), n_files=len(entries), total_bytes=int(sum(e["bytes"] for e in entries)),
               missing=missing, files=entries)
    json.dump(man, open(PC / "manifest.json", "w"), indent=1)
    log(f"manifest files={len(entries)} missing={len(missing)}")
    return man


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("visium", "all"):
        stage_visium()
    if stage in ("xenium", "all"):
        stage_xenium()
    if stage in ("gse", "all"):
        stage_gse()
    if stage in ("scrna", "all"):
        stage_scrna()
    if stage in ("clinical", "all"):
        stage_clinical()
    if stage in ("manifest", "all"):
        stage_manifest()
    log("stage done: " + stage)
