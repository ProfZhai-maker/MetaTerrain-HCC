"""A2: cross-cancer Xenium (OVCA, PRAD) unmixing + method benchmark vs HCC Xenium.

Real data only: Zenodo 20934900 SpatialFusion preprocessed benchmark.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
A2 = V2 / "A2_pancancer_xenium_benchmark"
RAW = CFG.pancancer_dir
(A2 / "tables").mkdir(parents=True, exist_ok=True)
(A2 / "figures").mkdir(parents=True, exist_ok=True)
K = 30

MAP = {"glycolysis": "glycolysis", "gluconeogenesis": "gluconeogenesis_go", "pentose_phosphate": "pentose_phosphate",
       "tca_cycle": "tca_cycle", "fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go",
       "membrane_lipid_remodeling": "membrane_lipid_remodel_go", "glutamine_metabolism": "glutamine_glutamate",
       "glutathione_metabolism": "glutathione"}
PROG = list(MAP)
CFG.require("gene_sets", "pancancer_dir", "xenium_manifest")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}

LIN = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1"],
    "macrophage": ["CD68", "CD163", "C1QA", "C1QB", "MRC1", "MSR1", "LYZ"],
    "T_NK": ["CD3D", "CD3E", "CD2", "CD8A", "NKG7", "GNLY"],
    "B_plasma": ["MS4A1", "CD79A", "MZB1", "IGKC"],
    "fibro_SMC": ["COL1A1", "COL1A2", "DCN", "LUM", "ACTA2", "TAGLN"],
    "endothelial": ["PECAM1", "VWF", "KDR", "EMCN"],
}
LAM_MARK = ["SPP1", "FABP5", "PLIN2"]
LAM_PROXY = ["PLIN2", "TREM2"]


def log(m):
    print(f"[A2] {m}", flush=True)


def counts_of(A):
    if "counts" in A.layers:
        return A.layers["counts"].tocsr()
    X = A.X
    return X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))


def norm_log(X):
    lib = np.asarray(X.sum(1)).ravel().astype(float)
    lib[lib == 0] = 1
    L = X.multiply((1e4 / lib)[:, None]).tocsr()
    L.data = np.log1p(L.data)
    return L


def canon(lbl):
    s = str(lbl).lower()
    if "mac" in s or "myeloid" in s or "mono" in s: return "macrophage"
    if "epi" in s or "tumor" in s or "tumour" in s or "cancer" in s or "malignant" in s: return "epithelial"
    if "t_" in s or "t cell" in s or "tcell" in s or "nk" in s or "cd8" in s or "cd4" in s: return "T_NK"
    if "b_" in s or "b cell" in s or "bcell" in s or "plasma" in s: return "B_plasma"
    if "fibro" in s or "smc" in s or "smooth" in s or "stroma" in s: return "fibro_SMC"
    if "endo" in s or "vasc" in s: return "endothelial"
    return "other"


def annotate(A, L, xy, tag):
    """Use the benchmark's own annotation when present (canonicalised), else Leiden + markers."""
    prio = [c for c in ("major_celltype", "major_cell_type", "celltypes", "cell_type", "annotation", "major_type")
            if c in A.obs.columns]
    for c in prio:
        vals = A.obs[c].astype(str)
        if 3 <= vals.nunique() <= 40:
            canon_vals = np.array([canon(v) for v in vals])
            vc = pd.Series(canon_vals).value_counts().to_dict()
            if len(vc) >= 3:
                log(f"{tag}: using existing '{c}' -> {vc}")
                return canon_vals, c
    import scanpy as sc
    T = ad.AnnData(X=L.copy())
    T.obs_names = A.obs_names
    sc.pp.highly_variable_genes(T, n_top_genes=2000)
    T = T[:, T.var.highly_variable].copy()
    sc.pp.scale(T, max_value=10)
    sc.tl.pca(T, n_comps=30)
    sc.pp.neighbors(T, n_neighbors=15)
    sc.tl.leiden(T, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
    genes = pd.Index(A.var_names.astype(str))
    scores = {}
    for k, gl in LIN.items():
        ii = [genes.get_loc(g) for g in gl if g in genes]
        scores[k] = np.asarray(L[:, ii].mean(1)).ravel() if ii else np.zeros(A.n_obs)
    S = pd.DataFrame(scores)
    Z = (S - S.mean()) / S.std().replace(0, 1)
    Z = Z.fillna(0.0)
    cl = pd.Series(T.obs["leiden"].astype(str).to_numpy(), index=A.obs_names)
    prof = Z.groupby(cl.reindex(Z.index)).mean()
    mapping = {c: prof.loc[c].idxmax() for c in prof.index}
    out = cl.map(mapping).astype(str).to_numpy()
    log(f"{tag}: Leiden+markers -> {pd.Series(out).value_counts().to_dict()}")
    return out, "leiden_marker"


def sparse_knn(xy, k=8):
    tree = cKDTree(xy)
    d, idx = tree.query(xy, k=k + 1)
    n = len(xy)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    w = 1.0 / np.maximum(d[:, 1:].ravel(), 1e-6)
    W = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    rs = np.asarray(W.sum(1)).ravel(); rs[rs == 0] = 1
    return sp.diags(1 / rs) @ W, tree, d


def moran_sparse(v, W, n_perm=199, seed=0):
    z = v - v.mean(); den = (z ** 2).sum()
    if den == 0:
        return np.nan, np.nan, np.nan
    I = float(z @ (W @ z) / den)
    rng = np.random.default_rng(seed)
    null = np.array([float(zp @ (W @ zp) / den) for zp in (rng.permutation(z) for _ in range(n_perm))])
    p = (1 + (null >= I).sum()) / (1 + n_perm)
    return I, p, float((I - null.mean()) / (null.std() or 1))


def run_dataset(path, tag):
    A = ad.read_h5ad(path)
    log(f"{tag}: {A.shape}, layers={list(A.layers.keys())}, obsm={list(A.obsm.keys())}")
    xy = None
    cands = []
    for key in ("spatial", "spatial_he", "spatial_px", "X_spatial", "spatial_aligned"):
        if key in A.obsm:
            cands.append((key, np.asarray(A.obsm[key])[:, :2]))
    for a, b in (("X_coord", "Y_coord"), ("x_coord", "y_coord"), ("x", "y")):
        if {a, b}.issubset(A.obs.columns):
            cands.append((f"obs:{a}", A.obs[[a, b]].to_numpy(float)))
    for key, arr in cands:
        rng = np.nanmax(arr, 0) - np.nanmin(arr, 0)
        if np.all(np.isfinite(rng)) and rng.min() > 1.0:
            xy = arr
            log(f"{tag}: coordinates from '{key}' (range {rng.round(1).tolist()})")
            break
    assert xy is not None, f"{tag}: no usable spatial coordinates (all candidates degenerate)"
    X = counts_of(A)
    L = norm_log(X)
    genes = pd.Index(A.var_names.astype(str))
    scores = {}
    for k, gl in SETS.items():
        ii = [genes.get_loc(g) for g in gl if g in genes]
        scores[k] = np.asarray(L[:, ii].mean(1)).ravel() if len(ii) >= 3 else np.full(A.n_obs, np.nan)
    S = pd.DataFrame(scores)
    celltype, ct_src = annotate(A, L, xy, tag)
    W, tree, dknn = sparse_knn(xy, k=8)
    # neighbourhood composition via k=30
    Wc, _, _ = sparse_knn(xy, k=K)
    types = sorted(set(celltype))
    T = np.column_stack([(celltype == t).astype(float) for t in types])
    F = np.asarray(Wc @ T)
    rows = []
    for metric, col in (("FAO", "fatty_acid_oxidation"), ("LD", "lipid_droplet")):
        y = S[col].to_numpy(float)
        mu = np.array([np.average(y, weights=F[:, j]) if F[:, j].sum() > 1e-9 else y.mean()
                       for j in range(F.shape[1])])
        C = F @ mu
        Yn = np.asarray(Wc @ y).ravel()
        R = Yn - C
        vy, vc, vr, cv = Yn.var(), C.var(), R.var(), np.cov(C, R)[0, 1]
        I, pI, zI = moran_sparse(R, W)
        pred = np.asarray(W @ R).ravel()
        loo = stats.spearmanr(R, pred).correlation
        rows.append(dict(dataset=tag, metric=metric, n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                         varY=vy, varC=vc, varR=vr, two_cov=2 * cv, varR_frac=vr / vy, varC_frac=vc / vy,
                         two_cov_frac=2 * cv / vy, r2_comp=(vc + cv) ** 2 / (vc * vy) if vc > 0 else np.nan,
                         one_minus_r2=1 - (vc + cv) ** 2 / (vc * vy) if vc > 0 else np.nan,
                         moran_I=I, moran_p=pI, moran_z=zI, loo_r=loo))
    S["DIFF"] = S.lipid_droplet - S.fatty_acid_oxidation
    S["NMI"] = S.DIFF / (S.lipid_droplet + S.fatty_acid_oxidation + 1e-6)
    y = S.NMI.to_numpy(float)
    mu = np.array([np.average(y, weights=F[:, j]) if F[:, j].sum() > 1e-9 else y.mean()
                   for j in range(F.shape[1])])
    C = F @ mu; Yn = np.asarray(Wc @ y).ravel(); R = Yn - C
    vy, vc, vr, cv = Yn.var(), C.var(), R.var(), np.cov(C, R)[0, 1]
    I, pI, zI = moran_sparse(R, W)
    rows.append(dict(dataset=tag, metric="NMI", n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                     varY=vy, varC=vc, varR=vr, two_cov=2 * cv, varR_frac=vr / vy, varC_frac=vc / vy,
                     two_cov_frac=2 * cv / vy, r2_comp=(vc + cv) ** 2 / (vc * vy) if vc > 0 else np.nan,
                     one_minus_r2=1 - (vc + cv) ** 2 / (vc * vy) if vc > 0 else np.nan,
                     moran_I=I, moran_p=pI, moran_z=zI, loo_r=stats.spearmanr(R, np.asarray(W @ R).ravel()).correlation))
    # 9-channel collinearity
    P9 = S[PROG].dropna()
    Rm = P9.corr(method="spearman").to_numpy()
    iu = np.triu_indices(9, 1)
    Z = (P9 - P9.mean()) / P9.std()
    sv = np.linalg.svd(Z.to_numpy(), compute_uv=False)
    pc1 = float((sv ** 2 / (sv ** 2).sum())[0] * 100)
    # LAM benchmark
    mac = celltype == "macrophage"
    lam = np.full(A.n_obs, np.nan)
    lam_missing = [g for g in LAM_MARK if g not in genes]
    use = LAM_MARK if len([g for g in LAM_MARK if g in genes]) >= 2 else LAM_PROXY
    lam_def = "+".join(use) + ("" if use is LAM_MARK else " (proxy: SPP1/FABP5 absent from panel)")
    ii = [genes.get_loc(g) for g in use if g in genes]
    if len(ii) < 2:
        log(f"{tag}: LAM markers missing ({lam_missing}); benchmark skipped")
        return pd.DataFrame(rows), pd.DataFrame(), dict(dataset=tag, n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                                                         celltype_source=ct_src, n_types=len(types),
                                                         median_abs_rho=float(np.median(np.abs(Rm[iu]))),
                                                         pc1_pct=pc1, lam_markers_missing=True)
    lams = np.asarray(L[:, ii].mean(1)).ravel()
    sd_lam = float(np.std(lams[mac])) if mac.sum() > 0 else 0.0
    if sd_lam == 0 or not np.isfinite(sd_lam):
        log(f"{tag}: LAM proxy constant (sd=0, definition {lam_def}); benchmark skipped")
        return pd.DataFrame(rows), pd.DataFrame(), dict(dataset=tag, n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                                                         celltype_source=ct_src, n_types=len(types),
                                                         median_abs_rho=float(np.median(np.abs(Rm[iu]))),
                                                         pc1_pct=pc1, lam_constant=True, lam_definition=lam_def)
    lam[mac] = stats.zscore(lams[mac])
    lam_hi = np.zeros(A.n_obs, bool)
    finite = mac & np.isfinite(lam)
    if finite.sum() < 50:
        log(f"{tag}: LAM proxy non-finite for most macrophages; benchmark skipped")
        return pd.DataFrame(rows), pd.DataFrame(), dict(dataset=tag, n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                                                         celltype_source=ct_src, n_types=len(types),
                                                         median_abs_rho=float(np.median(np.abs(Rm[iu]))),
                                                         pc1_pct=pc1, lam_nonfinite=True, lam_definition=lam_def)
    q75 = float(np.nanquantile(lam[finite], 0.75))
    lam_hi[finite] = lam[finite] > q75
    tie_frac = float((lam[finite] == q75).mean())
    # strategies
    grid = np.floor(xy / 400).astype(int)
    gkey = pd.Series(grid[:, 0] * 100000 + grid[:, 1])
    grid_nmi = gkey.map(S.groupby(gkey.values).NMI.mean()).to_numpy()
    strat = {"Raw_LD": S.lipid_droplet.to_numpy(float), "Raw_FAO": S.fatty_acid_oxidation.to_numpy(float),
             "DIFF": S.DIFF.to_numpy(float), "Grid_400um_NMI": grid_nmi,
             "MetaTerrain_NMI": S.NMI.to_numpy(float), "MetaTerrain_R": R}
    bench = []
    for name, v in strat.items():
        if mac.sum() < 50:
            continue
        sel_auc = finite & np.isfinite(v)
        try:
            a_hi = v[sel_auc & lam_hi]; a_lo = v[sel_auc & ~lam_hi]
            if len(a_hi) >= 20 and len(a_lo) >= 20 and tie_frac <= 0.5:
                auc = stats.mannwhitneyu(a_hi, a_lo).statistic / (len(a_hi) * len(a_lo))
            else:
                auc = np.nan
        except Exception:
            auc = np.nan
        # partial spearman controlling macrophage fraction, epithelial fraction, local depth
        Zc = np.column_stack([F[:, types.index("macrophage")] if "macrophage" in types else np.zeros(A.n_obs),
                              F[:, types.index("epithelial")] if "epithelial" in types else np.zeros(A.n_obs),
                              np.log1p(np.asarray(X.sum(1)).ravel())])
        sel = finite & np.isfinite(v)
        rr = stats.spearmanr(v[sel], lam[sel]).correlation
        Zs = np.column_stack([np.ones(sel.sum()), Zc[sel]])
        rv = stats.rankdata(v[sel]) - Zs @ np.linalg.lstsq(Zs, stats.rankdata(v[sel]), rcond=None)[0]
        rl = stats.rankdata(lam[sel]) - Zs @ np.linalg.lstsq(Zs, stats.rankdata(lam[sel]), rcond=None)[0]
        pr = stats.spearmanr(rv, rl).correlation
        # spatial coupling with local LAM density
        lamdens = np.asarray(Wc @ lam_hi.astype(float)).ravel()
        coup = stats.spearmanr(v, lamdens).correlation
        bench.append(dict(dataset=tag, lam_definition=lam_def, strategy=name, n_mac=int(mac.sum()), auroc=float(auc),
                          rho_raw=float(rr), rho_partial=float(pr),
                          retention=float(pr / rr) if rr not in (0, np.nan) else np.nan,
                          spatial_coupling=float(coup), lam_tie_frac=tie_frac))
    log(f"{tag}: benchmark rows {len(bench)}; collinearity median |rho| {np.median(np.abs(Rm[iu])):.3f}; PC1 {pc1:.1f}%")
    return pd.DataFrame(rows), pd.DataFrame(bench), dict(dataset=tag, n_cells=int(A.n_obs), n_genes=int(A.n_vars),
                                                         celltype_source=ct_src, n_types=len(types),
                                                         median_abs_rho=float(np.median(np.abs(Rm[iu]))),
                                                         pc1_pct=pc1,
                                                         types={t: int((celltype == t).sum()) for t in types})


def main():
    wanted = {"OVCA": "OVCA", "PRAD": "PRAD", "LUAD": "LUAD"}
    jobs = []
    for f in sorted(list(RAW.glob("*.h5ad")) + list(RAW.glob("*/*.h5ad"))):
        for key, tag in wanted.items():
            if key in f.name.upper():
                jobs.append((str(f), tag))
    log(f"found h5ad: {jobs}")
    rows, bench, meta = [], [], []
    for fn, tag in jobs:
        p = Path(fn)
        if not p.exists():
            log(f"MISSING {p}")
            continue
        if tag == "LUAD":
            log("LUAD: skipped for unmixing (Visium HD, 18k genes; kept as collinearity reference only)")
            continue
        r, b, m = run_dataset(p, tag)
        rows.append(r); bench.append(b); meta.append(m)
    # private HCC Xenium slices for benchmark only
    for rec in CFG.xenium_samples():
        f = rec["h5ad"]
        if not f.exists():
            continue
        r, b, m = run_dataset(f, rec["display_label"])
        bench.append(b); meta.append(m)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(A2 / "tables/tables_A2__pancancer_unmixing.tsv", sep="\t", index=False)
    if bench:
        pd.concat(bench, ignore_index=True).to_csv(A2 / "tables/tables_A2__method_benchmark.tsv", sep="\t", index=False)
    json.dump(meta, open(A2 / "tables/A2_datasets.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
