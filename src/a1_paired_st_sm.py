"""A1: paired Visium (ST) + MALDI-MSI (SM) biochemical orthogonal validation.

Real data only: Zenodo 14986870 SpatialMETA. ST expression (counts) x SM m/z intensities,
already aligned to the same spot coordinates.
"""
from __future__ import annotations

import json
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
A1 = V2 / "A1_st_sm_validation"
for d in ("tables", "figures"):
    (A1 / d).mkdir(parents=True, exist_ok=True)
K = 6

MAP = {"glycolysis": "glycolysis", "gluconeogenesis": "gluconeogenesis_go", "pentose_phosphate": "pentose_phosphate",
       "tca_cycle": "tca_cycle", "fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go",
       "membrane_lipid_remodeling": "membrane_lipid_remodel_go", "glutamine_metabolism": "glutamine_glutamate",
       "glutathione_metabolism": "glutathione"}
PROG = list(MAP)
CFG.require("gene_sets", "st_sm_dir")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}

LINEAGE = {
    "tumour_epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "PAX8", "CA9", "VIM"],
    "macrophage": ["CD68", "CD163", "C1QA", "C1QB", "MRC1", "MSR1"],
    "T_cell": ["CD3D", "CD3E", "CD2", "CD8A", "IL7R"],
    "B_plasma": ["MS4A1", "CD79A", "MZB1", "IGKC"],
    "endothelial": ["PECAM1", "VWF", "KDR", "EMCN"],
    "fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM"],
    "mast_other": ["KIT", "CPA3", "TPSAB1", "CSF3R"],
}


def log(msg):
    print(f"[A1] {msg}", flush=True)


def load_pair(sample="Y7_T"):
    """Joint SpatialMETA object: columns = gene counts (ST) and m/z intensities (SM) on the same spots."""
    M = ad.read_h5ad(CFG.st_sm_dir / f"adata_joint_{sample}_raw.h5ad")
    v = pd.Index(M.var_names.astype(str))
    is_mz = np.isfinite(pd.to_numeric(v, errors="coerce").to_numpy())
    X = M.X.tocsr() if sp.issparse(M.X) else sp.csr_matrix(np.asarray(M.X))
    gi = np.where(~is_mz)[0]; mi = np.where(is_mz)[0]
    # ST gene block -> CP10K -> log1p
    G = X[:, gi].tocsr()
    lib = np.asarray(G.sum(1)).ravel(); lib[lib == 0] = 1
    L = G.multiply((1e4 / lib)[:, None]).tocsr(); L.data = np.log1p(L.data)
    genes = v[~is_mz]
    st = pd.DataFrame(index=[f"spot{i}" for i in range(M.n_obs)])
    st["x"] = M.obsm["spatial"][:, 0]; st["y"] = M.obsm["spatial"][:, 1]
    for k, gl in SETS.items():
        ii = [genes.get_loc(g) for g in gl if g in genes]
        st[k] = np.asarray(L[:, ii].mean(1)).ravel() if ii else np.nan
    for k, gl in LINEAGE.items():
        ii = [genes.get_loc(g) for g in gl if g in genes]
        st[f"lin_{k}"] = np.asarray(L[:, ii].mean(1)).ravel() if ii else np.nan
    st["depth"] = lib
    # SM m/z block -> TIC -> log1p
    S = X[:, mi].tocsr()
    tic = np.asarray(S.sum(1)).ravel(); tic[tic == 0] = 1
    Sn = S.multiply((1e3 / tic)[:, None]).tocsr(); Sn.data = np.log1p(Sn.data)
    return st, v[is_mz], Sn, M


def align(st_df, smdf, Sn):
    # exact coordinate match first, else kNN(k=6) IDW
    key_st = {(round(x, 3), round(y, 3)): i for i, (x, y) in enumerate(zip(st_df.x, st_df.y))}
    idx, dist = [], []
    tree = cKDTree(np.column_stack([st_df.x, st_df.y]))
    for x, y in zip(smdf.x, smdf.y):
        j = key_st.get((round(x, 3), round(y, 3)))
        if j is None:
            d, jj = tree.query([x, y], k=K)
            idx.append(jj); dist.append(np.median(d))
        else:
            idx.append(np.repeat(j, K)); dist.append(0.0)
    A = np.zeros((len(smdf), len(st_df)), dtype=np.float32)
    for i, js in enumerate(idx):
        js = np.atleast_1d(js)
        if js.size == 1:
            A[i, js[0]] = 1.0
        else:
            d = np.linalg.norm(np.column_stack([st_df.x.values[js], st_df.y.values[js]]) - np.array([[smdf.x.iloc[i], smdf.y.iloc[i]]]), axis=1)
            w = 1.0 / np.maximum(d, 1e-6)
            A[i, js] = w / w.sum()
    return A, float(np.median(dist)), float(np.mean([d == 0 for d in dist]))


def main():
    sample = "Y7_T"
    st, mz_index, Sn, M = load_pair(sample)
    log(f"spots {len(st)}  ST genes {M.n_vars - len(mz_index)}  SM m/z {len(mz_index)}")
    # same object -> exact 1:1 alignment by construction
    Ms = np.asarray(Sn.todense(), dtype=np.float32)
    frac_exact, med_nn = 1.0, 0.0
    log(f"alignment exact (shared object): {len(st)} spots")

    # composition basis (marker-score softmax), documented as no-external-reference proxy
    lin_cols = [c for c in st.columns if c.startswith("lin_")]
    Lz = st[lin_cols].apply(lambda s: (s - s.mean()) / (s.std() or 1))
    W = np.exp(Lz.to_numpy() * 1.5)
    F = W / W.sum(1, keepdims=True)

    st["DIFF"] = st.lipid_droplet - st.fatty_acid_oxidation
    st["NMI"] = (st.lipid_droplet - st.fatty_acid_oxidation) / (st.lipid_droplet + st.fatty_acid_oxidation + 1e-6)

    rows = []
    tree = cKDTree(np.column_stack([st.x, st.y]))
    d_nb, i_nb = tree.query(np.column_stack([st.x, st.y]), k=K + 1)
    for metric in ("FAO", "LD", "DIFF", "NMI"):
        col = {"FAO": "fatty_acid_oxidation", "LD": "lipid_droplet", "DIFF": "DIFF", "NMI": "NMI"}[metric]
        y = st[col].to_numpy(float)
        mu = np.array([np.average(y, weights=F[:, j]) for j in range(F.shape[1])])
        C = F @ mu
        R = y - C
        vy, vc, vr, cv = y.var(), C.var(), R.var(), np.cov(C, R)[0, 1]
        r2 = (vc + cv) ** 2 / (vc * vy) if vc > 0 else np.nan
        def moran(v):
            z = v - v.mean(); den = (z ** 2).sum()
            num = 0.0
            for i in range(len(z)):
                num += z[i] * z[i_nb[i, 1:]].mean()
            return num / den
        I = moran(R)
        rng = np.random.default_rng(0)
        null = np.array([moran(rng.permutation(R)) for _ in range(199)])
        pI = (1 + (null >= I).sum()) / 200
        pred = np.array([np.average(R[i_nb[i, 1:]], weights=1 / np.maximum(d_nb[i, 1:], 1e-6)) for i in range(len(R))])
        loo_r = stats.spearmanr(R, pred).correlation
        rows.append(dict(sample=sample, metric=metric, n=len(y), varY=vy, varC=vc, varR=vr,
                         covCR=cv, two_cov=2 * cv, varR_frac=vr / vy, varC_frac=vc / vy,
                         two_cov_frac=2 * cv / vy, r2_comp=r2, one_minus_r2=1 - r2,
                         moran_I=I, moran_p=pI, moran_z=(I - null.mean()) / (null.std() or 1), loo_r=loo_r))
        st[f"R_{metric}"] = R
        st[f"C_{metric}"] = C
    T = pd.DataFrame(rows)
    T.to_csv(A1 / "tables/tables_A1__unmixing_summary.tsv", sep="\t", index=False)
    log(T[["metric", "varR_frac", "r2_comp", "moran_I", "loo_r"]].round(3).to_string(index=False))

    # ---- SM metabolite associations
    mz = mz_index.astype(str)
    y_nmi = st.NMI.to_numpy(float)
    R_nmi = st.R_NMI.to_numpy(float)
    mb = st[PROG].to_numpy(float).mean(1)
    C_all = st.C_NMI.to_numpy(float)
    Z = np.column_stack([np.ones(len(st)), mb, C_all])
    def resid(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    rk = lambda v: stats.rankdata(v)
    ry, rR, rmb, rC = rk(y_nmi), rk(R_nmi), rk(mb), rk(C_all)
    Zp = np.column_stack([np.ones(len(st)), rmb, rC])
    res_y = ry - Zp @ np.linalg.lstsq(Zp, ry, rcond=None)[0]
    res_R = rR - Zp @ np.linalg.lstsq(Zp, rR, rcond=None)[0]
    Msr = np.apply_along_axis(stats.rankdata, 0, Ms)
    Msr = Msr - Msr.mean(0)
    def corr_with(target):
        t = target - target.mean()
        num = Msr.T @ t
        den = np.sqrt((Msr ** 2).sum(0) * (t ** 2).sum())
        return num / np.maximum(den, 1e-12)
    rho_raw_nmi = corr_with(ry)
    rho_part_nmi = corr_with(res_y)
    rho_part_R = corr_with(res_R)
    from statsmodels.stats.multitest import multipletests
    q = multipletests(np.abs(rho_part_R), method="fdr_bh")[1]
    sig = q < 0.05
    top = pd.DataFrame({"mz": mz, "rho_raw_NMI": rho_raw_nmi, "rho_partial_NMI": rho_part_nmi,
                        "rho_partial_R": rho_part_R, "q_partial_R": q}) \
        .sort_values("rho_partial_R", key=np.abs, ascending=False)
    # spatial-block permutation P for the top 50 features (guards against autocorrelation inflation)
    nb_ = 6
    bx_ = np.digitize(st.x, np.linspace(st.x.min(), st.x.max(), nb_ + 1)[1:-1])
    by_ = np.digitize(st.y, np.linspace(st.y.min(), st.y.max(), nb_ + 1)[1:-1])
    block_ = bx_ * nb_ + by_
    uniq = np.unique(block_)
    rng2 = np.random.default_rng(11)
    top50 = top.head(50).copy()
    bp = []
    for mzi in top50.index:
        x = Ms[:, mzi]
        r0 = stats.spearmanr(x, R_nmi).correlation
        null = []
        for _ in range(199):
            perm = rng2.permutation(len(uniq)); mp = dict(zip(uniq, perm))
            yp = R_nmi.copy()
            for b in uniq:
                src = mp[b]; isrc = np.where(block_ == src)[0]; idst = np.where(block_ == b)[0]
                if len(isrc) and len(idst):
                    yp[idst] = np.resize(R_nmi[isrc], len(idst))
            null.append(stats.spearmanr(x, yp).correlation)
        null = np.array([v for v in null if np.isfinite(v)])
        bp.append((1 + (np.abs(null) >= abs(r0)).sum()) / (1 + len(null)))
    top50["block_perm_p"] = bp
    top50.to_csv(A1 / "tables/tables_A1__top_metabolites_per_sample.tsv", sep="\t", index=False)
    top = top.merge(top50[["block_perm_p"]], left_index=True, right_index=True, how="left")
    log(f"SM features {len(mz)}, FDR<0.05 vs R: {int(sig.sum())}")

    # physical MS lipid-vs-FAO axis with split-half feature selection (no circularity)
    rng = np.random.default_rng(2026)
    half = rng.random(len(st)) < 0.5
    def axis_for(train_mask):
        yLD = st.lipid_droplet.to_numpy(float); yFAO = st.fatty_acid_oxidation.to_numpy(float)
        C_ld = corr_with(rk(yLD)) ; C_fao = corr_with(rk(yFAO))
        idx = np.arange(len(st))
        # recompute using only training spots
        Mtr = Msr[train_mask]
        def cc(t):
            t = t - t.mean(); num = Mtr.T @ t
            den = np.sqrt((Mtr ** 2).sum(0) * (t ** 2).sum())
            return num / np.maximum(den, 1e-12)
        a = cc(stats.rankdata(yLD[train_mask])); b = cc(stats.rankdata(yFAO[train_mask]))
        top_lip = np.argsort(a)[-50:]; top_fao = np.argsort(b)[-50:]
        ax = Msr[:, top_lip].mean(1) - Msr[:, top_fao].mean(1)
        return ax, top_lip, top_fao
    ax1, lip1, fao1 = axis_for(half)
    ax2, lip2, fao2 = axis_for(~half)
    ms_axis = np.where(half, ax2, ax1)  # out-of-fold axis per spot
    st["MS_axis"] = ms_axis

    # spatial block permutation (499) for MS axis vs NMI / R
    nb = 6
    bx = np.digitize(st.x, np.linspace(st.x.min(), st.x.max(), nb + 1)[1:-1])
    by = np.digitize(st.y, np.linspace(st.y.min(), st.y.max(), nb + 1)[1:-1])
    block = bx * nb + by
    def block_perm(x, y, n=499):
        r0 = stats.spearmanr(x, y).correlation
        rng2 = np.random.default_rng(7)
        null = []
        for _ in range(n):
            perm = rng2.permutation(len(np.unique(block)))
            mp = {b: perm[i] for i, b in enumerate(np.unique(block))}
            yb = np.array([y[block == mp[b]].mean() if (block == mp[b]).any() else np.nan for b in np.unique(block)])
            # permute block labels of y
            yperm = y.copy()
            for b in np.unique(block):
                src = mp[b]
                idx_src = np.where(block == src)[0]; idx_dst = np.where(block == b)[0]
                if len(idx_src) and len(idx_dst):
                    yperm[idx_dst] = np.resize(y[idx_src], len(idx_dst))
            null.append(stats.spearmanr(x, yperm).correlation)
        null = np.array([v for v in null if np.isfinite(v)])
        return r0, (1 + (np.abs(null) >= abs(r0)).sum()) / (1 + len(null))
    concord = []
    for name, col in (("NMI", "NMI"), ("R_NMI", "R_NMI"), ("LD", "lipid_droplet"), ("FAO", "fatty_acid_oxidation"), ("DIFF", "DIFF")):
        r0, p = block_perm(st["MS_axis"].to_numpy(float), st[col].to_numpy(float))
        concord.append(dict(sample="Y7_T", contrast=f"MS_axis_vs_{name}", rho=r0, block_perm_p=p,
                            n=len(st), n_blocks=int(len(np.unique(block)))))
    Cc = pd.DataFrame(concord)
    Cc.to_csv(A1 / "tables/tables_A1__st_sm_biochemical_concordance.tsv", sep="\t", index=False)
    log(Cc.round(3).to_string(index=False))

    # partial correlation of MS axis vs NMI controlling MB and composition
    r_part = stats.spearmanr(resid(ms_axis), res_y).correlation
    summ = dict(sample="Y7_T", spots=int(len(st)), sm_features=int(len(mz)), exact_frac=frac_exact,
                median_nn_um=med_nn, fdr_sig=int(sig.sum()), ms_axis_partial_NMI=r_part,
                block_perm_p_NMI=float(Cc.loc[Cc.contrast == "MS_axis_vs_NMI", "block_perm_p"].iloc[0]),
                block_perm_p_R=float(Cc.loc[Cc.contrast == "MS_axis_vs_R_NMI", "block_perm_p"].iloc[0]))
    json.dump(summ, open(A1 / "tables/A1_summary.json", "w"), indent=1)
    st.to_csv(A1 / "tables/A1_spot_table.tsv", sep="\t", index=False)
    top.head(200).to_csv(A1 / "tables/A1_top200_SM_features.tsv", sep="\t", index=False)
    log(json.dumps(summ))


if __name__ == "__main__":
    main()
