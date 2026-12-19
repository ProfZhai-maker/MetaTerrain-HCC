"""MetaTerrain 2.0 Step 2: fine subclusters of macrophages and hepatocytes + endmember library."""
from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from mtconfig import load

CFG = load()
V2 = CFG.work
(V2 / "tables").mkdir(parents=True, exist_ok=True)

MAP = {"glycolysis": "glycolysis", "gluconeogenesis": "gluconeogenesis_go", "pentose_phosphate": "pentose_phosphate",
       "tca_cycle": "tca_cycle", "fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go",
       "membrane_lipid_remodeling": "membrane_lipid_remodel_go", "glutamine_metabolism": "glutamine_glutamate",
       "glutathione_metabolism": "glutathione"}
PROG = list(MAP)
CFG.require("scrna_atlas", "gene_sets")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}

MARKERS = {
    "LAM": ["TREM2", "SPP1", "PLIN2", "GPNMB", "FABP5", "APOC1"],
    "Kupffer": ["C1QA", "MARCO", "VSIG4", "TIMD4"],
    "Mono": ["FCN1", "S100A8", "S100A9", "VCAN"],
    "M2": ["FOLR2", "CD163", "MRC1"],
    "Inflam": ["CXCL9", "CXCL10", "STAT1"],
    "Prolif": ["MKI67", "TOP2A"],
}
HEP_MARKERS = {
    "malignant": ["GPC3", "AFP", "SPP1", "EPCAM"],
    "diff": ["ALB", "APOB", "HNF4A"],
    "prolif": ["MKI67", "TOP2A"],
}


def programme_scores(A, prefix=""):
    genes = {g: i for i, g in enumerate(A.var_names.astype(str))}
    lib = np.asarray(A.layers["counts"].sum(1)).ravel().astype(float)
    lib[lib == 0] = 1
    C = A.layers["counts"].tocsr() if sp.issparse(A.layers["counts"]) else sp.csr_matrix(np.asarray(A.layers["counts"]))
    L = C.multiply((1e4 / lib)[:, None]).tocsr()
    L.data = np.log1p(L.data)
    out = {}
    for k, gl in SETS.items():
        idx = [genes[g] for g in gl if g in genes]
        if len(idx) < 3:
            continue
        out[k] = np.asarray(L[:, idx].mean(1)).ravel()
    for k, gl in {**MARKERS, **HEP_MARKERS}.items():
        idx = [genes[g] for g in gl if g in genes]
        if idx:
            out[f"mk_{k}"] = np.asarray(L[:, idx].mean(1)).ravel()
    return pd.DataFrame(out, index=A.obs_names), len(genes)


def cluster_subset(A, label, res_list=(0.3, 0.5), n_hvg=2500):
    print(f"[{label}] cells {A.n_obs}", flush=True)
    A.layers["counts"] = A.layers["counts"].astype(np.float32)
    A.X = A.layers["counts"].copy()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=min(n_hvg, A.n_vars - 1))
    A.raw = A
    A = A[:, A.var.highly_variable].copy()
    sc.pp.scale(A, max_value=10)
    sc.tl.pca(A, n_comps=30, svd_solver="arpack")
    sc.external.pp.harmony_integrate(A, key="patient", basis="X_pca", max_iter_harmony=20)
    sc.pp.neighbors(A, n_neighbors=15, use_rep="X_pca_harmony")
    for r in res_list:
        sc.tl.leiden(A, resolution=r, key_added=f"leiden_{r}", flavor="igraph", n_iterations=2, directed=False)
    scores, _ = programme_scores(ad.AnnData(X=None, obs=A.obs, var=pd.DataFrame(index=SETS and list(A.raw.var_names))), label)
    return A, scores


def run_celltype(ct, res=0.5):
    A = ad.read_h5ad(CFG.scrna_atlas, backed="r")
    keep = (A.obs.cell_type_provisional == ct).to_numpy()
    idx = np.where(keep)[0]
    sub = A[idx].to_memory()
    print(ct, sub.shape, flush=True)
    # scores on full panel (raw counts) before subsetting genes
    sc_df, ngenes = programme_scores(sub, ct)
    sub.obs = sub.obs.join(sc_df)
    sub.layers["counts"] = sub.layers["counts"].astype(np.float32)
    sub.X = sub.layers["counts"].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=2500)
    sub.raw = sub
    H = sub[:, sub.var.highly_variable].copy()
    sc.pp.scale(H, max_value=10)
    sc.tl.pca(H, n_comps=30, svd_solver="arpack")
    sc.external.pp.harmony_integrate(H, key="patient", basis="X_pca", max_iter_harmony=20)
    sc.pp.neighbors(H, n_neighbors=15, use_rep="X_pca_harmony")
    outs = {}
    for r in (0.3, 0.5):
        sc.tl.leiden(H, resolution=r, key_added=f"leiden_{r}", flavor="igraph", n_iterations=2, directed=False)
        outs[r] = H.obs[f"leiden_{r}"].astype(str)
    lab = outs[res]
    sub.obs[f"fine_{ct}"] = lab.values
    # marker means per cluster
    mk = [c for c in sub.obs.columns if c.startswith("mk_")]
    tab = sub.obs.groupby(f"fine_{ct}").agg(n=("patient", "size"), patients=("patient", "nunique"),
                                            **{p: (p, "mean") for p in PROG},
                                            **{m: (m, "mean") for m in mk}).reset_index()
    tab["celltype"] = ct
    tab.to_csv(V2 / f"tables/scrna_{ct}_subclusters.tsv", sep="\t", index=False)
    n_clusters = {r: int(outs[r].nunique()) for r in outs}
    sub.obs[["patient", "sample", "cell_type_provisional", f"fine_{ct}"] + PROG + mk].to_parquet(
        V2 / f"tables/scrna_{ct}_fine_obs.parquet")
    print(ct, "clusters", n_clusters, flush=True)
    return tab, n_clusters


if __name__ == "__main__":
    summary = {}
    for ct in ("macrophage", "hepatocyte"):
        tab, nc = run_celltype(ct, res=0.5)
        summary[ct] = dict(clusters=nc, rows=len(tab))
    json.dump(summary, open(V2 / "tables/step2_summary.json", "w"), indent=1)
    print(summary)
