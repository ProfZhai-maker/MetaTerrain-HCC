"""MetaTerrain 2.0 Step 4: continuous terrain + Y=C+R unmixing on private Xenium sections.

The section list is read from the local manifest configured as
``inputs.xenium_manifest`` (columns: sample_key, display_label, h5ad, group).
Per-section clinical covariates are deliberately NOT part of this script; they
are not required by any statistic computed here and remain in the local
clinical workbook.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
(V2 / "tables").mkdir(parents=True, exist_ok=True)
MAP = {"glycolysis": "glycolysis", "gluconeogenesis": "gluconeogenesis_go", "pentose_phosphate": "pentose_phosphate",
       "tca_cycle": "tca_cycle", "fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go",
       "membrane_lipid_remodeling": "membrane_lipid_remodel_go", "glutamine_metabolism": "glutamine_glutamate",
       "glutathione_metabolism": "glutathione"}
CFG.require("gene_sets", "xenium_manifest")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}
K = int(CFG.params.get("knn", 20))


def scores(A, genes):
    idx = [A.var_names.get_loc(g) for g in genes if g in set(A.var_names)]
    X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X))
    return np.asarray(X[:, idx].mean(1)).ravel()


def run_sample(rec):
    sid = int(rec["sample_key"])
    A = ad.read_h5ad(rec["h5ad"])
    A.var_names = A.var_names.astype(str)
    xy = np.asarray(A.obsm["spatial"], float)
    ct = A.obs["major_cell_type"].astype(str).to_numpy()
    sc = pd.DataFrame({k: scores(A, v) for k, v in SETS.items()})
    sc["LD_minus_FAO"] = (sc.lipid_droplet - sc.fatty_acid_oxidation) / (sc.lipid_droplet + sc.fatty_acid_oxidation + 1e-6)
    tree = cKDTree(xy)
    dist, idx = tree.query(xy, k=K + 1)
    n = len(xy)
    rows = np.repeat(np.arange(n), K)
    cols = idx[:, 1:].ravel()
    Adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    Adj = Adj.multiply(1.0 / K)
    types = sorted(set(ct))
    T = np.zeros((n, len(types)))
    for j, t in enumerate(types):
        T[:, j] = (ct == t).astype(float)
    F = np.asarray(Adj @ T)
    mac_j = types.index("Macrophages") if "Macrophages" in types else None
    M = F[:, mac_j] if mac_j is not None else np.zeros(n)
    out = dict(sample=sid, label=rec["display_label"], cells=int(n))
    if rec.get("group"):
        out["group"] = rec["group"]
    for prog in ("lipid_droplet", "fatty_acid_oxidation", "LD_minus_FAO"):
        s = sc[prog].to_numpy(float)
        mu = np.array([s[ct == t].mean() for t in types])
        Y = np.asarray(Adj @ s).ravel()
        C = F @ mu
        R = Y - C
        sy = Y.std() or 1
        sm = M.std() or 1

        def slope(v):
            vv = (v - v.mean()) / sy
            mm = (M - M.mean()) / sm
            return float(np.polyfit(mm, vv, 1)[0])

        out[f"betaY_{prog}"] = slope(Y)
        out[f"betaC_{prog}"] = slope(C)
        out[f"betaR_{prog}"] = slope(R)
        out[f"varY_{prog}"] = float(Y.var())
        out[f"varC_{prog}"] = float(C.var())
        out[f"varR_{prog}"] = float(R.var())
        out[f"covCR_{prog}"] = float(np.cov(C, R)[0, 1])
    # macrophage-intrinsic gradient along the LD-FAO contrast field
    nm = sc.LD_minus_FAO.to_numpy(float)
    S = np.abs(np.asarray(Adj @ nm) - nm)
    is_mac = ct == "Macrophages"
    if is_mac.sum() > 100:
        q = np.quantile(S[is_mac], 0.75)
        hi = is_mac & (S >= q)
        lo = is_mac & (S < q)
        out["mac_LD_highSlope"] = float(sc.lipid_droplet[hi].mean())
        out["mac_LD_lowSlope"] = float(sc.lipid_droplet[lo].mean())
        out["mac_FAO_highSlope"] = float(sc.fatty_acid_oxidation[hi].mean())
        out["mac_FAO_lowSlope"] = float(sc.fatty_acid_oxidation[lo].mean())
        out["mac_n_high"] = int(hi.sum()); out["mac_n_low"] = int(lo.sum())
        epi = np.where(ct == "Epithelial")[0]
        if len(epi) > 50:
            te = cKDTree(xy[epi])
            d, _ = te.query(xy[is_mac])
            bins = [(0, 30), (30, 60), (60, 120), (120, 1e9)]
            for a, b in bins:
                m = (d >= a) & (d < b)
                if m.sum() > 20:
                    out[f"mac_LD_dist_{a}_{b}"] = float(sc.lipid_droplet[is_mac][m].mean())
                    out[f"mac_FAO_dist_{a}_{b}"] = float(sc.fatty_acid_oxidation[is_mac][m].mean())
                    out[f"mac_n_dist_{a}_{b}"] = int(m.sum())
    return out


if __name__ == "__main__":
    records = CFG.xenium_samples()
    rows = [run_sample(rec) for rec in records]
    D = pd.DataFrame(rows)
    D.to_csv(V2 / "tables/xenium4_unmixing_and_2v2.tsv", sep="\t", index=False)
    grad_cols = [c for c in D.columns
                 if (c.startswith("mac_") and ("dist_" in c or "Slope" in c)) or c in ("sample", "group")]
    D[grad_cols].to_csv(V2 / "tables/xenium4_distance_gradients.tsv", sep="\t", index=False)
    pd.DataFrame([dict(sample=int(r["sample_key"]), label=r["display_label"], group=r["group"])
                  for r in records]).to_csv(V2 / "tables/xenium4_manifest.tsv", sep="\t", index=False)
    print(D.round(3).to_string(index=False))
