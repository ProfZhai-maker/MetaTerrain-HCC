"""A1 fix: correct BH q-values for partial Spearman rho, then rebuild the top table."""
from __future__ import annotations


import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

from mtconfig import load

CFG = load()
A1 = CFG.work / "A1_st_sm_validation"
MAP = {"fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go"}
PROG = ["glycolysis", "gluconeogenesis", "pentose_phosphate", "tca_cycle", "fatty_acid_oxidation",
        "lipid_droplet", "membrane_lipid_remodeling", "glutamine_metabolism", "glutathione_metabolism"]
CFG.require("gene_sets", "st_sm_dir")
SETS = {k: sorted(set(pd.read_csv(CFG.gene_sets, sep="\t")
                      .query("program == @v").gene.astype(str))) for k, v in MAP.items()}

M = ad.read_h5ad(CFG.st_sm_dir / "adata_joint_Y7_T_raw.h5ad")
v = pd.Index(M.var_names.astype(str))
is_mz = np.isfinite(pd.to_numeric(v, errors="coerce").to_numpy())
X = M.X.tocsr() if sp.issparse(M.X) else sp.csr_matrix(np.asarray(M.X))
S = X[:, np.where(is_mz)[0]].tocsr()
tic = np.asarray(S.sum(1)).ravel(); tic[tic == 0] = 1
Sn = S.multiply((1e3 / tic)[:, None]).tocsr(); Sn.data = np.log1p(Sn.data)
Ms = np.asarray(Sn.todense(), dtype=np.float32)

st = pd.read_csv(A1 / "tables/A1_spot_table.tsv", sep="\t")
R = st["R_NMI"].to_numpy(float)
C = st["C_NMI"].to_numpy(float)
MB = st[PROG].to_numpy(float).mean(1)
Z = np.column_stack([np.ones(len(st)), MB, C])
Zp = np.column_stack([np.ones(len(st)), stats.rankdata(MB), stats.rankdata(C)])
rR = stats.rankdata(R)
resR = rR - Zp @ np.linalg.lstsq(Zp, rR, rcond=None)[0]
Msr = np.apply_along_axis(stats.rankdata, 0, Ms)
Msr = Msr - Msr.mean(0)
t = resR - resR.mean()
num = Msr.T @ t
den = np.sqrt((Msr ** 2).sum(0) * (t ** 2).sum())
rho = num / np.maximum(den, 1e-12)
n = len(R)
tt = rho * np.sqrt((n - 2) / np.maximum(1 - rho ** 2, 1e-12))
p = 2 * stats.t.sf(np.abs(tt), n - 2)
q = multipletests(p, method="fdr_bh")[1]

full = pd.DataFrame({"mz": pd.to_numeric(v[is_mz]).round(6), "rho_partial_R": rho, "p_partial_R": p, "q_partial_R": q})
top = pd.read_csv(A1 / "tables/tables_A1__top_metabolites_per_sample.tsv", sep="\t")
top["mz"] = pd.to_numeric(top["mz"], errors="coerce").round(6)
top = top.drop(columns=["q_partial_R"], errors="ignore").merge(full, on="mz", how="left", suffixes=("", "_new"))
top = top[["mz", "rho_raw_NMI", "rho_partial_NMI", "rho_partial_R", "p_partial_R", "q_partial_R", "block_perm_p"]]
top = top.sort_values("rho_partial_R", key=np.abs, ascending=False).head(50)
top.to_csv(A1 / "tables/tables_A1__top_metabolites_per_sample.tsv", sep="\t", index=False)
full.sort_values("rho_partial_R", key=np.abs, ascending=False).head(200).to_csv(
    A1 / "tables/A1_top200_SM_features.tsv", sep="\t", index=False)

print("n features", len(full), "q<0.05:", int((full.q_partial_R < 0.05).sum()))
print("top50 pos/neg:", int((top.rho_partial_R > 0).sum()), int((top.rho_partial_R < 0).sum()),
      "block_perm<0.05:", int((top.block_perm_p < 0.05).sum()))
print(top.head(8).round(4).to_string(index=False))
