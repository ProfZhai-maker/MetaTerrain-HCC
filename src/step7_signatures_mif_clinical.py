"""MetaTerrain 2.0 Step 7: subcluster signatures, mIF target ranking, clinical MVI/KM."""
from __future__ import annotations

import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats

warnings.filterwarnings("ignore")
from mtconfig import load

CFG = load()
V2 = CFG.work
T2 = V2 / "tables_r2"; T2.mkdir(parents=True, exist_ok=True)
CFG.require("scrna_atlas")
CAND = ["CD68", "CD163", "TREM2", "SPP1", "GPNMB", "PLIN2", "CPT1A", "FABP5", "APOC1", "MARCO",
        "VSIG4", "FOLR2", "HNF4A", "GPC3", "EPCAM", "MKI67", "PDCD1", "HAVCR2", "FOXP3"]


def load_subset(ct):
    A = ad.read_h5ad(CFG.scrna_atlas)
    keep = (A.obs.cell_type_provisional == ct).to_numpy()
    sub = A[np.where(keep)[0]].copy()
    sub.X = sub.layers["counts"].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    fine = pd.read_parquet(V2 / f"tables/scrna_{ct}_fine_obs.parquet")
    col = f"fine_{ct}"
    sub.obs[col] = fine[col].reindex(sub.obs_names).astype(str).to_numpy()
    return sub


def de_table(sub, col, target, rest):
    sub.obs["_grp"] = np.where(sub.obs[col].astype(str).isin([target]), target,
                               np.where(sub.obs[col].astype(str).isin(rest), "rest", "other"))
    d = sub[sub.obs._grp != "other"].copy()
    sc.tl.rank_genes_groups(d, "_grp", groups=[target], reference="rest", method="wilcoxon", pts=True)
    r = sc.get.rank_genes_groups_df(d, group=target)
    r["contrast"] = f"{target}_vs_{'+'.join(rest)}"
    return r.head(30)


def auroc_from_ranks(sub, col, target, genes):
    y = sub.obs[col].astype(str).isin([target]).to_numpy()
    X = sub[:, [g for g in genes if g in sub.var_names]].X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    out = {}
    for j, g in enumerate([g for g in genes if g in sub.var_names]):
        v = X[:, j]
        if v[y].size < 5 or v[~y].size < 5:
            out[g] = np.nan; continue
        u = stats.mannwhitneyu(v[y], v[~y]).statistic
        out[g] = float(u / (y.sum() * (~y).sum()))
    return out


def main():
    results = []
    mac = load_subset("macrophage")
    hep = load_subset("hepatocyte")
    results.append(de_table(mac, "fine_macrophage", "3", [str(i) for i in range(12) if i != 3]))
    results.append(de_table(mac, "fine_macrophage", "8", [str(i) for i in range(12) if i != 8]))
    results.append(de_table(hep, "fine_hepatocyte", "2", ["1", "7"]))
    results.append(de_table(hep, "fine_hepatocyte", "6", ["1", "7"]))
    S = pd.concat(results, ignore_index=True)
    S = S.rename(columns={"names": "gene", "logfoldchanges": "log2FC", "pct_nz_group": "pct_in",
                          "pct_nz_reference": "pct_out", "pvals_adj": "p_adj"})
    S[["contrast", "gene", "log2FC", "pct_in", "pct_out", "p_adj"]].to_csv(T2 / "signatures_top30_all.tsv", sep="\t", index=False)
    print("signatures", len(S))

    # mIF specificity across candidate antibodies
    rows = []
    targets = [("macrophage", "fine_macrophage", "3"), ("macrophage", "fine_macrophage", "8"),
               ("hepatocyte", "fine_hepatocyte", "2"), ("hepatocyte", "fine_hepatocyte", "6"),
               ("hepatocyte", "fine_hepatocyte", "1"), ("hepatocyte", "fine_hepatocyte", "7")]
    for ct, col, lab in targets:
        sub = mac if ct == "macrophage" else hep
        g = [x for x in CAND if x in sub.var_names]
        au = auroc_from_ranks(sub, col, lab, g)
        X = sub[:, g].X
        X = X.toarray() if sp.issparse(X) else np.asarray(X)
        y = sub.obs[col].astype(str) == lab
        for j, gene in enumerate(g):
            v = X[:, j]
            rows.append(dict(target=f"{ct}_c{lab}", gene=gene, mean_expr=float(v[y].mean()),
                             pct_in=float((v[y] > 0).mean()), pct_out=float((v[~y] > 0).mean()),
                             auroc=au.get(gene, np.nan)))
    M = pd.DataFrame(rows)
    M.to_csv(T2 / "mif_antibody_specificity_ranking.tsv", sep="\t", index=False)
    print("mif rows", len(M))

    # ---------- clinical
    CFG.require("scrna_atlas", "clinical_mash", "clinical_nonmash")

    def rd(path, c):
        d = pd.read_excel(path, header=1)
        d.columns = [str(x).replace("\n", " ").strip() for x in d.columns]
        d["cohort"] = c
        return d
    C = pd.concat([rd(CFG.clinical_mash, "MASH"),
                   rd(CFG.clinical_nonmash, "nonMASH")], ignore_index=True)
    C["pid"] = C["Patient"].astype(str).str.strip()
    C = C.drop_duplicates("pid").set_index("pid")
    C["mvi"] = pd.to_numeric(C["Venous_invasion"], errors="coerce")
    C["rfs_t"] = pd.to_numeric(C["FPS_time"], errors="coerce")
    C["rfs_e"] = (pd.to_numeric(C["Relapse_state (Yes=0)"], errors="coerce") == 0).astype(int)
    C["os_t"] = pd.to_numeric(C["OS_time"], errors="coerce")
    C["os_e"] = (pd.to_numeric(C["OS_state (Yes=0)"], errors="coerce") == 0).astype(int)

    mo = mac.obs[["patient", "fine_macrophage"]].copy()
    ho = hep.obs[["patient", "fine_hepatocyte"]].copy()
    prof_m = mo.groupby(["patient", "fine_macrophage"]).size().unstack(fill_value=0)
    prof_m = prof_m.div(prof_m.sum(1), axis=0)
    prof_h = ho.groupby(["patient", "fine_hepatocyte"]).size().unstack(fill_value=0)
    prof_h = prof_h.div(prof_h.sum(1), axis=0)
    F = pd.DataFrame(index=prof_m.index)
    F["mac_c3"] = prof_m.get("3", 0)
    F["mac_c9"] = prof_m.get("9", 0)
    F["mac_c4"] = prof_m.get("4", 0)
    F["mac_c2"] = prof_m.get("2", 0)
    F["hep_c6"] = prof_h.get("6", 0)
    F["LAM_Kupffer"] = prof_m.get("3", 0) / prof_m.get("8", 1e-6).replace(0, 1e-6)

    # patient-level correlation mac_c3 vs exhausted T
    allct = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")  # has patient only
    A = ad.read_h5ad(CFG.scrna_atlas, backed="r")
    ct = A.obs.groupby(["patient", "cell_type_provisional"]).size().unstack(fill_value=0)
    ct = ct.div(ct.sum(1), axis=0)
    corr = []
    for c in ("exhausted_T", "Treg", "T_cell", "NK", "neutrophil"):
        if c in ct.columns:
            j = pd.concat([F["mac_c3"], ct[c]], axis=1).dropna()
            corr.append(dict(pair=f"mac_c3_vs_{c}", rho=float(stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1]).correlation),
                             p=float(stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1]).pvalue), n=len(j)))
    pd.DataFrame(corr).to_csv(T2 / "mac_subcluster_immune_corr.tsv", sep="\t", index=False)

    D = F.join(C, how="inner")
    # MVI: AUC + logistic OR
    out = []
    for f in ("mac_c3", "LAM_Kupffer"):
        d = D[[f, "mvi"]].dropna()
        if d.mvi.nunique() == 2 and len(d) > 30:
            auc = stats.mannwhitneyu(d.loc[d.mvi == 1, f], d.loc[d.mvi == 0, f]).statistic / (
                (d.mvi == 1).sum() * (d.mvi == 0).sum())
            out.append(dict(feature=f, metric="MVI_AUC", value=float(auc), n=len(d)))
            p = stats.mannwhitneyu(d.loc[d.mvi == 1, f], d.loc[d.mvi == 0, f]).pvalue
            out.append(dict(feature=f, metric="MVI_MWU_p", value=float(p), n=len(d)))
    pd.DataFrame(out).to_csv(T2 / "clinical_mvi_summary.tsv", sep="\t", index=False)

    # KM log-rank with median and maxstat splits
    def logrank(t, e, g):
        t = np.asarray(t, float); e = np.asarray(e, int); g = np.asarray(g, bool)
        times = np.unique(t[e == 1])
        O1 = E1 = V = 0.0
        for tt in times:
            n1 = (t >= tt).sum() - (g & (t >= tt)).sum()
            n1 = (g & (t >= tt)).sum(); n = (t >= tt).sum()
            d = ((t == tt) & (e == 1)).sum(); d1 = ((t == tt) & (e == 1) & g).sum()
            if n < 2:
                continue
            E1 += d * n1 / n
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
            O1 += d1
        chi = (O1 - E1) ** 2 / V if V > 0 else np.nan
        return chi, float(stats.chi2.sf(chi, 1)) if np.isfinite(chi) else np.nan

    km = []
    for f in ("mac_c3", "mac_c9", "mac_c4", "LAM_Kupffer"):
        for ep, tc, ec in (("RFS", "rfs_t", "rfs_e"), ("OS", "os_t", "os_e")):
            d = D[[f, tc, ec]].dropna()
            if len(d) < 30 or d[ec].sum() < 8:
                continue
            for how in ("median", "maxstat"):
                if how == "median":
                    cut = d[f].median()
                else:
                    qs = d[f].quantile(np.linspace(0.25, 0.75, 21)).unique()
                    best = None
                    for q in qs:
                        g = d[f] > q
                        if g.sum() < 0.25 * len(d) or (~g).sum() < 0.25 * len(d):
                            continue
                        chi, p = logrank(d[tc], d[ec], g)
                        if best is None or (p is not None and p < best[1]):
                            best = (q, p, chi)
                    if best is None:
                        continue
                    cut, p, chi = best
                g = (d[f] > cut).to_numpy()
                chi, p = logrank(d[tc], d[ec], g)
                km.append(dict(feature=f, endpoint=ep, split=how, cutoff=float(cut),
                               n_high=int(g.sum()), n_low=int((~g).sum()), events=int(d[ec].sum()),
                               chi2=float(chi) if np.isfinite(chi) else np.nan, p=float(p) if np.isfinite(p) else np.nan))
    pd.DataFrame(km).to_csv(T2 / "clinical_km_and_mvi_summary.tsv", sep="\t", index=False)
    json.dump(dict(patients=int(len(D)), mvi_pos=int((D.mvi == 1).sum()), sig_genes=int(len(S)),
                   mif_rows=int(len(M)), km_rows=len(km)),
              open(T2 / "step7_summary.json", "w"), indent=1)
    print("step7 done", len(km), "KM rows")


if __name__ == "__main__":
    main()
