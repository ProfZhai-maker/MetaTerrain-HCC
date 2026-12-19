"""Step 10 (P1): Visium partial association + Xenium leave-one-out bridge to mac_c3."""
from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
T3 = V2 / "tables_r3"; T3.mkdir(parents=True, exist_ok=True)
K = 20

MAP = {"fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go"}
CFG.require("gene_sets", "visium_h5ad", "visium_spots", "p1a03_features", "marker_spots", "xenium_manifest")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
LD_FAO = set(gs[gs.program.isin(MAP.values())].gene.astype(str))

sig = pd.read_csv(T3.parent / "tables_r2/signatures_top30_all.tsv", sep="\t")
mac3 = sig[sig.contrast.str.startswith("3_vs")].head(30)
genes = [g for g in mac3.gene if g not in LD_FAO][:20]
print("mac_c3 signature clean:", len(genes), genes)


def partial_spearman(x, y, Z):
    Z = np.column_stack([np.ones(len(x)), Z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(stats.spearmanr(rx, ry).correlation)


def delta_r2(x, y, Z):
    Z1 = np.column_stack([np.ones(len(x)), Z])
    r0 = y - Z1 @ np.linalg.lstsq(Z1, y, rcond=None)[0]
    Z2 = np.column_stack([Z1, x])
    r1 = y - Z2 @ np.linalg.lstsq(Z2, y, rcond=None)[0]
    return float(1 - (r1 ** 2).sum() / (r0 ** 2).sum())


def visium():
    A = ad.read_h5ad(CFG.visium_h5ad, backed="r")
    genes_present = [g for g in genes if g in set(A.var_names)]
    gi = [A.var_names.get_loc(g) for g in genes_present]
    spot_df = pd.read_csv(CFG.visium_spots, sep="\t", dtype={"spot": str})
    keep = set(spot_df.spot)
    pos = pd.Series(np.arange(A.n_obs), index=A.obs_names)
    rows = []
    for start in range(0, A.n_obs, 20000):
        stop = min(start + 20000, A.n_obs)
        X = A.X[start:stop, :]
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
        names = A.obs_names[start:stop]
        hit = [i for i, n in enumerate(names) if n in keep]
        if not hit:
            continue
        lib = np.asarray(X.sum(1)).ravel()
        sub = X[hit][:, gi].toarray().astype(float)
        sub = np.log1p(sub / np.maximum(lib[hit, None], 1) * 1e4)
        rows.append(pd.DataFrame(sub, columns=genes_present).assign(spot=[names[i] for i in hit]))
    E = pd.concat(rows, ignore_index=True)
    E["sig"] = E[genes_present].mean(1)
    SP = pd.read_parquet(V2 / "tables/spot_v2_metrics.parquet")[["spot", "section", "NMI_LD_FAO", "S_slope", "MB"]]
    P = pd.read_csv(CFG.p1a03_features, sep="\t", dtype={"barcode": str})
    P["patient"] = pd.to_numeric(P.patient).astype(int).astype(str)
    P["section"] = "cytassist_" + P.patient + "_" + P.state.astype(str).str.lower()
    P["spot"] = P["section"] + "@" + P.barcode
    epi = P["n_Epithelium (INOS+)_100um"].fillna(0) + P["n_Epithelium (INOS-)_100um"].fillna(0)
    tot = pd.to_numeric(P["n_cells_100um"], errors="coerce")
    P["mac"] = np.where(tot > 0, pd.to_numeric(P["n_Macrophages_100um"], errors="coerce") / tot, np.nan)
    P["epi"] = np.where(tot > 0, epi / tot, np.nan)
    MK = pd.read_csv(CFG.marker_spots, sep="\t", dtype={"spot": str})
    mk = [c for c in MK.columns if c != "spot"]
    MK["mk_mean"] = MK[mk].mean(1)
    D = SP.merge(E[["spot", "sig"]], on="spot").merge(
        P[["spot", "mac", "epi"]], on="spot", how="left").merge(MK[["spot", "mk_mean"]], on="spot", how="left").merge(
        spot_df[["spot", "depth"]], on="spot", how="left")
    D = D.dropna(subset=["sig", "NMI_LD_FAO", "mac", "epi", "depth"])
    out = []
    for sec, d in D.groupby("section"):
        if len(d) < 30:
            continue
        Z1 = np.column_stack([d.mac, d.epi, np.log1p(d.depth)])
        Z2 = np.column_stack([Z1, d.mk_mean])
        out.append(dict(section=sec, n=len(d),
                        b1=partial_spearman(d.NMI_LD_FAO.to_numpy(), d.sig.to_numpy(), Z1),
                        b2=partial_spearman(d.NMI_LD_FAO.to_numpy(), d.sig.to_numpy(), Z2),
                        dR2_1=delta_r2(d.NMI_LD_FAO.to_numpy(), d.sig.to_numpy(), Z1),
                        dR2_2=delta_r2(d.NMI_LD_FAO.to_numpy(), d.sig.to_numpy(), Z2)))
    R = pd.DataFrame(out)
    R["patient"] = R.section.str.extract(r"cytassist_(\d+)_")[0]
    R.to_csv(T3 / "p1_visium_mac_c3_partial_assoc.tsv", sep="\t", index=False)
    print(R[["n", "b1", "b2", "dR2_2"]].describe().round(3).to_string())
    return R


def xenium_bridge():
    rows = []
    for rec in CFG.xenium_samples():
        sid = int(rec["sample_key"])
        A = ad.read_h5ad(rec["h5ad"])
        A.var_names = A.var_names.astype(str)
        present = [g for g in genes if g in set(A.var_names)]
        if len(present) < 3:
            continue
        X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X))
        gi = [A.var_names.get_loc(g) for g in present]
        sc_ = np.asarray(X[:, gi].mean(1)).ravel()
        ld_i = [A.var_names.get_loc(g) for g in gs[gs.program == MAP["lipid_droplet"]].gene.astype(str) if g in set(A.var_names)]
        fao_i = [A.var_names.get_loc(g) for g in gs[gs.program == MAP["fatty_acid_oxidation"]].gene.astype(str) if g in set(A.var_names)]
        ld = np.asarray(X[:, ld_i].mean(1)).ravel(); fao = np.asarray(X[:, fao_i].mean(1)).ravel()
        nmi = (ld - fao) / (ld + fao + 1e-6)
        xy = np.asarray(A.obsm["spatial"], float)
        types = A.obs["major_cell_type"].astype(str).to_numpy()
        n = len(xy)
        tree = cKDTree(xy); kk = min(K + 1, n)
        dist, idx = tree.query(xy, k=kk)
        rows_i = np.repeat(np.arange(n), kk - 1); cols = idx[:, 1:].ravel()
        W = sp.csr_matrix((np.ones(len(rows_i)), (rows_i, cols)), shape=(n, n))
        deg = np.asarray(W.sum(1)).ravel(); deg[deg == 0] = 1
        W = sp.diags(1 / deg) @ W
        tt = sorted(set(types))
        T = np.column_stack([(types == t).astype(float) for t in tt])
        F = np.asarray(W @ T)
        mu = np.array([nmi[types == t].mean() for t in tt])
        Y = np.asarray(W @ nmi).ravel(); C = F @ mu; R = Y - C
        loo = np.asarray(W @ R).ravel()
        mac = types == "Macrophages"
        if mac.sum() < 50:
            continue
        Z = np.column_stack([F[mac][:, tt.index("Macrophages")], F[mac].sum(1) - F[mac][:, tt.index("Macrophages")],
                             np.log1p(np.asarray(X.sum(1)).ravel()[mac])])
        rows.append(dict(sample=sid, label=rec["display_label"], n_mac=int(mac.sum()),
                         rho_partial=partial_spearman(loo[mac], sc_[mac], Z),
                         rho_raw=float(stats.spearmanr(loo[mac], sc_[mac]).correlation),
                         auroc_loo=float(stats.mannwhitneyu(loo[mac][sc_[mac] > np.median(sc_[mac])],
                                                            loo[mac][sc_[mac] <= np.median(sc_[mac])]).statistic /
                                          ((sc_[mac] > np.median(sc_[mac])).sum() * (sc_[mac] <= np.median(sc_[mac])).sum()))))
    R = pd.DataFrame(rows)
    R.to_csv(T3 / "p1_xenium_mac_c3_loo_bridge.tsv", sep="\t", index=False)
    print(R.round(3).to_string(index=False))
    return R


if __name__ == "__main__":
    V = visium()
    Xb = xenium_bridge()
    json.dump(dict(visium_sections=int(len(V)), visium_median_b2=float(V.b2.median()),
                   visium_pos=int((V.b2 > 0).sum()), xenium_samples=int(len(Xb)),
                   xenium_median_rho=float(Xb.rho_partial.median()) if len(Xb) else None),
              open(T3 / "p1_summary.json", "w"), indent=1)
