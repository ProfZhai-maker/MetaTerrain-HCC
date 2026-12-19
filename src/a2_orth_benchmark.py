"""A2 revision: leakage-free orthogonal mac_c3 score + method benchmark (+Visium supplement).

Orthogonal score = mean of mac_c3 Top30 DEGs that do NOT belong to the LD or FAO gene sets.
Real data only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from mtconfig import load

CFG = load()
V2 = CFG.work
A2 = V2 / "A2_pancancer_xenium_benchmark"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_pancancer_benchmark as base  # noqa: E402

T = A2 / "tables"
RNG = np.random.default_rng(20261216)

CFG.require("gene_sets", "pancancer_dir", "xenium_manifest")
sig = pd.read_csv(V2 / "plot_cache/tables/tables_r2__signatures_top30_all.tsv", sep="\t")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
LD = set(gs[gs.program == "lipid_droplet_go"].gene.astype(str))
FAO = set(gs[gs.program == "fatty_acid_degradation"].gene.astype(str))
top30 = sig[sig.contrast.str.startswith("3_vs")].head(30).gene.tolist()
ORTH = [g for g in top30 if g not in LD and g not in FAO]
DROPPED = [g for g in top30 if g in LD or g in FAO]
GLYCO = set(gs[gs.program == "glycolysis"].gene.astype(str))
CORE = [g for g in ORTH if g not in GLYCO]

DATASETS = [
    (CFG.pancancer_dir / "benchmark_processed_data/processed_OVCA.h5ad", "OVCA"),
    (CFG.pancancer_dir / "benchmark_processed_data/preprocessed_PRAD.h5ad", "PRAD"),
] + [(rec["h5ad"], rec["display_label"]) for rec in CFG.xenium_samples()]


def partial_rho(x, y, Z):
    Z = np.column_stack([np.ones(len(x)), Z])
    rx = stats.rankdata(x) - Z @ np.linalg.lstsq(Z, stats.rankdata(x), rcond=None)[0]
    ry = stats.rankdata(y) - Z @ np.linalg.lstsq(Z, stats.rankdata(y), rcond=None)[0]
    return float(stats.spearmanr(rx, ry).correlation)


def boot_ci(x, y, Z, n=1000):
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, len(x), len(x))
        try:
            vals.append(partial_rho(x[idx], y[idx], Z[idx]))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 50 else (np.nan, np.nan)


def run(path, tag):
    A = ad.read_h5ad(path)
    xy = None
    for key in ("spatial", "spatial_he", "spatial_px"):
        if key in A.obsm:
            arr = np.asarray(A.obsm[key])[:, :2]
            if np.all((np.nanmax(arr, 0) - np.nanmin(arr, 0)) > 1.0):
                xy = arr; break
    if xy is None:
        for a, b in (("X_coord", "Y_coord"), ("x_coord", "y_coord")):
            if {a, b}.issubset(A.obs.columns):
                xy = A.obs[[a, b]].to_numpy(float); break
    assert xy is not None, tag
    X = base.counts_of(A); L = base.norm_log(X)
    genes = pd.Index(A.var_names.astype(str))
    S = {}
    for k, gl in base.SETS.items():
        ii = [genes.get_loc(g) for g in gl if g in genes]
        S[k] = np.asarray(L[:, ii].mean(1)).ravel() if len(ii) >= 3 else np.full(A.n_obs, np.nan)
    S = pd.DataFrame(S)
    S["DIFF"] = S.lipid_droplet - S.fatty_acid_oxidation
    S["NMI"] = S.DIFF / (S.lipid_droplet + S.fatty_acid_oxidation + 1e-6)
    ct, _ = base.annotate(A, L, xy, tag)
    mac = ct == "macrophage"
    W, _, _ = base.sparse_knn(xy, k=8)
    Wc, _, _ = base.sparse_knn(xy, k=base.K)
    types = sorted(set(ct))
    Tmat = np.column_stack([(ct == t).astype(float) for t in types])
    F = np.asarray(Wc @ Tmat)
    # strategies
    grid = np.floor(xy / 400).astype(int)
    gkey = pd.Series(grid[:, 0] * 100000 + grid[:, 1])
    grid_nmi = gkey.map(S.groupby(gkey.values).NMI.mean()).to_numpy()
    # MetaTerrain R for NMI
    y = S.NMI.to_numpy(float)
    mu = np.array([np.average(y, weights=F[:, j]) if F[:, j].sum() > 1e-9 else y.mean() for j in range(F.shape[1])])
    C = F @ mu; Yn = np.asarray(Wc @ y).ravel(); R = Yn - C
    strat = {"Raw_LD": S.lipid_droplet.to_numpy(float), "Raw_FAO": S.fatty_acid_oxidation.to_numpy(float),
             "DIFF": S.DIFF.to_numpy(float), "Grid_400um_NMI": grid_nmi,
             "MetaTerrain_NMI": S.NMI.to_numpy(float), "MetaTerrain_R": R}
    # orthogonal mac_c3 score
    hit = [g for g in ORTH if g in genes]
    hit_core = [g for g in CORE if g in genes]
    if len(hit) < 3:
        return None, dict(dataset=tag, hits=len(hit), note="too few orthogonal genes in panel")
    orth = np.asarray(L[:, [genes.get_loc(g) for g in hit]].mean(1)).ravel()
    core = np.asarray(L[:, [genes.get_loc(g) for g in hit_core]].mean(1)).ravel() if len(hit_core) >= 2 else None
    lam = np.full(A.n_obs, np.nan); lam[mac] = orth[mac]
    rows = []
    for thr_name, q in (("P75", 75), ("P80", 80)):
        cut = float(np.nanpercentile(lam[mac], q))
        hi = np.zeros(A.n_obs, bool); hi[mac] = lam[mac] > cut
        tie = float((lam[mac] == cut).mean())
        if hi.sum() < 20 or (mac.sum() - hi.sum()) < 20:
            continue
        Zc = np.column_stack([F[:, types.index("macrophage")] if "macrophage" in types else np.zeros(A.n_obs),
                              F[:, types.index("epithelial")] if "epithelial" in types else np.zeros(A.n_obs),
                              np.log1p(np.asarray(X.sum(1)).ravel())])
        for name, v in strat.items():
            a_hi = v[hi]; a_lo = v[mac & ~hi]
            auc = float(stats.mannwhitneyu(a_hi, a_lo).statistic / (len(a_hi) * len(a_lo)))
            sel = mac & np.isfinite(v)
            rr = partial_rho(v[sel], lam[sel], Zc[sel])
            lo, up = boot_ci(v[sel], lam[sel], Zc[sel], n=400)
            rows.append(dict(dataset=tag, threshold=thr_name, cutoff=cut, tie_mass=tie, strategy=name,
                             n_mac=int(mac.sum()), n_high=int(hi.sum()), hits=len(hit), hit_genes=",".join(hit),
                             auroc=auc, rho_partial=rr, rho_lo=lo, rho_hi=up))
    meta = dict(dataset=tag, n_cells=int(A.n_obs), hits=len(hit), hit_genes=",".join(hit),
                core_genes=",".join(hit_core), core_hits=len(hit_core),
                orth_var=float(np.nanvar(orth[mac])))
    return pd.DataFrame(rows), meta


def visium_supplement():
    """16 Visium+CODEX sections: orthogonal mac_c3 score vs 5 strategies, partial correlations."""
    A = ad.read_h5ad(CFG.visium_h5ad, backed="r")
    genes_present = [g for g in ORTH if g in set(map(str, A.var_names))]
    gi = [A.var_names.get_loc(g) for g in genes_present]
    spots = pd.read_csv(CFG.visium_spots, sep="\t",
                        dtype={"spot": str, "section": str})
    keep = set(spots.spot)
    rows = []
    for start in range(0, A.n_obs, 20000):
        stop = min(start + 20000, A.n_obs)
        Xm = A.X[start:stop, :]
        Xm = Xm.tocsr() if sp.issparse(Xm) else sp.csr_matrix(np.asarray(Xm))
        names = A.obs_names[start:stop]
        hit = [i for i, n in enumerate(names) if n in keep]
        if not hit:
            continue
        lib = np.asarray(Xm.sum(1)).ravel()
        sub = Xm[hit][:, gi].toarray().astype(float)
        sub = np.log1p(sub / np.maximum(lib[hit, None], 1) * 1e4)
        rows.append(pd.DataFrame(sub, columns=genes_present).assign(spot=[names[i] for i in hit]))
    E = pd.concat(rows, ignore_index=True)
    E["mac_orth"] = E[genes_present].mean(1)
    SP = pd.read_parquet(V2 / "tables/spot_v2_metrics.parquet")[["spot", "section", "NMI_LD_FAO"]]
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
    D = (spots[["spot", "section", "lipid_droplet", "fatty_acid_oxidation", "depth"]]
         .merge(E[["spot", "mac_orth"]], on="spot")
         .merge(SP[["spot", "NMI_LD_FAO"]], on="spot")
         .merge(P[["spot", "mac", "epi"]], on="spot", how="left")
         .merge(MK[["spot", "mk_mean"]], on="spot", how="left"))
    D["DIFF"] = D.lipid_droplet - D.fatty_acid_oxidation
    out = []
    for sec, d in D.dropna(subset=["mac_orth", "NMI_LD_FAO", "mac", "epi"]).groupby("section"):
        if len(d) < 100:
            continue
        Z = np.column_stack([d.mac, d.epi, np.log1p(d.depth), d.mk_mean])
        for name, col in (("Raw_LD", "lipid_droplet"), ("Raw_FAO", "fatty_acid_oxidation"), ("DIFF", "DIFF"),
                          ("MetaTerrain_NMI", "NMI_LD_FAO")):
            out.append(dict(section=sec, n=len(d), strategy=name,
                            rho_partial=partial_rho(d[col].to_numpy(float), d.mac_orth.to_numpy(float), Z)))
    V = pd.DataFrame(out)
    V.to_csv(T / "tables_A2__visium_orth_supplement.tsv", sep="\t", index=False)
    return V


if __name__ == "__main__":
    bench, metas = [], []
    for p, tag in DATASETS:
        if not Path(p).exists():
            print("missing", p); continue
        df, meta = run(Path(p), tag)
        if df is not None:
            bench.append(df)
        metas.append(meta)
        print("done", tag, meta.get("hits"), meta.get("core_hits"))
    B = pd.concat(bench, ignore_index=True) if bench else pd.DataFrame()
    B.to_csv(T / "tables_A2__method_benchmark_orth.tsv", sep="\t", index=False)
    pd.DataFrame(metas).to_csv(T / "tables_A2__orth_gene_coverage.tsv", sep="\t", index=False)
    pd.DataFrame({"role": ["orthogonal", "dropped_LD_FAO"], "genes": [",".join(ORTH), ",".join(DROPPED)]}).to_csv(
        T / "tables_A2__orth_gene_lists.tsv", sep="\t", index=False)
    V = visium_supplement()
    print("bench rows", len(B), "visium rows", len(V))
    print(B.groupby(["dataset", "threshold"]).agg(tie=("tie_mass", "first"), auc_max=("auroc", "max")).round(3).to_string())
