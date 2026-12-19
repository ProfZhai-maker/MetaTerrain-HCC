"""MetaTerrain 2.0 Step 1: de-collinearised channels (MB + orthogonal residuals + NMI) and continuous fields,
benchmarked against old 400-um E/D on Zenodo Visium + CODEX paired sections."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
(V2 / "tables").mkdir(parents=True, exist_ok=True)
PROG = ["glycolysis", "gluconeogenesis", "pentose_phosphate", "tca_cycle", "fatty_acid_oxidation",
        "lipid_droplet", "membrane_lipid_remodeling", "glutamine_metabolism", "glutathione_metabolism"]
SCALE = 400.0

CFG.require("visium_spots", "p1a03_features", "marker_spots", "legacy_terrain_tiles")
S = pd.read_csv(CFG.visium_spots, sep="\t",
                dtype={"patient": str, "section": str, "spot": str})
P = pd.read_csv(CFG.p1a03_features, sep="\t", dtype={"barcode": str})
P["patient"] = pd.to_numeric(P.patient).astype(int).astype(str)
P["section"] = "cytassist_" + P.patient + "_" + P.state.astype(str).str.lower()
P["spot"] = P["section"] + "@" + P.barcode
epi = P["n_Epithelium (INOS+)_100um"].fillna(0) + P["n_Epithelium (INOS-)_100um"].fillna(0)
tot = pd.to_numeric(P["n_cells_100um"], errors="coerce")
P["frac_mac_total"] = np.where(tot > 0, pd.to_numeric(P["n_Macrophages_100um"], errors="coerce") / tot, np.nan)
P["frac_mac_nonepi"] = np.where(tot - epi > 0, pd.to_numeric(P["n_Macrophages_100um"], errors="coerce") / (tot - epi), np.nan)
P["frac_epi"] = np.where(tot > 0, epi / tot, np.nan)

MK = pd.read_csv(CFG.marker_spots, sep="\t", dtype={"spot": str})
mkcols = [c for c in MK.columns if c != "spot"]
MK["mk_mean"] = MK[mkcols].mean(axis=1)
DF = S.merge(P[["spot", "frac_mac_total", "frac_mac_nonepi", "frac_epi"]], on="spot", how="left") \
      .merge(MK[["spot", "mk_mean"]], on="spot", how="left")
DF["ix"] = np.floor(DF.x_um / SCALE).astype(int)
DF["iy"] = np.floor(DF.y_um / SCALE).astype(int)


def section_engine(d, k=6):
    Z = d[PROG].to_numpy(float)
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) == 0, 1, Z.std(0))
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    v1 = vt[0]
    mb = Z @ v1
    mb = (mb - mb.mean()) / (mb.std() or 1)
    resid = Z - np.outer(mb, v1)
    E_perp = np.sqrt((resid ** 2).mean(1))
    # NMI indices
    ld, fao = d.lipid_droplet.to_numpy(float), d.fatty_acid_oxidation.to_numpy(float)
    mem, tca = d.membrane_lipid_remodeling.to_numpy(float), d.tca_cycle.to_numpy(float)
    n_lipid = (ld + mem) / 2
    n_ox = (fao + tca) / 2
    nmi_ld_fao = (ld - fao) / (ld + fao + 1e-6)
    nmi_lipidox = (n_lipid - n_ox) / (n_lipid + n_ox + 1e-6)
    r_ld, r_fao = stats.rankdata(ld), stats.rankdata(fao)
    nmi_rank = (r_ld - r_fao) / (r_ld + r_fao)
    # local slope on physical kNN graph
    xy = d[["x_um", "y_um"]].to_numpy(float)
    tree = cKDTree(xy)
    dist, idx = tree.query(xy, k=min(k + 1, len(xy)))
    slope = np.zeros(len(d))
    for i in range(len(d)):
        nb = idx[i, 1:]
        dd = np.maximum(dist[i, 1:], 1.0)
        dnmi = np.abs(nmi_ld_fao[nb] - nmi_ld_fao[i]) / dd
        dz = np.linalg.norm(resid[nb] - resid[i], axis=1) / dd
        slope[i] = float(np.mean(np.sqrt(dnmi ** 2 + dz ** 2)))
    out = pd.DataFrame({"spot": d.spot.to_numpy(), "section": d.section.to_numpy(), "patient": d.patient.to_numpy(),
                        "ix": np.floor(d.x_um / SCALE).astype(int), "iy": np.floor(d.y_um / SCALE).astype(int),
                        "MB": mb, "E_perp": E_perp, "NMI_LD_FAO": nmi_ld_fao, "NMI_LD_FAO_rank": nmi_rank,
                        "NMI_LipidOx": nmi_lipidox, "S_slope": slope})
    return out, v1


rows = []
for sec, d in DF.groupby("section"):
    if len(d) < 50:
        continue
    o, v1 = section_engine(d)
    rows.append(o)
SP = pd.concat(rows, ignore_index=True)
SP.to_parquet(V2 / "tables/spot_v2_metrics.parquet")

# tile aggregation
T = SP.groupby(["section", "patient", "ix", "iy"]).agg(
    n=("spot", "size"), MB=("MB", "mean"), E_perp=("E_perp", "mean"), NMI=("NMI_LD_FAO", "mean"),
    NMI_rank=("NMI_LD_FAO_rank", "mean"), slope=("S_slope", "mean")).reset_index()
T = T[T.n >= 3]
lab = DF.groupby(["section", "ix", "iy"]).agg(frac_mac_total=("frac_mac_total", "mean"),
                                              frac_mac_nonepi=("frac_mac_nonepi", "mean"),
                                              frac_epi=("frac_epi", "mean"), mk=("mk_mean", "mean"),
                                              nlab=("frac_mac_total", "size")).reset_index()
T = T.merge(lab, on=["section", "ix", "iy"], how="inner")
T = T[T.nlab >= 3]

old = pd.read_parquet(CFG.legacy_terrain_tiles)
old = old[(old.rule == "extended") & (old.cohort == "Zenodo_19123188")][["section", "ix", "iy", "D", "n", "n_neigh"]]
old["E_old"] = old.groupby("section")["D"].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) or 1))
T = T.merge(old, on=["section", "ix", "iy"], how="left", suffixes=("", "_old"))
T.to_parquet(V2 / "tables/tile_v2_metrics.parquet")


def within(d, a, b, min_n=10):
    v = []
    for _, g in d.groupby("section"):
        g = g[[a, b]].dropna()
        if len(g) >= min_n:
            r = stats.spearmanr(g[a], g[b]).correlation
            if np.isfinite(r):
                v.append(r)
    v = np.array(v)
    return dict(n=int(len(v)), median=float(np.median(v)) if len(v) else np.nan,
                q1=float(np.quantile(v, .25)) if len(v) else np.nan,
                q3=float(np.quantile(v, .75)) if len(v) else np.nan,
                pos=int((v > 0).sum()), neg=int((v < 0).sum()))


bench = []
for metric, label in [("E_perp", "E_perp (orthogonal)"), ("MB", "MB (brightness)"), ("NMI", "NMI LD-FAO"),
                      ("NMI_rank", "NMI rank"), ("slope", "S_slope"), ("D", "D (old 400um)"), ("E_old", "E_old (z of D)")]:
    for endp in ("frac_mac_total", "frac_mac_nonepi", "frac_epi", "mk"):
        r = within(T, metric, endp)
        bench.append(dict(metric=metric, metric_label=label, endpoint=endp, **r))
B = pd.DataFrame(bench)
B.to_csv(V2 / "tables/visium_v2_benchmark.tsv", sep="\t", index=False)
print(B.round(3).to_string(index=False))

# terrain zones
def zones(d):
    mb_q = d.MB.quantile([0.33, 0.67]).to_numpy()
    nm_q = d.NMI.median()
    sl_q = d.slope.quantile(0.75)
    z = np.full(len(d), "other", dtype=object)
    z[(d.MB <= mb_q[0]).to_numpy()] = "Low-MB stroma"
    hi = (d.MB >= mb_q[1]).to_numpy()
    z[hi & (d.NMI >= nm_q).to_numpy()] = "Lipid patch"
    z[hi & (d.NMI < nm_q).to_numpy()] = "Ox highland"
    z[(d.slope >= sl_q).to_numpy()] = "High-slope boundary"
    return pd.Series(z, index=d.index)

T["zone"] = T.groupby("section", group_keys=False).apply(zones)
Z = T.groupby(["section", "patient", "zone"]).agg(n=("n", "size"), mac_total=("frac_mac_total", "mean"),
                                                  mac_nonepi=("frac_mac_nonepi", "mean"), epi=("frac_epi", "mean"),
                                                  mk=("mk", "mean")).reset_index()
Z.to_csv(V2 / "tables/visium_terrain_zones_codex.tsv", sep="\t", index=False)

kw = {}
for endp in ("mac_total", "mac_nonepi", "epi", "mk"):
    groups = [g[endp].dropna().to_numpy() for _, g in Z.groupby("zone") if len(g) >= 3]
    if len(groups) >= 3:
        kw[endp] = dict(H=float(stats.kruskal(*groups).statistic), p=float(stats.kruskal(*groups).pvalue))
# paired within patient: lipid patch vs ox highland
pair = []
for p, d in Z.groupby("patient"):
    a = d[d.zone == "Lipid patch"].mac_nonepi.mean()
    b = d[d.zone == "Ox highland"].mac_nonepi.mean()
    if np.isfinite(a) and np.isfinite(b):
        pair.append(a - b)
wil = dict(n=len(pair), median_diff=float(np.median(pair)) if pair else np.nan,
           p=float(stats.wilcoxon(pair).pvalue) if len(pair) >= 5 else np.nan)
json.dump(dict(kruskal=kw, wilcoxon_lipid_minus_ox=wil, zones=Z.zone.value_counts().to_dict()),
          open(V2 / "tables/step1_zones_stats.json", "w"), indent=1)
print(dict(kruskal=kw, wilcoxon=wil))
