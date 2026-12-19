"""Step 9 (P0): formula audit, dual metrics, R2_composition, residual Moran's I (within-cell-type permutation)."""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from mtconfig import load

CFG = load()
V2 = CFG.work
T3 = V2 / "tables_r3"; T3.mkdir(parents=True, exist_ok=True)
GSE = CFG.gse332850_dir
K = int(CFG.params.get("knn", 20))
MAP = {"fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go"}
CFG.require("gene_sets", "xenium_manifest", "gse332850_dir")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}


def unmix(xy, score, types, k=K):
    n = len(xy)
    tree = cKDTree(xy)
    kk = min(k + 1, n)
    dist, idx = tree.query(xy, k=kk)
    rows = np.repeat(np.arange(n), kk - 1)
    cols = idx[:, 1:].ravel()
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    # row-normalise, handling duplicated neighbour indices (rare)
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    A = sp.diags(1 / deg) @ A
    tt = sorted(set(types))
    T = np.column_stack([(types == t).astype(float) for t in tt])
    F = np.asarray(A @ T)
    mu = np.array([score[types == t].mean() for t in tt])
    Y = np.asarray(A @ score).ravel()
    C = F @ mu
    R = Y - C
    return dict(Y=Y, C=C, R=R, F=F, A=A, mu=mu, types=tt)


def r2_comp(C, R, Y):
    vc, vr, cv = C.var(), R.var(), np.cov(C, R)[0, 1]
    return float((vc + cv) ** 2 / (vc * Y.var())) if vc > 0 and Y.var() > 0 else np.nan


def moran(R, A, types, n_perm=200, seed=0):
    r = R - R.mean()
    denom = (r ** 2).sum()
    if denom == 0:
        return None
    W = A
    I = float((r @ (W @ r)) / denom * (len(r) / (len(r) - 1)))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        rp = r.copy()
        for t in np.unique(types):
            m = np.where(types == t)[0]
            rp[m] = rng.permutation(r[m])
        null.append(float((rp @ (W @ rp)) / denom * (len(r) / (len(r) - 1))))
    null = np.array(null)
    p = (1 + (null >= I).sum()) / (1 + n_perm)
    z = (I - null.mean()) / (null.std() or 1)
    return dict(I=I, p=float(p), z=float(z), null_mean=float(null.mean()), null_sd=float(null.std()))


def loo_r(R, A):
    # neighbour mean excluding self: A has zero diagonal by construction (k+1 query drops self)
    nb = A @ R
    return float(stats.spearmanr(R, nb).correlation)


def sample_block(name, xy, ld, fao, types, out_rows, moran_rows, n_perm=200):
    for label, score in (("LD", ld), ("FAO", fao), ("DIFF", ld - fao),
                         ("NMI", (ld - fao) / (ld + fao + 1e-6))):
        u = unmix(xy, score, types)
        row = dict(sample=name, metric=label, n=len(xy),
                   varY=float(u["Y"].var()), varC=float(u["C"].var()), varR=float(u["R"].var()),
                   covCR=float(np.cov(u["C"], u["R"])[0, 1]))
        row["varR_frac"] = row["varR"] / row["varY"] if row["varY"] > 0 else np.nan
        row["r2_comp"] = r2_comp(u["C"], u["R"], u["Y"])
        row["max_abs_err"] = float(np.max(np.abs(u["Y"] - (u["C"] + u["R"]))))
        row["var_identity_err"] = float(abs(row["varY"] - (row["varC"] + row["varR"] + 2 * row["covCR"])))
        out_rows.append(row)
        if label in ("NMI", "DIFF"):
            m = moran(u["R"], u["A"], types, n_perm=n_perm)
            if m:
                m.update(sample=name, metric=label, loo_r=loo_r(u["R"], u["A"]))
                moran_rows.append(m)


def main():
    # ---- formula audit: exact lines
    audit = {}
    src_dir = Path(__file__).resolve().parent
    for f in ("step4_xenium_spatial_unmixing.py", "step6_gse332850_unmixing.py"):
        txt = (src_dir / f).read_text().splitlines()
        hits = [(i + 1, l.strip()) for i, l in enumerate(txt) if "LD_minus_FAO" in l or "(ld - fao)" in l]
        audit[f] = hits[:8]
    json.dump(audit, open(T3 / "p0_formula_audit.json", "w"), indent=1)

    rows, mor, ldd = [], [], []
    # private Xenium
    for rec in CFG.xenium_samples():
        sid = int(rec["sample_key"])
        A = ad.read_h5ad(rec["h5ad"])
        A.var_names = A.var_names.astype(str)
        X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X))
        ld = np.asarray(X[:, [A.var_names.get_loc(g) for g in SETS["lipid_droplet"] if g in set(A.var_names)]].mean(1)).ravel()
        fao = np.asarray(X[:, [A.var_names.get_loc(g) for g in SETS["fatty_acid_oxidation"] if g in set(A.var_names)]].mean(1)).ravel()
        xy = np.asarray(A.obsm["spatial"], float)
        types = A.obs["major_cell_type"].astype(str).to_numpy()
        sample_block(f"xenium_{sid}", xy, ld, fao, types, rows, mor, n_perm=100)
    # GSE332850
    ann = pd.read_parquet(T3.parent / "tables_r2/gse332850_cell_annotation.parquet")
    with h5py.File(GSE / "matrix/cell_feature_matrix1.h5", "r") as f:
        panel = [g.decode() for g in f["matrix/features/name"][:]]
    gl = [g for g in SETS["lipid_droplet"] if g in panel]
    gf = [g for g in SETS["fatty_acid_oxidation"] if g in panel]
    for mi in range(1, 9):
        with h5py.File(GSE / f"matrix/cell_feature_matrix{mi}.h5", "r") as f:
            G = [g.decode() for g in f["matrix/features/name"][:]]
            m = f["matrix"]
            X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
        bc = np.array([b.decode() for b in f["matrix/barcodes"][:]]) if False else None
        with h5py.File(GSE / f"matrix/cell_feature_matrix{mi}.h5", "r") as f:
            bc = np.array([b.decode() for b in f["matrix/barcodes"][:]])
        with gzip.open(GSE / f"cells/cells{mi}.parquet.gz", "rb") as fh:
            coords = pd.read_parquet(io.BytesIO(fh.read())).drop_duplicates("cell_id").set_index("cell_id")
        sub = ann[ann.matrix == mi].reset_index(drop=True)
        keep = sub[sub["sample"] != "unassigned"].copy()
        idx = [G.index(g) for g in gl + gf]
        Xs = X[idx, :].T.tocsr()
        pos = {b: i for i, b in enumerate(bc)}
        ii = np.array([pos[c] for c in keep.cell_id])
        M = Xs[ii]
        lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
        M = M.multiply((1e4 / lib)[:, None]).tocsr(); M.data = np.log1p(M.data)
        ld = np.asarray(M[:, :len(gl)].mean(1)).ravel()
        fao = np.asarray(M[:, len(gl):].mean(1)).ravel()
        xy = coords.reindex(keep.cell_id)[["x_centroid", "y_centroid"]].to_numpy(float)
        for smp, d in keep.assign(ld=ld, fao=fao, x=xy[:, 0], y=xy[:, 1]).groupby("sample"):
            if len(d) < 500:
                continue
            sample_block(smp, d[["x", "y"]].to_numpy(float), d.ld.to_numpy(float), d.fao.to_numpy(float),
                         d.major.to_numpy(), rows, mor, n_perm=100)
    D = pd.DataFrame(rows); D.to_csv(T3 / "p0_unmixing_dual_metrics.tsv", sep="\t", index=False)
    M = pd.DataFrame(mor); M.to_csv(T3 / "p0_residual_moran_nonnoise.tsv", sep="\t", index=False)

    # ---- assertions on DIFF variance inequality
    viol = []
    for (smp,), d in D.groupby(["sample"]):
        d = d.set_index("metric")
        if {"LD", "FAO", "DIFF"} <= set(d.index):
            lb = (np.sqrt(d.loc["LD", "varY"]) - np.sqrt(d.loc["FAO", "varY"])) ** 2
            viol.append(dict(sample=smp, var_diff=d.loc["DIFF", "varY"], lower_bound=lb,
                             ok=bool(d.loc["DIFF", "varY"] >= lb - 1e-10)))
    V = pd.DataFrame(viol); V.to_csv(T3 / "p0_diff_variance_check.tsv", sep="\t", index=False)

    # ---- patient-level tests (GSE samples only; patient = prefix before '-')
    G = D[D["sample"].str.startswith("C0")].copy()
    G["patient"] = G["sample"].str.split("-").str[0]
    pl = []
    for metric in ("LD", "FAO", "DIFF", "NMI"):
        for field in ("varR_frac", "r2_comp"):
            g = G[G.metric == metric].groupby("patient")[field].mean()
            pl.append(dict(metric=metric, field=field, patients=len(g), median=float(g.median()), values=g.to_dict()))
    P = pd.DataFrame(pl); P.to_csv(T3 / "p0_patient_level_tests.tsv", sep="\t", index=False)

    # paired tests sample-level and patient-level
    tests = {}
    for base in ("LD", "FAO"):
        for field in ("varR_frac", "r2_comp"):
            a = D[D.metric == "NMI"].set_index("sample")[field]
            b = D[D.metric == base].set_index("sample")[field]
            j = pd.concat([a, b], axis=1).dropna()
            tests[f"NMI_vs_{base}_{field}"] = dict(n=len(j), median_diff=float((j.iloc[:, 0] - j.iloc[:, 1]).median()),
                                                   p=float(stats.wilcoxon(j.iloc[:, 0], j.iloc[:, 1]).pvalue) if len(j) >= 5 else None)
    json.dump(tests, open(T3 / "p0_paired_tests.json", "w"), indent=1)
    print(D.head().to_string(index=False))
    print(M.round(3).to_string(index=False))
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
