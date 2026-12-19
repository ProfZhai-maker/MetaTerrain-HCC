"""MetaTerrain 2.0 Step 6: cross-platform endmember classifier + GSE332850 unmixing."""
from __future__ import annotations

import gzip
import io
import json
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from mtconfig import load

CFG = load()
V2 = CFG.work
T2 = V2 / "tables_r2"; T2.mkdir(parents=True, exist_ok=True)
GSE = CFG.gse332850_dir
MAP = {"glycolysis": "glycolysis", "gluconeogenesis": "gluconeogenesis_go", "pentose_phosphate": "pentose_phosphate",
       "tca_cycle": "tca_cycle", "fatty_acid_oxidation": "fatty_acid_degradation", "lipid_droplet": "lipid_droplet_go",
       "membrane_lipid_remodeling": "membrane_lipid_remodel_go", "glutamine_metabolism": "glutamine_glutamate",
       "glutathione_metabolism": "glutathione"}
CFG.require("scrna_atlas", "gene_sets", "gse332850_dir")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
SETS = {k: sorted(set(gs[gs.program == v].gene.astype(str))) for k, v in MAP.items()}
K = 20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpm_log(X):
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    lib = np.asarray(X.sum(1)).ravel().astype(float)
    lib[lib == 0] = 1
    L = X.multiply((1e4 / lib)[:, None]).tocsr()
    L.data = np.log1p(L.data)
    return L


# ---------- training data from private atlas
def training_matrix(max_per_class=2000, seed=0):
    A = ad.read_h5ad(CFG.scrna_atlas)
    with h5py.File(GSE / "matrix/cell_feature_matrix1.h5", "r") as f:
        panel = [g.decode() for g in f["matrix/features/name"][:]]
    genes = [g for g in panel if g in set(A.var_names)]
    gi = [A.var_names.get_loc(g) for g in genes]
    rng = np.random.default_rng(seed)
    obs = A.obs
    idx = []
    for ct, d in obs.groupby("cell_type_provisional"):
        ii = d.index.to_numpy()
        if len(ii) > max_per_class:
            ii = rng.choice(ii, max_per_class, replace=False)
        idx.append(pd.Index(ii))
    idx = np.concatenate([i.to_numpy() for i in idx])
    sub = A[np.sort(idx)]
    X = cpm_log(sub.layers["counts"][:, gi])
    y = sub.obs.cell_type_provisional.astype(str).to_numpy()
    pat = sub.obs.patient.astype(str).to_numpy()
    return X.astype(np.float32), y, pat, genes, A


def fit_scaler(X, mu=None, sd=None):
    if sp.issparse(X):
        X = X.toarray()
    if mu is None:
        mu = np.asarray(X.mean(0)).ravel()
        sd = np.asarray(X.std(0)).ravel()
        sd[sd == 0] = 1
    return mu.astype(np.float32), sd.astype(np.float32)


def scale(X, mu, sd):
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    return ((X - mu) / sd).astype(np.float32)


def main():
    t0 = time.time()
    log("building training matrix")
    X, y, pat, genes, A = training_matrix()
    log(f"train cells {X.shape}, genes {len(genes)}, classes {len(set(y))}")
    # CV (grouped by patient) with a smaller subsample for speed
    rng = np.random.default_rng(1)
    take = rng.choice(len(y), min(30000, len(y)), replace=False)
    Xc, yc, pc = X[take], y[take], pat[take]
    folds = list(GroupKFold(n_splits=5).split(Xc, yc, pc))
    cv_rows = []
    for k, (tr, te) in enumerate(folds):
        mu, sd = fit_scaler(Xc[tr])
        clf = LogisticRegression(C=1.0, max_iter=200, tol=1e-3, n_jobs=-1)
        clf.fit(scale(Xc[tr], mu, sd), yc[tr])
        pred = clf.predict(scale(Xc[te], mu, sd))
        row = dict(fold=k, n_train=len(tr), n_test=len(te),
                   accuracy=float(accuracy_score(yc[te], pred)),
                   macro_f1=float(f1_score(yc[te], pred, average="macro")))
        for cls in ("hepatocyte", "macrophage"):
            tp = int(((pred == cls) & (yc[te] == cls)).sum()); fp = int(((pred == cls) & (yc[te] != cls)).sum())
            fn = int(((pred != cls) & (yc[te] == cls)).sum())
            row[f"{cls}_precision"] = tp / (tp + fp) if tp + fp else np.nan
            row[f"{cls}_recall"] = tp / (tp + fn) if tp + fn else np.nan
        cv_rows.append(row)
        log(f"fold {k} acc {row['accuracy']:.3f}")
    CV = pd.DataFrame(cv_rows)
    CV.to_csv(T2 / "endmember_classifier_cv.tsv", sep="\t", index=False)

    # final model on all training cells
    mu, sd = fit_scaler(X)
    clf = LogisticRegression(C=1.0, max_iter=200, tol=1e-3, n_jobs=-1)
    clf.fit(scale(X, mu, sd), y)
    classes = clf.classes_
    log("final major-type model fitted")

    # macrophage subcluster model
    mac = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")
    sub_idx = A.obs.index.get_indexer(mac.index)
    gi = np.array([A.var_names.get_loc(g) for g in genes])
    Xm = []
    for s in range(0, len(sub_idx), 20000):
        rows = np.sort(sub_idx[s:s + 20000])
        X = A.layers["counts"][rows, :][:, gi]
        Xm.append(cpm_log(X).astype(np.float32))
    Xm = sp.vstack(Xm).tocsr()
    ym = mac["fine_macrophage"].astype(str).to_numpy()
    mum, sdm = fit_scaler(Xm)
    clf_m = LogisticRegression(C=1.0, max_iter=200, tol=1e-3, n_jobs=-1)
    clf_m.fit(scale(Xm, mum, sdm), ym)
    log("macrophage subcluster model fitted")

    # ---------- GSE332850 annotation
    ann = {}
    for f in sorted((GSE / "meta/raw").glob("*.csv.gz")):
        d = pd.read_csv(f, dtype={"cell_id": str})
        name = f.name.split("_-_")[1][:-7]
        for cid in d.cell_id:
            ann.setdefault(cid, name)
    log(f"annotation cells {len(ann)}")
    rows = []
    for mi in range(1, 9):
        with h5py.File(GSE / f"matrix/cell_feature_matrix{mi}.h5", "r") as f:
            bc = np.array([b.decode() for b in f["matrix/barcodes"][:]])
            m = f["matrix"]
            Xm_ = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
        G = [g.decode() for g in (f["matrix/features/name"][:])] if False else None
        with h5py.File(GSE / f"matrix/cell_feature_matrix{mi}.h5", "r") as f:
            G = [g.decode() for g in f["matrix/features/name"][:]]
        gi2 = [G.index(g) for g in genes]
        Xc = cpm_log(Xm_[gi2, :].T.tocsr())
        prob = np.zeros((len(bc), len(classes)), dtype=np.float32)
        for s in range(0, len(bc), 20000):
            prob[s:s + 20000] = clf.predict_proba(scale(Xc[s:s + 20000], mu, sd))
        pred = classes[prob.argmax(1)]
        conf = prob.max(1)
        sub = np.full(len(bc), "", dtype=object)
        is_mac = pred == "macrophage"
        if is_mac.sum() > 0:
            Xi = Xc[is_mac]
            pm = np.zeros((Xi.shape[0], len(clf_m.classes_)), dtype=np.float32)
            for s in range(0, Xi.shape[0], 20000):
                pm[s:s + 20000] = clf_m.predict_proba(scale(Xi[s:s + 20000], mum, sdm))
            sub[np.where(is_mac)[0]] = clf_m.classes_[pm.argmax(1)]
        smp = np.array([ann.get(b, "unassigned") for b in bc])
        with gzip.open(GSE / f"cells/cells{mi}.parquet.gz", "rb") as fh:
            coords = pd.read_parquet(io.BytesIO(fh.read()))
        ccol = "cell_id" if "cell_id" in coords.columns else coords.columns[0]
        coords = coords.drop_duplicates(ccol).set_index(ccol)
        xy = coords.reindex(bc)[["x_centroid", "y_centroid"]].to_numpy(float)
        ld_i = [genes.index(g) for g in SETS["lipid_droplet"] if g in genes]
        fao_i = [g for g in SETS["fatty_acid_oxidation"] if g in genes]
        ld = np.asarray(Xc[:, ld_i].mean(1)).ravel()
        fao = np.asarray(Xc[:, [genes.index(g) for g in fao_i]].mean(1)).ravel()
        rows.append(pd.DataFrame(dict(matrix=mi, cell_id=bc, sample=smp, major=pred, sub=sub, conf=conf,
                                      x=xy[:, 0], y=xy[:, 1], LD=ld, FAO=fao,
                                      LD_minus_FAO=(ld - fao) / (ld + fao + 1e-6))))
        log(f"matrix {mi}: {len(bc)} cells annotated")
    AN = pd.concat(rows, ignore_index=True)
    AN.to_parquet(T2 / "gse332850_cell_annotation.parquet")
    json.dump(dict(total=int(len(AN)), assigned=int((AN["sample"] != "unassigned").sum()),
                   samples=int(AN.loc[AN["sample"] != "unassigned", "sample"].nunique()),
                   high_conf=float((AN.conf >= 0.6).mean())),
              open(T2 / "gse332850_annotation_summary.json", "w"), indent=1)
    log("annotation summary written")
    # ---------- per-sample unmixing
    def unmix(AN, min_cells=500, min_mac=30, min_hep=30):
        out = []
        for smp, d in AN.groupby("sample"):
            if smp == "unassigned" or len(d) < min_cells:
                continue
            if (d.major == "macrophage").sum() < min_mac or (d.major == "hepatocyte").sum() < min_hep:
                continue
            xy = d[["x", "y"]].to_numpy(float)
            tree = cKDTree(xy)
            k = min(K + 1, len(d))
            dist, idx = tree.query(xy, k=k)
            rows_i = np.repeat(np.arange(len(d)), k - 1)
            cols_i = idx[:, 1:].ravel()
            Adj = sp.csr_matrix((np.ones(len(rows_i)), (rows_i, cols_i)), shape=(len(d), len(d)))
            Adj = Adj.multiply(1.0 / (k - 1))
            types = sorted(d.major.unique())
            T = np.column_stack([(d.major == t).to_numpy(float) for t in types])
            F = np.asarray(Adj @ T)
            rec = dict(sample=smp, cells=int(len(d)), mac_frac=float((d.major == "macrophage").mean()),
                       mac_c3_frac=float((d["sub"] == "3").mean()) if "sub" in d else np.nan)
            for prog in ("LD", "FAO", "LD_minus_FAO"):
                s_ = d[prog].to_numpy(float)
                mu_t = np.array([s_[d.major.to_numpy() == t].mean() for t in types])
                Y = np.asarray(Adj @ s_).ravel(); C = F @ mu_t; R = Y - C
                sy = Y.std() or 1; sm = F[:, types.index("macrophage")].std() or 1
                m = (F[:, types.index("macrophage")] - F[:, types.index("macrophage")].mean()) / sm
                def slope(v):
                    return float(np.polyfit(m, (v - v.mean()) / sy, 1)[0])
                rec.update({f"varY_{prog}": float(Y.var()), f"varC_{prog}": float(C.var()),
                            f"varR_{prog}": float(R.var()), f"covCR_{prog}": float(np.cov(C, R)[0, 1]),
                            f"betaY_{prog}": slope(Y), f"betaC_{prog}": slope(C), f"betaR_{prog}": slope(R)})
                rec[f"varR_frac_{prog}"] = rec[f"varR_{prog}"] / rec[f"varY_{prog}"] if rec[f"varY_{prog}"] > 0 else np.nan
            hep = np.where(d.major.to_numpy() == "hepatocyte")[0]
            macs = np.where(d.major.to_numpy() == "macrophage")[0]
            if len(hep) > 20 and len(macs) > 20:
                th = cKDTree(xy[hep])
                dd, _ = th.query(xy[macs])
                for a_, b_ in [(0, 30), (30, 60), (60, 120), (120, 1e9)]:
                    mm = (dd >= a_) & (dd < b_)
                    if mm.sum() > 5:
                        rec[f"mac_LD_{a_}_{b_}"] = float(d.LD.to_numpy()[macs][mm].mean())
                        rec[f"mac_FAO_{a_}_{b_}"] = float(d.FAO.to_numpy()[macs][mm].mean())
                        rec[f"mac_c3_frac_{a_}_{b_}"] = float((d["sub"].to_numpy()[macs][mm] == "3").mean())
                        rec[f"n_mac_{a_}_{b_}"] = int(mm.sum())
            out.append(rec)
        return pd.DataFrame(out)
    U = unmix(AN)
    U.to_csv(T2 / "gse332850_unmixing_per_sample.tsv", sep="\t", index=False)
    cols = ["sample", "mac_LD_0_30", "mac_LD_60_120", "mac_LD_120_1000000000.0", "mac_c3_frac_0_30", "n_mac_0_30"]
    U[[c for c in cols if c in U.columns]].to_csv(T2 / "gse332850_distance_gradients.tsv", sep="\t", index=False)
    log(f"unmixing rows {len(U)}")


if __name__ == "__main__":
    main()
