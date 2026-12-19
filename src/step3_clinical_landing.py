"""MetaTerrain 2.0 Step 3: patient-level subcluster proportions vs RFS/OS (Cox, BCLC-adjusted)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from mtconfig import load

CFG = load()
V2 = CFG.work


def load_clinical():
    CFG.require("clinical_mash", "clinical_nonmash")

    def rd(path, c):
        d = pd.read_excel(path, header=1)
        d.columns = [str(x).replace("\n", " ").strip() for x in d.columns]
        d["cohort"] = c
        return d
    C = pd.concat([rd(CFG.clinical_mash, "MASH"),
                   rd(CFG.clinical_nonmash, "nonMASH")], ignore_index=True)
    C["pid"] = C["Patient"].astype(str).str.strip()
    C = C.drop_duplicates("pid")
    C["rfs_event"] = (pd.to_numeric(C["Relapse_state (Yes=0)"], errors="coerce") == 0).astype(int)
    C["rfs_time"] = pd.to_numeric(C["FPS_time"], errors="coerce")
    C["os_event"] = (pd.to_numeric(C["OS_state (Yes=0)"], errors="coerce") == 0).astype(int)
    C["os_time"] = pd.to_numeric(C["OS_time"], errors="coerce")
    C["bclc"] = C["BCLC_stage"].astype(str).str.strip()
    return C


def cox(time, event, X, max_iter=50):
    t = np.asarray(time, float); e = np.asarray(event, int); X = np.asarray(X, float)
    beta = np.zeros(X.shape[1]); ok = False; H = None; ll = np.nan
    for _ in range(max_iter):
        eta = X @ beta; w = np.exp(np.clip(eta, -30, 30))
        grad = np.zeros_like(beta); H = np.zeros((X.shape[1], X.shape[1])); ll = 0.0
        for i in np.where(e == 1)[0]:
            risk = np.where(t >= t[i])[0]
            sw = w[risk].sum()
            m = (w[risk, None] * X[risk]).sum(0) / sw
            d = X[risk] - m
            grad += X[i] - m
            H -= np.einsum('i,ij,ik->jk', w[risk], d, d) / sw
            ll += eta[i] - np.log(sw)
        try:
            step = np.linalg.solve(-H + 1e-8 * np.eye(len(beta)), grad)
        except np.linalg.LinAlgError:
            return beta, np.full(len(beta), np.nan), ll, False
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            ok = True
            break
    se = np.sqrt(np.diag(np.linalg.inv(-H + 1e-8 * np.eye(len(beta)))))
    return beta, se, ll, ok


def fit_feature(d, feat, endpoint):
    tcol, ecol = ("rfs_time", "rfs_event") if endpoint == "rfs" else ("os_time", "os_event")
    t, e = d[tcol], d[ecol]
    m = d[[feat, "bclc"]].notna().all(1) & t.notna() & (t > 0)
    dd = d[m]
    if len(dd) < 30 or dd[ecol].sum() < 8:
        return None
    x = (dd[feat] - dd[feat].mean()) / (dd[feat].std(ddof=1) or 1)
    X1 = np.column_stack([x.to_numpy(float), (dd.bclc == "B").to_numpy(float), (dd.bclc == "C").to_numpy(float)])
    b, se, ll, ok = cox(dd[tcol], dd[ecol], X1)
    if not ok or not np.isfinite(se[0]):
        return None
    X0 = np.column_stack([(dd.bclc == "B").to_numpy(float), (dd.bclc == "C").to_numpy(float)])
    _, _, ll0, _ = cox(dd[tcol], dd[ecol], X0)
    lrt = 2 * (ll - ll0)
    return dict(n=len(dd), events=int(dd[ecol].sum()), hr=float(np.exp(b[0])),
                lo=float(np.exp(b[0] - 1.96 * se[0])), hi=float(np.exp(b[0] + 1.96 * se[0])),
                p=float(2 * stats.norm.sf(abs(b[0] / se[0]))), lrt_p=float(stats.chi2.sf(max(lrt, 0), 1)))


def main():
    C = load_clinical()
    feats = {}
    mac = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")
    hep = pd.read_parquet(V2 / "tables/scrna_hepatocyte_fine_obs.parquet")
    for name, df, col in [("mac", mac, "fine_macrophage"), ("hep", hep, "fine_hepatocyte")]:
        cnt = df.groupby(["patient", col]).size().unstack(fill_value=0)
        tot = cnt.sum(1)
        prop = cnt.div(tot, axis=0)
        for c in prop.columns:
            feats[f"{name}_c{c}"] = prop[c]
        if name == "mac":
            lk = prop.get("3", pd.Series(0, index=prop.index)) / prop.get("8", pd.Series(1e-6, index=prop.index)).replace(0, 1e-6)
            feats["LAM_Kupffer_ratio"] = lk
    F = pd.DataFrame(feats)
    F.index.name = "pid"
    D = F.join(C.set_index("pid"), how="inner")
    print("patients with features", len(D), "RFS events", int(D.rfs_event.sum()), "OS events", int(D.os_event.sum()))
    rows = []
    for f in F.columns:
        for ep in ("rfs", "os"):
            r = fit_feature(D, f, ep)
            if r:
                rows.append(dict(feature=f, endpoint=ep, **r))
    R = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    for ep in ("rfs", "os"):
        m = R.endpoint == ep
        R.loc[m, "q_bh"] = multipletests(R.loc[m, "p"], method="fdr_bh")[1]
    R = R.sort_values(["endpoint", "p"])
    R.to_csv(V2 / "tables/clinical_cox_scan.tsv", sep="\t", index=False)
    # pathology associations
    path = []
    for f in F.columns:
        for grp, col in [("MVI", "Venous_invasion"), ("MASH", "cohort")]:
            if col not in D.columns:
                continue
            v = pd.to_numeric(D[col], errors="coerce") if col == "Venous_invasion" else (D[col] == "MASH").astype(float)
            ok = v.notna() & D[f].notna()
            if ok.sum() < 20 or v[ok].nunique() < 2:
                continue
            a = D.loc[ok & (v == 1), f]; b = D.loc[ok & (v == 0), f]
            if len(a) >= 5 and len(b) >= 5:
                u = stats.mannwhitneyu(a, b)
                path.append(dict(feature=f, group=grp, n1=len(a), n0=len(b),
                                 median1=float(a.median()), median0=float(b.median()), p=float(u.pvalue)))
    pd.DataFrame(path).to_csv(V2 / "tables/clinical_pathology_assoc.tsv", sep="\t", index=False)
    print(R.head(12).round(3).to_string(index=False))
    json.dump(dict(patients=int(len(D)), rfs_events=int(D.rfs_event.sum()), os_events=int(D.os_event.sum()),
                   n_features=len(F.columns)), open(V2 / "tables/step3_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
