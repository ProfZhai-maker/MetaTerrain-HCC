"""Step 12: TCGA-LIHC external validation via cBioPortal API (Xena S3 blocked)."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

from mtconfig import load

CFG = load()
V2 = CFG.work
TF = V2 / "tables_final"; TF.mkdir(parents=True, exist_ok=True)
API = "https://www.cbioportal.org/api"
STUDY = "lihc_tcga_pan_can_atlas_2018"
PROF = f"{STUDY}_rna_seq_v2_mrna"
CACHE = CFG.inputs.get("tcga_cache") or (V2 / "ext_tcga")
CACHE.mkdir(parents=True, exist_ok=True)
ALLOW_NETWORK = os.environ.get("METATERRAIN_ALLOW_NETWORK") == "1"

SIG20 = ["CSTB", "VIM", "LGALS1", "S100A10", "FABP5", "S100A11", "S100A6", "ANXA2", "GPNMB", "SPP1",
         "PLIN2", "ENO1", "CTSD", "GAPDH", "FTL", "LGALS3", "PKM", "LSP1", "SH3BGRL3", "FTH1"]
CORE6 = ["SPP1", "FABP5", "PLIN2", "GPNMB", "CSTB", "S100A6"]
CFG.require("gene_sets")
gs = pd.read_csv(CFG.gene_sets, sep="\t")
LD_G = sorted(set(gs[gs.program == "lipid_droplet_go"].gene.astype(str)))
FAO_G = sorted(set(gs[gs.program == "fatty_acid_degradation"].gene.astype(str)))


def get(path, tries=3):
    if not ALLOW_NETWORK:
        raise RuntimeError(
            "network access is disabled; set METATERRAIN_ALLOW_NETWORK=1 to query cBioPortal, "
            "or populate the configured tcga_cache directory first"
        )
    for t in range(tries):
        try:
            with urllib.request.urlopen(API + path, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if t == tries - 1:
                raise
            time.sleep(2)


def fetch_gene(sym):
    f = CACHE / f"gene_{sym}.json"
    if f.exists():
        return json.load(open(f))
    g = get(f"/genes/{sym}")
    d = get(f"/molecular-profiles/{PROF}/molecular-data?sampleListId={PROF}&entrezGeneId={g['entrezGeneId']}")
    json.dump(d, open(f, "w"))
    return d


def fetch_json(name, path):
    """Cache a non-gene endpoint so a later run can work without network."""
    f = CACHE / name
    if f.exists():
        return json.load(open(f))
    d = get(path)
    json.dump(d, open(f, "w"))
    return d


def main():
    clin = pd.DataFrame(fetch_json("clinical_patient.json", f"/studies/{STUDY}/clinical-data?clinicalDataType=PATIENT"))
    samp = pd.DataFrame(fetch_json("clinical_sample.json", f"/studies/{STUDY}/clinical-data?clinicalDataType=SAMPLE"))
    samples = fetch_json("sample_ids.json", f"/sample-lists/{PROF}/sample-ids")
    samples = [s for s in samples if s.endswith("-01")]
    # one sample per patient
    pmap = {}
    for s in samples:
        pmap.setdefault(s[:12], s)
    keep = sorted(pmap.values())
    print("primary tumour samples:", len(keep), "patients:", len(pmap))

    genes = sorted(set(SIG20 + CORE6 + LD_G + FAO_G))
    print("genes to fetch", len(genes))
    expr = {}
    for g in genes:
        d = fetch_gene(g)
        expr[g] = {x["sampleId"]: x.get("value") for x in d if x["sampleId"] in set(keep)}
    E = pd.DataFrame(expr)
    print("expression matrix", E.shape)

    C = clin.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    S = samp.pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")
    S = S.reindex(E.index)
    C = C.reindex([s[:12] for s in E.index])

    def num(x):
        return pd.to_numeric(x, errors="coerce")

    os_t = num(C.get("OS_MONTHS")); os_e = C.get("OS_STATUS", pd.Series(index=C.index)).astype(str).str.startswith("1").astype(int)
    pfi_t = num(C.get("DFS_MONTHS")); pfi_e = C.get("DFS_STATUS", pd.Series(index=C.index)).astype(str).str.startswith("1").astype(int)
    age_years = num(C.get("AGE")); sex_label = C.get("SEX")
    stage = C.get("AJCC_PATHOLOGIC_TUMOR_STAGE", pd.Series(index=C.index)).astype(str)
    vasc = None
    for c in S.columns:
        if "VASCULAR" in str(c).upper():
            vasc = S[c].astype(str)
            break

    Z = (E - E.mean()) / E.std()
    calcs = pd.DataFrame(index=E.index)
    calcs["sig20"] = Z[[g for g in SIG20 if g in Z.columns]].mean(1)
    calcs["core6"] = Z[[g for g in CORE6 if g in Z.columns]].mean(1)
    calcs["LD"] = E[[g for g in LD_G if g in E.columns]].mean(1)
    calcs["FAO"] = E[[g for g in FAO_G if g in E.columns]].mean(1)
    calcs["NMI"] = (calcs.LD - calcs.FAO) / (calcs.LD + calcs.FAO + 1e-6)
    D = calcs.join(pd.DataFrame({"os_t": os_t.values, "os_e": os_e.values,
                                 "pfi_t": pfi_t.values, "pfi_e": pfi_e.values,
                                 "age": age_years.values, "sex": sex_label.values, "stage": stage.values}, index=calcs.index))
    if vasc is not None:
        D["vasc"] = vasc.values
    D = D.dropna(subset=["os_t", "os_e"])
    print("analysis set", len(D), "OS events", int(D.os_e.sum()))

    def cox(t, e, X, max_iter=50):
        t = np.asarray(t, float); e = np.asarray(e, int); X = np.asarray(X, float)
        beta = np.zeros(X.shape[1]); ok = False; H = None; ll = 0.0
        for _ in range(max_iter):
            eta = X @ beta; w = np.exp(np.clip(eta, -30, 30))
            grad = np.zeros_like(beta); H = np.zeros((X.shape[1], X.shape[1])); ll = 0.0
            for i in np.where(e == 1)[0]:
                risk = np.where(t >= t[i])[0]; sw = w[risk].sum()
                m = (w[risk, None] * X[risk]).sum(0) / sw
                grad += X[i] - m
                H -= np.einsum('i,ij,ik->jk', w[risk], X[risk] - m, X[risk] - m) / sw
                ll += eta[i] - np.log(sw)
            try:
                step = np.linalg.solve(-H + 1e-8 * np.eye(len(beta)), grad)
            except np.linalg.LinAlgError:
                return beta, np.full(len(beta), np.nan), ll, False
            beta = beta + step
            if np.max(np.abs(step)) < 1e-8:
                ok = True; break
        se = np.sqrt(np.diag(np.linalg.inv(-H + 1e-8 * np.eye(len(beta)))))
        return beta, se, ll, ok

    def logrank(t, e, g):
        O1 = E1 = V = 0.0
        for tt in np.unique(np.asarray(t)[np.asarray(e) == 1]):
            n = (t >= tt).sum(); n1 = (g & (t >= tt)).sum()
            d = ((t == tt) & (e == 1)).sum(); d1 = ((t == tt) & (e == 1) & g).sum()
            if n < 2:
                continue
            E1 += d * n1 / n; V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1); O1 += d1
        chi = (O1 - E1) ** 2 / V if V > 0 else np.nan
        return chi, float(stats.chi2.sf(chi, 1)) if np.isfinite(chi) else np.nan

    rows, km = [], []
    for feat in ("sig20", "core6", "NMI"):
        for ep, tc, ec in (("OS", "os_t", "os_e"), ("DFS", "pfi_t", "pfi_e")):
            d = D[[feat, tc, ec, "age", "sex", "stage"]].dropna(subset=[feat, tc, ec])
            if len(d) < 50 or d[ec].sum() < 10:
                continue
            cut = d[feat].median()
            g = (d[feat] > cut).to_numpy()
            chi, p = logrank(d[tc], d[ec], g)
            b, se, ll, ok = cox(d[tc], d[ec], g.astype(float)[:, None])
            hr, lo, hi = float(np.exp(b[0])), float(np.exp(b[0] - 1.96 * se[0])), float(np.exp(b[0] + 1.96 * se[0]))
            xz = ((d[feat] - d[feat].mean()) / d[feat].std()).to_numpy()
            b2, se2, _, _ = cox(d[tc], d[ec], xz[:, None])
            # multivariable: high/low + stage III/IV + age + male
            st = d.stage.astype(str).str.contains("III|IV").astype(float).to_numpy()
            male = (d.sex.astype(str).str.upper().str.startswith("M")).astype(float).to_numpy()
            Xm = np.column_stack([g.astype(float), st, d.age.to_numpy(float), male])
            bm, sem, _, _ = cox(d[tc], d[ec], Xm)
            rows.append(dict(feature=feat, endpoint=ep, n=len(d), events=int(d[ec].sum()), cutoff=float(cut),
                             hr_split=hr, split_lo=lo, split_hi=hi, logrank_p=p,
                             hr_cont=float(np.exp(b2[0])), cont_lo=float(np.exp(b2[0] - 1.96 * se2[0])),
                             cont_hi=float(np.exp(b2[0] + 1.96 * se2[0])),
                             hr_mv=float(np.exp(bm[0])), mv_lo=float(np.exp(bm[0] - 1.96 * sem[0])),
                             mv_hi=float(np.exp(bm[0] + 1.96 * sem[0])),
                             mv_p=float(2 * stats.norm.sf(abs(bm[0] / sem[0])))))
            km.append(dict(feature=feat, endpoint=ep, cut=float(cut),
                           high=((d[tc][g], d[ec][g])), low=((d[tc][~g], d[ec][~g]))))
    R = pd.DataFrame(rows)
    R.to_csv(TF / "tcga_lihc_survival_summary.tsv", sep="\t", index=False)
    print(R.round(3).to_string(index=False))

    # KM data (long format)
    km_rows = []
    for k in km:
        for grp, (t, e) in (("high", k["high"]), ("low", k["low"])):
            for ti, ei in zip(np.asarray(t, float), np.asarray(e, int)):
                km_rows.append(dict(feature=k["feature"], endpoint=k["endpoint"], group=grp, time=ti, event=ei))
    pd.DataFrame(km_rows).to_csv(TF / "tcga_lihc_km_curves_data.tsv", sep="\t", index=False)

    # vascular invasion
    vi = []
    if "vasc" in D.columns:
        for feat in ("sig20", "core6", "NMI"):
            v = D["vasc"].astype(str).str.upper()
            pos = v.str.contains("YES|PRESENT|1")
            d = D[[feat]].join(pos.rename("pos")).dropna()
            if d.pos.nunique() == 2 and d.pos.sum() >= 5:
                u = stats.mannwhitneyu(d[feat][d.pos], d[feat][~d.pos])
                auc = u.statistic / (d.pos.sum() * (~d.pos).sum())
                vi.append(dict(feature=feat, n=len(d), pos=int(d.pos.sum()), auc=float(auc), p=float(u.pvalue),
                               median_pos=float(d[feat][d.pos].median()), median_neg=float(d[feat][~d.pos].median())))
    else:
        vi.append(dict(feature="none", n=0, pos=0, auc=np.nan, p=np.nan, median_pos=np.nan, median_neg=np.nan))
    pd.DataFrame(vi).to_csv(TF / "tcga_lihc_vascular_invasion.tsv", sep="\t", index=False)
    json.dump(dict(samples=int(len(E)), patients=int(D.shape[0]), os_events=int(D.os_e.sum()),
                   pfi_events=int(pd.to_numeric(D.pfi_e, errors="coerce").sum()),
                   vascular_field=("vasc" in D.columns), genes=len(genes)),
              open(TF / "tcga_summary.json", "w"), indent=1)
    print(json.load(open(TF / "tcga_summary.json")))


if __name__ == "__main__":
    main()
