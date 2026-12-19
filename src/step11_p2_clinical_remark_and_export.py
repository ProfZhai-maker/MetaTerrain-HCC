"""Step 11 (P2): REMARK-style clinical statistics + Round-3 figures."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mtconfig import load

CFG = load()
V2 = CFG.work
T3 = V2 / "tables_r3"; T3.mkdir(parents=True, exist_ok=True)
F3 = V2 / "figures_r3"; F3.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
CUT = float(CFG.params.get("mac_c3_cutoff", 0.1447))


def clinical():
    CFG.require("clinical_mash", "clinical_nonmash")

    def rd(path, c):
        d = pd.read_excel(path, header=1)
        d.columns = [str(x).replace("\n", " ").strip() for x in d.columns]
        d["cohort"] = c
        return d
    C = pd.concat([rd(CFG.clinical_mash, "MASH"),
                   rd(CFG.clinical_nonmash, "nonMASH")], ignore_index=True)
    C["pid"] = C["Patient"].astype(str).str.strip()
    C = C.drop_duplicates("pid").set_index("pid")
    return C


def cox(time, event, X, max_iter=50):
    t = np.asarray(time, float); e = np.asarray(event, int); X = np.asarray(X, float)
    beta = np.zeros(X.shape[1]); ok = False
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


def roc_points(x, y):
    thr = np.unique(x)[::-1]
    tpr, fpr = [0.0], [0.0]
    for c in thr:
        pred = x >= c
        tpr.append(float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)))
        fpr.append(float((pred & (y == 0)).sum() / max((y == 0).sum(), 1)))
    return np.array(fpr), np.array(tpr)


def km(t, e):
    t = np.asarray(t, float); e = np.asarray(e, int)
    times = np.unique(t[e == 1]); s = 1.0; surv = [(0, 1.0)]; at = len(t)
    for tt in times:
        n = (t >= tt).sum(); d = ((t == tt) & (e == 1)).sum()
        if n == 0:
            continue
        s *= (1 - d / n); surv.append((tt, s))
    return np.array(surv)


def logrank(t, e, g):
    t = np.asarray(t, float); e = np.asarray(e, int); g = np.asarray(g, bool)
    O1 = E1 = V = 0.0
    for tt in np.unique(t[e == 1]):
        n = (t >= tt).sum(); n1 = (g & (t >= tt)).sum()
        d = ((t == tt) & (e == 1)).sum(); d1 = ((t == tt) & (e == 1) & g).sum()
        if n < 2:
            continue
        E1 += d * n1 / n
        V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
        O1 += d1
    chi = (O1 - E1) ** 2 / V if V > 0 else np.nan
    return float(chi), float(stats.chi2.sf(chi, 1)) if np.isfinite(chi) else np.nan


def main():
    C = clinical()
    audit = dict(rows=len(C))
    audit["MVI_nonnull"] = int(pd.to_numeric(C.get("MVI"), errors="coerce").notna().sum()) if "MVI" in C else 0
    audit["Venous_nonnull"] = int(pd.to_numeric(C.get("Venous_invasion"), errors="coerce").notna().sum())
    if "MVI" in C:
        a = pd.to_numeric(C["MVI"], errors="coerce"); b = pd.to_numeric(C["Venous_invasion"], errors="coerce")
        both = pd.concat([a, b], axis=1).dropna()
        audit["MVI_vs_Venous_agreement"] = float((both.iloc[:, 0] == both.iloc[:, 1]).mean()) if len(both) else None
        audit["cross"] = both.groupby([both.columns[0], both.columns[1]]).size().to_dict().__str__()
    C["rfs_t"] = pd.to_numeric(C["FPS_time"], errors="coerce")
    C["rfs_e"] = (pd.to_numeric(C["Relapse_state (Yes=0)"], errors="coerce") == 0).astype(int)
    C["os_t"] = pd.to_numeric(C["OS_time"], errors="coerce")
    C["os_e"] = (pd.to_numeric(C["OS_state (Yes=0)"], errors="coerce") == 0).astype(int)
    audit["relapse_events"] = int(C.rfs_e.sum()); audit["death_events"] = int(C.os_e.sum())
    audit["alive_no_relapse"] = int(((C.rfs_e == 0) & (C.os_e == 0)).sum())
    audit["died_without_relapse"] = int(((C.rfs_e == 0) & (C.os_e == 1)).sum())
    # composite RFS = earliest of recurrence / death
    C["crfs_t"] = np.nanmin(np.column_stack([C.rfs_t.fillna(1e9), C.os_t.fillna(1e9)]), axis=1)
    C["crfs_e"] = ((C.rfs_e == 1) | (C.os_e == 1)).astype(int)
    C.loc[C.crfs_t >= 1e9, "crfs_t"] = np.nan
    json.dump(audit, open(T3 / "p2_clinical_dictionary_audit.json", "w"), indent=1, default=str)

    F = pd.read_parquet(V2 / "tables/scrna_macrophage_fine_obs.parquet")
    prof = F.groupby(["patient", "fine_macrophage"]).size().unstack(fill_value=0)
    prof = prof.div(prof.sum(1), axis=0)
    M = pd.DataFrame(index=prof.index)
    M["mac_c3"] = prof.get("3", 0.0)
    M["mac_c9"] = prof.get("9", 0.0)
    M["mac_c4"] = prof.get("4", 0.0)
    M["LAM_Kupffer"] = prof.get("3", 0.0) / prof.get("8", pd.Series(1e-6, index=prof.index)).replace(0, 1e-6)
    D = M.join(C, how="inner")
    D["mvi"] = pd.to_numeric(D.get("Venous_invasion"), errors="coerce")
    print("patients", len(D), "mvi", int((D.mvi == 1).sum()))

    # ---------- MVI ROC + bootstrap
    def auc(x, y):
        return float(stats.mannwhitneyu(x[y == 1], x[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum()))
    rng = np.random.default_rng(20261214)
    roc_rows = []
    for f in ("mac_c3", "LAM_Kupffer"):
        d = D[[f, "mvi"]].dropna()
        a = auc(d[f].to_numpy(), d.mvi.to_numpy().astype(int))
        bs = []
        for _ in range(2000):
            idx = rng.choice(len(d), len(d), replace=True)
            dd = d.iloc[idx]
            if dd.mvi.nunique() == 2:
                bs.append(auc(dd[f].to_numpy(), dd.mvi.to_numpy().astype(int)))
        roc_rows.append(dict(feature=f, auc=a, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                             n=len(d), events=int(d.mvi.sum())))
    R = pd.DataFrame(roc_rows)
    R.to_csv(T3 / "p2_mvi_roc_delong_logistic.tsv", sep="\t", index=False)
    # paired bootstrap difference
    d1 = D[["mac_c3", "LAM_Kupffer", "mvi"]].dropna()
    diffs = []
    for _ in range(2000):
        idx = rng.choice(len(d1), len(d1), replace=True); dd = d1.iloc[idx]
        if dd.mvi.nunique() == 2:
            diffs.append(auc(dd.mac_c3.to_numpy(), dd.mvi.to_numpy().astype(int)) -
                         auc(dd.LAM_Kupffer.to_numpy(), dd.mvi.to_numpy().astype(int)))
    p_pair = float(2 * min((np.array(diffs) <= 0).mean(), (np.array(diffs) >= 0).mean()))

    # ---------- survival: high vs low mac_c3
    surv_rows, km_data = [], {}
    for ep, tc, ec in (("TTR", "rfs_t", "rfs_e"), ("RFS_composite", "crfs_t", "crfs_e"), ("OS", "os_t", "os_e")):
        d = D[["mac_c3", tc, ec]].dropna()
        if len(d) < 30 or d[ec].sum() < 8:
            continue
        g = (d.mac_c3 > CUT).to_numpy()
        chi, p = logrank(d[tc], d[ec], g)
        # Cox high vs low
        X = np.column_stack([g.astype(float)])
        b, se, ll, ok = cox(d[tc], d[ec], X)
        hr = float(np.exp(b[0])); lo = float(np.exp(b[0] - 1.96 * se[0])); hi = float(np.exp(b[0] + 1.96 * se[0]))
        # permutation-corrected maxstat
        perm = []
        for _ in range(500):
            ee = rng.permutation(d[ec].to_numpy())
            _, pp = logrank(d[tc], ee, g)
            perm.append(pp if np.isfinite(pp) else 1.0)
        p_perm = float((1 + (np.array(perm) <= p).sum()) / (1 + len(perm)))
        s_hi = km(d[tc][g], d[ec][g]); s_lo = km(d[tc][~g], d[ec][~g])
        km_data[ep] = (s_hi, s_lo, g, d)
        surv_rows.append(dict(endpoint=ep, cutoff=CUT, n_high=int(g.sum()), n_low=int((~g).sum()),
                              events=int(d[ec].sum()), hr=hr, lo=lo, hi=hi,
                              logrank_chi2=chi, p_raw=p, p_maxstat_perm=p_perm,
                              median_high=float(np.median(d[tc][g])), median_low=float(np.median(d[tc][~g]))))
    S = pd.DataFrame(surv_rows)
    S.to_csv(T3 / "p2_survival_remark_full.tsv", sep="\t", index=False)
    print(S.round(3).to_string(index=False))

    # ---------- Fig R3-1
    Dm = pd.read_csv(T3 / "p0_unmixing_dual_metrics.tsv", sep="\t")
    Mo = pd.read_csv(T3 / "p0_residual_moran_nonnoise.tsv", sep="\t")
    P1 = pd.read_csv(T3 / "p1_visium_mac_c3_partial_assoc.tsv", sep="\t")
    Xb = pd.read_csv(T3 / "p1_xenium_mac_c3_loo_bridge.tsv", sep="\t")
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.2))
    piv = Dm.pivot_table(index="sample", columns="metric", values="r2_comp")
    order = ["FAO", "LD", "NMI"]
    for i, c in enumerate([c for c in order if c in piv.columns]):
        ax[0, 0].scatter(np.full(len(piv), i), piv[c], s=7, color="#2b6cb0")
        ax[0, 0].plot([i - 0.2, i + 0.2], [piv[c].median()] * 2, color="k", lw=1)
    ax[0, 0].set_xticks(range(len(order))); ax[0, 0].set_xticklabels(order, fontsize=6)
    ax[0, 0].set_ylabel("R²_composition")
    ax[0, 0].set_title("a  composition share by metric", loc="left", fontsize=6.5)
    for i, m in enumerate(["NMI", "DIFF"]):
        d = Mo[Mo.metric == m]
        ax[0, 1].scatter(np.full(len(d), i), d.I, s=7, color="#2b6cb0")
    ax[0, 1].set_xticks([0, 1]); ax[0, 1].set_xticklabels(["NMI residual", "DIFF residual"], fontsize=6)
    ax[0, 1].set_ylabel("Moran's I (within-cell-type null ≈ 0)")
    ax[0, 1].set_title("b  residual spatial structure", loc="left", fontsize=6.5)
    ax[1, 0].hist(P1.b2, bins=12, color="#718096")
    ax[1, 0].axvline(0, color="k", lw=0.7)
    ax[1, 0].set_xlabel("partial Spearman (NMI | mac+epi+depth+7 markers)")
    ax[1, 0].set_title(f"c  Visium: NMI vs mac_c3 signature (n={len(P1)})", loc="left", fontsize=6.5)
    if len(Xb):
        ax[1, 1].scatter(Xb.rho_raw, Xb.rho_partial, s=18, color="#c53030")
        xen_labels = dict(zip(Xb["sample"], Xb["label"])) if "label" in Xb.columns else {}
        for _, r in Xb.iterrows():
            ax[1, 1].annotate(xen_labels.get(int(r["sample"]), f"#{int(r['sample'])}"),
                              (r.rho_raw, r.rho_partial), fontsize=4.5)
        ax[1, 1].set_xlabel("raw Spearman"); ax[1, 1].set_ylabel("partial (mac/epi/UMI)")
    ax[1, 1].set_title("d  Xenium LOO residual vs mac_c3 module", loc="left", fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(F3 / f"FigR3_1_P0_P1_Unmixing_Moran_and_macC3_Bridge.{ext}", dpi=300)
    plt.close(fig)

    # ---------- Fig R3-2
    fig = plt.figure(figsize=(7.8, 4.8))
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    for r in R.itertuples():
        dd = D[[r.feature, "mvi"]].dropna()
        fpr, tpr = roc_points(dd[r.feature].to_numpy(), dd.mvi.to_numpy().astype(int))
        ax.plot(fpr, tpr, lw=1.2, label=f"{r.feature} AUC={r.auc:.2f} (95%CI {r.lo:.2f}-{r.hi:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.6)
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("sensitivity")
    ax.legend(fontsize=4.8, frameon=False)
    ax.set_title(f"a  MVI ROC (paired bootstrap P={p_pair:.2f})", loc="left", fontsize=6.5)
    for k, ep in enumerate([e for e in ("TTR", "OS") if e in km_data]):
        ax = fig.add_subplot(gs[0, 1] if k == 0 else gs[1, 1])
        s_hi, s_lo, g, d = km_data[ep]
        ax.step(s_hi[:, 0], s_hi[:, 1], where="post", color="#c53030", lw=1.2, label=f"mac_c3 high (n={int(g.sum())})")
        ax.step(s_lo[:, 0], s_lo[:, 1], where="post", color="#2b6cb0", lw=1.2, label=f"low (n={int((~g).sum())})")
        row = S[S.endpoint == ep].iloc[0]
        ax.set_title(f"{'b' if k==0 else 'c'}  {ep}: HR {row.hr:.2f} (P={row.p_raw:.3f}, perm {row.p_maxstat_perm:.3f})",
                     loc="left", fontsize=6.2)
        ax.set_xlabel("months"); ax.set_ylabel("survival")
        ax.legend(fontsize=4.5, frameon=False)
        # risk table
        tcol = 'rfs_t' if ep == 'TTR' else 'os_t'
        for tt in [0, 12, 24, 36]:
            hi_n = int((d[tcol][g] >= tt).sum()); lo_n = int((d[tcol][~g] >= tt).sum())
            ax.text(tt, -0.10, f"{hi_n}/{lo_n}", fontsize=3.8, ha="center", transform=ax.get_xaxis_transform())
    ax = fig.add_subplot(gs[1, 0])
    rows = S.copy()
    for i, r in enumerate(rows.itertuples()):
        ax.plot([r.lo, r.hi], [i, i], color="#2b6cb0", lw=1.2)
        ax.plot(r.hr, i, "o", ms=3)
    ax.axvline(1, color="grey", lw=0.6, ls="--")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows.endpoint, fontsize=5)
    ax.set_xlabel("HR (high vs low mac_c3)")
    ax.set_title("d  forest (unadjusted)", loc="left", fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(F3 / f"FigR3_2_P2_Clinical_REMARK_KM_ROC_Forest.{ext}", dpi=300)
    plt.close(fig)
    json.dump(dict(mvi_paired_p=p_pair, patients=int(len(D)), mvi_pos=int((D.mvi == 1).sum())),
              open(T3 / "p2_summary.json", "w"), indent=1)
    print("figures written; paired MVI P", p_pair)


if __name__ == "__main__":
    main()
