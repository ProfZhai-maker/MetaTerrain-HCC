"""Recompute the release-consistency checks for the MetaTerrain HCC package.

The tool reads the generated tables and plot caches and reports, without
modifying anything:

* Fig. 2n  : private and external NMI variance summaries, for the cell-level
             table, the 60 um grid cache and the 15-section per-sample table.
* Fig. 4m  : per-cell-type counts in the four private Xenium caches, with and
             without the `Low_quality` class.
* S5/S6    : why the per-sample table has 15 sections while the galleries have
             17, with the cell-type counts that trigger the filter.
* Fig. 2a  : R2_comp, Var(C)/Var(Y), Var(R)/Var(Y) and 2Cov/Var(Y) for DIFF
             and NMI.
* Sources  : presence of the tables needed by the main-figure panels.

Usage:

    python tools/audit_release.py --work work
    python tools/audit_release.py --work work --json

Missing files are reported as `MISSING`, never as zero.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _csv(path: Path):
    return pd.read_csv(path, sep="\t") if path.is_file() else None


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def fig2n(work: Path) -> dict:
    out: dict = {}
    p0 = _csv(work / "tables_r3/p0_unmixing_dual_metrics.tsv")
    if p0 is None:
        out["cell_level"] = "MISSING"
    else:
        gse = p0[p0["sample"].astype(str).str.startswith("C0") & (p0.metric == "NMI")]
        xen = p0[p0["sample"].astype(str).str.startswith("xenium_") & (p0.metric == "NMI")]
        out["cell_level"] = {
            "private_n": int(xen["sample"].nunique()),
            "private_varR_pct": round(float(xen.varR_frac.median() * 100), 3),
            "private_r2_pct": round(float(xen.r2_comp.median() * 100), 3),
            "external_n": int(gse["sample"].nunique()),
            "external_varR_pct": round(float(gse.varR_frac.median() * 100), 3),
            "external_r2_pct": round(float(gse.r2_comp.median() * 100), 3),
        }

    metas = [json.loads(Path(f).read_text()) for f in glob.glob(str(work / "plot_cache/gse332850_grids/*_meta.json"))]
    out["grid_cache"] = (
        {
            "n": len(metas),
            "varR_pct": round(float(np.median([m["varR_frac"] for m in metas]) * 100), 3),
            "r2_pct": round(float(np.median([m["r2_comp"] for m in metas]) * 100), 3),
        }
        if metas else "MISSING"
    )

    step6 = _csv(work / "tables_r2/gse332850_unmixing_per_sample.tsv")
    out["step6_table"] = (
        {
            "n": int(len(step6)),
            "varR_pct": round(float(step6.varR_frac_LD_minus_FAO.median() * 100), 3),
        }
        if step6 is not None and "varR_frac_LD_minus_FAO" in step6 else "MISSING"
    )
    return out


def fig4m(work: Path) -> dict:
    files = sorted(glob.glob(str(work / "plot_cache/xenium4_grids/*_cells_real.parquet")))
    if not files:
        return "MISSING"
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["section"] = Path(f).name.split("_")[0]
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)
    counts = a.cell_type.value_counts()
    keep = a[a.cell_type != "Low_quality"]
    return {
        "total_cells": int(len(a)),
        "cell_types": int(a.cell_type.nunique()),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "excluding_low_quality": int(len(keep)),
        "types_excluding_low_quality": int(keep.cell_type.nunique()),
    }


def s5s6(work: Path) -> dict:
    metas = glob.glob(str(work / "plot_cache/gse332850_grids/*_meta.json"))
    step6 = _csv(work / "tables_r2/gse332850_unmixing_per_sample.tsv")
    ann_path = work / "tables_r2/gse332850_cell_annotation.parquet"
    ann = pd.read_parquet(ann_path) if ann_path.is_file() else None
    out: dict = {
        "gallery_sections": len(metas) if metas else "MISSING",
        "step6_sections": int(len(step6)) if step6 is not None else "MISSING",
    }
    if ann is None:
        out["excluded"] = "MISSING annotation table"
        return out
    in_step6 = set(step6["sample"]) if step6 is not None else set()
    excluded = []
    for sample, d in ann.groupby("sample"):
        if sample == "unassigned" or sample in in_step6:
            continue
        excluded.append(
            {
                "sample": str(sample),
                "cells": int(len(d)),
                "macrophages": int((d.major == "macrophage").sum()),
                "hepatocytes": int((d.major == "hepatocyte").sum()),
            }
        )
    out["excluded"] = excluded
    out["filter"] = {"min_cells": 500, "min_macrophages": 30, "min_hepatocytes": 30}
    return out


def fig2a(work: Path) -> dict:
    p0 = _csv(work / "tables_r3/p0_unmixing_dual_metrics.tsv")
    if p0 is None:
        return "MISSING"
    out = {}
    for metric in ("DIFF", "NMI"):
        d = p0[p0.metric == metric]
        out[metric] = {
            "varR_pct": round(float(d.varR_frac.median() * 100), 3),
            "r2_comp_pct": round(float(d.r2_comp.median() * 100), 3),
            "varC_pct": round(float((d.varC / d.varY).median() * 100), 3),
            "two_cov_pct": round(float((2 * d.covCR / d.varY).median() * 100), 3),
        }
    return out


SOURCES = [
    "tables/spot_v2_metrics.parquet",
    "tables/tile_v2_metrics.parquet",
    "tables/visium_v2_benchmark.tsv",
    "tables/visium_terrain_zones_codex.tsv",
    "tables/scrna_macrophage_subclusters.tsv",
    "tables/scrna_hepatocyte_subclusters.tsv",
    "tables/scrna_macrophage_fine_obs.parquet",
    "tables/scrna_hepatocyte_fine_obs.parquet",
    "tables_r2/signatures_top30_all.tsv",
    "tables_r2/mif_antibody_specificity_ranking.tsv",
    "tables_r2/mac_subcluster_immune_corr.tsv",
    "tables_r2/endmember_classifier_cv.tsv",
    "tables_r2/gse332850_unmixing_per_sample.tsv",
    "tables_r2/gse332850_distance_gradients.tsv",
    "tables_r2/gse332850_cell_annotation.parquet",
    "tables_r3/p0_unmixing_dual_metrics.tsv",
    "tables_r3/p0_residual_moran_nonnoise.tsv",
    "tables_r3/p1_visium_mac_c3_partial_assoc.tsv",
    "tables_r3/p1_xenium_mac_c3_loo_bridge.tsv",
    "tables_r3/p2_mvi_roc_delong_logistic.tsv",
    "tables_r3/p2_survival_remark_full.tsv",
    "tables_final/tcga_lihc_survival_summary.tsv",
    "tables_final/tcga_lihc_km_curves_data.tsv",
    "plot_cache/tables/visium_9ch_corr_matrix.tsv",
    "plot_cache/tables/visium_pca_scree.tsv",
    "plot_cache/tables/visium_codex_16sec_corrs.tsv",
    "plot_cache/tables/visium_paired_zones_13.tsv",
    "plot_cache/tables/visium_48sec_zone_props.tsv",
    "plot_cache/tables/endmember_cv_confusion_matrix.tsv",
    "plot_cache/tables/gse332850_grid_meta.tsv",
    "plot_cache/tables/xenium4_slope_and_zones.tsv",
    "plot_cache/scrna/umap_global_80k.parquet",
    "plot_cache/scrna/umap_hep_78k.parquet",
    "plot_cache/scrna/umap_mac_68k.parquet",
    "plot_cache/tables/scrna_79pt_major_props.tsv",
    "plot_cache/tables/scrna_hep8_dotplot.tsv",
    "plot_cache/tables/scrna_mac12_dotplot.tsv",
    "plot_cache/clinical/private_79_plotdata.tsv",
]


def sources(work: Path) -> dict:
    return {rel: ("OK" if (work / rel).is_file() else "MISSING") for rel in SOURCES}


def audit(work: Path) -> dict:
    return {
        "work_dir": str(work),
        "fig2n": fig2n(work),
        "fig4m": fig4m(work),
        "s5s6": s5s6(work),
        "fig2a": fig2a(work),
        "sources": sources(work),
    }


def render(report: dict) -> str:
    lines = [f"work_dir: {report['work_dir']}", "", "== Fig. 2n =="]
    for key, value in report["fig2n"].items():
        lines.append(f"  {key}: {value}")
    lines += ["", "== Fig. 4m =="]
    f4 = report["fig4m"]
    if f4 == "MISSING":
        lines.append("  MISSING")
    else:
        for key in ("total_cells", "cell_types", "excluding_low_quality", "types_excluding_low_quality"):
            lines.append(f"  {key}: {f4[key]}")
        lines.append("  counts: " + ", ".join(f"{k}={v}" for k, v in f4["counts"].items()))
    lines += ["", "== S5/S6 =="]
    for key, value in report["s5s6"].items():
        lines.append(f"  {key}: {value}")
    lines += ["", "== Fig. 2a =="]
    if isinstance(report["fig2a"], dict):
        for metric, value in report["fig2a"].items():
            lines.append(f"  {metric}: {value}")
    else:
        lines.append(f"  {report['fig2a']}")
    lines += ["", "== Sources =="]
    for rel, status in report["sources"].items():
        lines.append(f"  {status:7s} {rel}")
    missing = sum(1 for v in report["sources"].values() if v != "OK")
    lines += ["", f"missing sources: {missing}/{len(report['sources'])}"]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args()
    report = audit(args.work)
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
