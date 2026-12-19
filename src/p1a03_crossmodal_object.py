"""P1A-03: cross-modal object on the official transformed coordinates.

Why this run exists
-------------------
P1A-02 established that only a median 24.5 % of a section's spots fall inside its matched
CODEX field of view, and P1A-02b established that the 28 position files are 16 independent
sections (12 units share barcodes pairwise). The earlier per-region table
(`P1A_CROSSMODAL_REGION_OBJECT.tsv`, 09:43) paired Visium units to CODEX regions by file
order and reported 0 Visium spots for patient 70, so it does not represent the registered
object. This run rebuilds the cross-modal object with:

  * the unit -> region mapping read from `metadata.csv` (the same mapping P1A-02 used),
  * only spots inside the CODEX cell convex hull ("in-FOV"),
  * CODEX cells restricted to the spot-covered part of the field (<= 100 um from an in-FOV
    spot), i.e. the effective tissue intersection,
  * per-unit cell-type composition and per-unit endpoint testability (item by item),
  * a spot-level protein-neighbourhood feature table (cell-type counts and mean z-scored
    marker intensity within 100 um).

Thresholds declared before looking at results
---------------------------------------------
  TESTABLE    : >= 30 cells of the endpoint's cell type in the spot-covered subset
  LIMITED     : 1-29 such cells
  NOT_TESTABLE: 0 such cells, or the 51-protein panel contains no marker for the endpoint
  MARKER_ONLY : z-scored intensity exists but no cell type is assigned (per-region intensity,
                not a state fraction)

No transform is fitted. No biological endpoint is used to define the overlap.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.spatial import ConvexHull, cKDTree

from mtconfig import load

CFG = load()
CFG.require("zenodo_root")
Z = CFG.zenodo_root
OUT = CFG.work / "p1a"
OUT.mkdir(parents=True, exist_ok=True)
RADIUS_UM = 100.0
MIN_CELLS = 30

MARKERS = ["CD31", "CD34", "Podoplanin", "aSMA", "FAP", "CD8", "CD3", "CD68", "CD163", "CD206",
           "CD204", "PD1", "PDL1", "LAG3", "TOX", "TCF1", "Ki67", "FOXP3", "CD20", "INOS", "CD4",
           "KERATIN 8_18"]
TYPES = ["B cells", "CD4 T cells", "CD8 T cells", "Dendritic cells", "Endothelial cells",
         "Epithelium (INOS+)", "Epithelium (INOS-)", "Fibroblasts", "INFg+", "Macrophages",
         "Macrophages M2-like", "Neutrophils", "Stroma Uncharacterized", "Unknown"]
TYPE_CODE = {t: i for i, t in enumerate(TYPES)}

CONDITIONAL = {
    ("Endothelial cells",): ["CD31", "CD34", "Podoplanin"],
    ("Macrophages",): ["CD68", "CD163", "CD206", "CD204"],
    ("CD8 T cells",): ["CD8", "PD1", "PDL1", "LAG3", "TOX", "TCF1"],
    ("CD4 T cells",): ["CD4", "FOXP3"],
    ("Fibroblasts",): ["aSMA", "FAP"],
    ("Epithelium (INOS+)",): ["INOS", "KERATIN 8_18"],
    ("Epithelium (INOS-)", "Epithelium (INOS+)"): ["Ki67"],
}

ENDPOINTS = [
    ("endothelial_abundance", "Endothelial cells", "CD31/CD34/Podoplanin/aSMA", "abundance+position"),
    ("cd8_tcell_abundance", "CD8 T cells", "CD8/CD3", "abundance+position"),
    ("cd8_exhaustion_state", "CD8 T cells", "PD1/LAG3/TOX/TCF1 within CD8", "state (marker-level)"),
    ("cd4_tcell_abundance", "CD4 T cells", "CD4/CD3", "abundance+position"),
    ("treg_fraction", "CD4 T cells", "FOXP3 within CD4", "state (marker-level)"),
    ("macrophage_abundance", "Macrophages", "CD68/CD163/CD206/CD204", "abundance+position"),
    ("macrophage_m2like_fraction", "Macrophages M2-like", "CD163/CD206/CD204", "state"),
    ("fibroblast_caf_abundance", "Fibroblasts", "aSMA/FAP/Podoplanin", "abundance+position"),
    ("neutrophil_abundance", "Neutrophils", "CD15/CD11c", "abundance"),
    ("inos_epithelium_fraction", "Epithelium (INOS+)", "INOS/KERATIN 8_18", "state"),
    ("checkpoint_pdl1", None, "PDL1/PD1/VISTA", "marker-level only"),
    ("proliferation_ki67", None, "Ki67", "marker-level only"),
    ("metabolic_programme", None, "no metabolic protein in panel", "NOT_MEASURABLE"),
    ("hypoxia_state", None, "no CA9/HIF1A/GLUT1", "NOT_MEASURABLE"),
]


def norm(s):
    return str(s).lstrip("0")


def read_region(cz, region):
    cd = pd.read_csv(cz.open(f"CODEX-MIF/raw_data/{region}.cell_data.csv"))
    ct = pd.read_csv(cz.open(f"CODEX-MIF/raw_data/{region}.cell_types.csv"))
    ex = pd.read_csv(cz.open(f"CODEX-MIF/raw_data/{region}.expression.csv"),
                     usecols=["CELL_ID"] + MARKERS)
    cd = cd.set_index("CELL_ID")
    ct = ct.set_index("CELL_ID")
    ex = ex.set_index("CELL_ID")
    # pandas returns usecols in FILE order (alphabetical); reorder to MARKERS so that
    # MARKERS.index() and the numpy view agree. Without this the marker<->column mapping
    # silently shifts (caught by P1A-03b: CD8 count vs CD8 intensity came out ~0).
    ex = ex[MARKERS]
    common = cd.index.intersection(ct.index).intersection(ex.index)
    cd = cd.loc[common]
    ct = ct.reindex(common)
    ex = ex.reindex(common)
    return cd, ct, ex


def main():
    meta = pd.read_csv(Z / "metadata.csv")
    meta_by_label = {norm(r.region_label): r for r in meta.itertuples()}
    vz = zipfile.ZipFile(Z / "Visium-ST.zip")
    pos_names = {n.split("/")[-1].replace("_tissue_positions_list.csv", ""): n
                 for n in vz.namelist() if n.endswith("_tissue_positions_list.csv")}
    cz = zipfile.ZipFile(Z / "CODEX-MIF.zip")

    comp_rows, ep_rows, spot_frames, checks = [], [], [], {}
    for unit, member in sorted(pos_names.items()):
        rec = meta_by_label.get(norm(unit))
        if rec is None:
            checks.setdefault("no_metadata", []).append(unit)
            continue
        region = str(rec.region_id)
        pos = pd.read_csv(vz.open(member))
        pos = pos[pos["in_tissue"] == 1].reset_index(drop=True)
        xy = pos[["transformed coords x", "transformed coords y"]].to_numpy(float)
        cd, ct, ex = read_region(cz, region)
        cxy = cd[["X", "Y"]].to_numpy(float)
        hull = cxy[ConvexHull(cxy).vertices]
        inside = MPath(hull).contains_points(xy)
        n_in = int(inside.sum())
        if n_in < 20:
            comp_rows.append(dict(unit=unit, patient=rec.patient_id, state=rec.state,
                                  response=rec.response, treatment=rec.treatment,
                                  codex_region=region, n_spots=len(xy), n_inside=n_in,
                                  frac_inside=n_in / max(len(xy), 1), n_cells_fov=len(cxy),
                                  n_cells_covered=0, status="UNUSABLE"))
            for name, ctype, marker, kind in ENDPOINTS:
                ep_rows.append(dict(unit=unit, patient=rec.patient_id, endpoint=name,
                                    cell_type=ctype or "", n_cells_covered=0,
                                    min_cells_required=MIN_CELLS, verdict="NOT_TESTABLE",
                                    reason=f"only {n_in} spots inside the CODEX field"))
            continue

        spot_xy = xy[inside]
        d, _ = cKDTree(spot_xy).query(cxy)
        covered = d <= RADIUS_UM
        n_cov = int(covered.sum())

        codes = ct["CELL_TYPE"].map(TYPE_CODE).to_numpy()
        if np.isnan(codes).any():
            raise RuntimeError(f"unmapped cell type in {region}")
        codes = codes.astype(int)

        n_fov_type = np.bincount(codes, minlength=len(TYPES))
        n_cov_type = np.bincount(codes[covered], minlength=len(TYPES))
        f_fov = n_fov_type / max(n_fov_type.sum(), 1)
        f_cov = n_cov_type / max(n_cov_type.sum(), 1)
        tvd = 0.5 * float(np.abs(f_fov - f_cov).sum())

        comp = dict(unit=unit, patient=rec.patient_id, state=rec.state,
                    response=rec.response, treatment=rec.treatment, codex_region=region,
                    n_spots=len(xy), n_inside=n_in, frac_inside=n_in / len(xy),
                    n_cells_fov=len(cxy), n_cells_covered=n_cov,
                    frac_cells_covered=n_cov / len(cxy),
                    composition_tvd_fov_vs_covered=tvd,
                    status="OK")
        for t, i in TYPE_CODE.items():
            comp[f"n_{t}_fov"] = int(n_fov_type[i])
            comp[f"n_{t}_covered"] = int(n_cov_type[i])
            comp[f"f_{t}_fov"] = float(f_fov[i])
            comp[f"f_{t}_covered"] = float(f_cov[i])
        comp_rows.append(comp)

        # ---- per-unit endpoint testability (item by item) ----
        cov_types = ct["CELL_TYPE"].to_numpy()[covered]
        cov_ex = ex.to_numpy(np.float32)[covered]
        for name, ctype, marker, kind in ENDPOINTS:
            if ctype is None:
                if name == "metabolic_programme":
                    v, why = "NOT_TESTABLE", "no metabolic marker in the 51-protein panel"
                elif name == "hypoxia_state":
                    v, why = "NOT_TESTABLE", "no CA9/HIF1A/GLUT1 in the 51-protein panel"
                else:
                    v, why = "MARKER_ONLY", (
                        f"z-scored intensity for {marker} present in this field but no cell "
                        f"type is assigned; per-field intensity only, not a state fraction")
                ep_rows.append(dict(unit=unit, patient=rec.patient_id, endpoint=name,
                                    cell_type="", n_cells_covered=n_cov,
                                    min_cells_required=MIN_CELLS, verdict=v, reason=why))
                continue
            n = int((cov_types == ctype).sum())
            if n >= MIN_CELLS:
                v = "TESTABLE"
                why = f"{n} {ctype} cells inside the spot-covered field (>= {MIN_CELLS})"
            elif n > 0:
                v = "LIMITED"
                why = f"{n} {ctype} cells inside the spot-covered field (1-{MIN_CELLS - 1})"
            else:
                v = "NOT_TESTABLE"
                why = f"no {ctype} cells inside the spot-covered field"
            if v == "TESTABLE" and name == "cd8_exhaustion_state":
                cd8 = cov_types == ctype
                pd1pos = float((cov_ex[cd8, MARKERS.index("PD1")] > 1.0).mean())
                why += f"; PD1 z>1 in {pd1pos:.1%} of these CD8 cells"
            if v == "TESTABLE" and name == "treg_fraction":
                cd4 = cov_types == ctype
                foxp3 = float((cov_ex[cd4, MARKERS.index("FOXP3")] > 1.0).mean())
                why += f"; FOXP3 z>1 in {foxp3:.1%} of these CD4 cells"
            ep_rows.append(dict(unit=unit, patient=rec.patient_id, endpoint=name,
                                cell_type=ctype, n_cells_covered=n,
                                min_cells_required=MIN_CELLS, verdict=v, reason=why))

        # ---- spot-level protein neighbourhood features ----
        cov_codes = codes[covered]
        cov_xy = cxy[covered]
        tree_cov = cKDTree(cov_xy)
        neigh = tree_cov.query_ball_point(spot_xy, r=RADIUS_UM)
        n_types = len(TYPES)
        counts = np.zeros((n_in, n_types), dtype=np.int16)
        means = np.full((n_in, len(MARKERS)), np.nan, dtype=np.float32)
        for i, idx in enumerate(neigh):
            if not idx:
                continue
            idx = np.asarray(idx, dtype=int)
            counts[i] = np.bincount(cov_codes[idx], minlength=n_types)[:n_types]
            means[i] = cov_ex[idx].mean(axis=0)
        # type-conditional marker state: a plain neighbourhood mean is diluted by the ~27
        # neighbours, most of which are not the cell type of interest, so the usable
        # quantity is the mean z among neighbours OF that type (NaN when none).
        typez = {}
        for tname, mlist in CONDITIONAL.items():
            codes_t = [TYPE_CODE[t] for t in tname]
            for mk in mlist:
                j = MARKERS.index(mk)
                col = np.full(n_in, np.nan, dtype=np.float32)
                for i, idx in enumerate(neigh):
                    if not idx:
                        continue
                    idx = np.asarray(idx, dtype=int)
                    sel = idx[np.isin(cov_codes[idx], codes_t)]
                    if sel.size:
                        col[i] = cov_ex[sel, j].mean()
                typez[f"tz_{mk}_in_{'+'.join(tname)}"] = col

        df = pd.DataFrame({"unit": unit, "patient": rec.patient_id, "state": rec.state,
                           "response": rec.response, "treatment": rec.treatment,
                           "codex_region": region,
                           "barcode": pos.loc[inside, "barcode"].to_numpy(),
                           "array_row": pos.loc[inside, "array_row"].to_numpy(),
                           "array_col": pos.loc[inside, "array_col"].to_numpy(),
                           "x": spot_xy[:, 0], "y": spot_xy[:, 1],
                           "n_cells_100um": counts.sum(axis=1)})
        for t, i in TYPE_CODE.items():
            df[f"n_{t}_100um"] = counts[:, i]
        for j, m in enumerate(MARKERS):
            df[f"z_{m}_100um"] = means[:, j]
        for k, v in typez.items():
            df[k] = v
        spot_frames.append(df)

    comp_df = pd.DataFrame(comp_rows)
    ep_df = pd.DataFrame(ep_rows)
    spots = pd.concat(spot_frames, ignore_index=True) if spot_frames else pd.DataFrame()

    comp_df.to_csv(OUT / "P1A03_UNIT_COMPOSITION.tsv", sep="\t", index=False)
    ep_df.to_csv(OUT / "P1A03_ENDPOINT_TESTABILITY_BY_UNIT.tsv", sep="\t", index=False)
    if len(spots):
        spots.to_csv(OUT / "P1A03_SPOT_PROTEIN_FEATURES.tsv.gz", sep="\t",
                     index=False, compression="gzip")

    # ---- verification ----
    p1a02 = pd.read_csv(OUT / "P1A02_REGION_OVERLAP.tsv", sep="\t")
    j = comp_df.merge(p1a02[["unit", "n_spots", "n_inside", "codex_region"]], on="unit",
                      suffixes=("", "_p1a02"))
    checks["units_processed"] = int(len(comp_df))
    checks["spot_rows"] = int(len(spots))
    checks["inside_rows_match_p1a02"] = bool((j["n_inside"] == j["n_inside_p1a02"]).all()
                                             and (j["n_spots"] == j["n_spots_p1a02"]).all())
    checks["region_mapping_identical"] = bool((j["codex_region"] == j["codex_region_p1a02"]).all())
    ok = comp_df[comp_df.status == "OK"]
    checks["covered_le_fov_all"] = bool((ok["n_cells_covered"] <= ok["n_cells_fov"]).all())
    fcols = [f"f_{t}_covered" for t in TYPES]
    checks["covered_fractions_sum_to_one"] = bool(
        np.allclose(ok[fcols].sum(axis=1), 1.0, atol=1e-6))
    checks["endpoint_rows_expected"] = int(len(ep_df) == len(comp_df) * len(ENDPOINTS))
    checks["spot_rows_match_inside"] = int(len(spots)) == int(comp_df["n_inside"].sum())
    checks["verdict_counts"] = ep_df.verdict.value_counts().to_dict()
    checks["units_with_any_not_testable_endpoint"] = int(
        ep_df[ep_df.verdict == "NOT_TESTABLE"].unit.nunique())
    if len(spots):
        cost = [c for c in spots.columns if c.startswith("n_") and c.endswith("_100um")
                and c != "n_cells_100um"]
        checks["spot_type_counts_consistent"] = bool(
            np.allclose(spots[cost].sum(axis=1), spots["n_cells_100um"], atol=1e-9))
        checks["spot_rows_zero_cells"] = int((spots["n_cells_100um"] == 0).sum())
        checks["mean_neighbours_100um"] = float(spots["n_cells_100um"].mean())

    bias = {
        "run": "P1A-03",
        "bias_measure": "total variation distance between covered-subset and full-field cell-type fractions",
        "n_units": int(len(ok)),
        "tvd_median": float(ok.composition_tvd_fov_vs_covered.median()) if len(ok) else None,
        "tvd_max": float(ok.composition_tvd_fov_vs_covered.max()) if len(ok) else None,
        "tvd_gt_0.10_units": int((ok.composition_tvd_fov_vs_covered > 0.10).sum()) if len(ok) else 0,
        "endothelial_fraction_ratio_median": float(
            (ok["f_Endothelial cells_covered"] / ok["f_Endothelial cells_fov"]).median()) if len(ok) else None,
        "cd8_fraction_ratio_median": float(
            (ok["f_CD8 T cells_covered"] / ok["f_CD8 T cells_fov"]).median()) if len(ok) else None,
        "macrophage_fraction_ratio_median": float(
            (ok["f_Macrophages_covered"] / ok["f_Macrophages_fov"]).median()) if len(ok) else None,
        "interpretation_target": "ratio ~1 means the analysed overlap subset is compositionally representative of the full CODEX field",
    }
    (OUT / "P1A03_BIAS.json").write_text(json.dumps(bias, indent=1))
    (OUT / "P1A03_CHECK.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    print(json.dumps(bias, indent=1))
    print(comp_df[["unit", "patient", "n_inside", "n_cells_covered", "composition_tvd_fov_vs_covered"]].to_string(index=False))


if __name__ == "__main__":
    main()
