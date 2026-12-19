"""P1A-02: registration using the coordinates the data providers already registered.

The Zenodo record states that `transformed coords x/y` in the Visium position files are
co-registered with the CODEX cell centroid coordinates. So NO transform is fitted here: the
transformed coordinates are used as-is, and the only question asked is how much of a Visium
section actually falls inside its CODEX field of view.

Per Visium unit x matched CODEX region:
  * spots inside the CODEX cell convex hull (and inside its bbox),
  * fraction of the section's tissue spots covered,
  * CODEX cells within the spot-covered area (inverse coverage), via a KD-tree on spot positions,
  * a verdict RELIABLE / LIMITED / UNUSABLE driven by pre-declared thresholds, independent of
    any biological endpoint.

Thresholds were fixed before looking at the results:
  RELIABLE : >= 200 spots inside AND >= 5 % of section spots inside
  LIMITED  : >= 20 spots inside (but below the RELIABLE bar)
  UNUSABLE : < 20 spots inside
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

meta = pd.read_csv(Z / "metadata.csv")
z = zipfile.ZipFile(Z / "Visium-ST.zip")
pos_names = {n.split("/")[-1].replace("_tissue_positions_list.csv", ""): n
             for n in z.namelist() if n.endswith("_tissue_positions_list.csv")}
cz = zipfile.ZipFile(Z / "CODEX-MIF.zip")
codex_cells = {}
for n in cz.namelist():
    m = re.match(r"CODEX-MIF/raw_data/(.+?)\.cell_data\.csv$", n)
    if m:
        codex_cells[m.group(1)] = n


def norm(s):
    return str(s).lstrip("0")


meta_by_label = {norm(r.region_label): r for r in meta.itertuples()}
rows = []
for unit, member in sorted(pos_names.items()):
    lab = norm(unit)
    rec = meta_by_label.get(lab)
    if rec is None:
        rows.append(dict(unit=unit, codex_region="", n_spots=0, n_inside=0, frac_inside=np.nan,
                         n_cells=0, cells_covered=np.nan, verdict="NO_METADATA"))
        continue
    pos = pd.read_csv(z.open(member))
    pos = pos[pos["in_tissue"] == 1] if "in_tissue" in pos.columns else pos
    xy = pos[["transformed coords x", "transformed coords y"]].to_numpy(float)
    region = str(rec.region_id)
    if region not in codex_cells:
        rows.append(dict(unit=unit, codex_region=region, n_spots=len(xy), n_inside=0, frac_inside=0.0,
                         n_cells=0, cells_covered=np.nan, verdict="NO_CODEX"))
        continue
    cd = pd.read_csv(cz.open(codex_cells[region]))
    cxy = cd[["X", "Y"]].to_numpy(float)
    try:
        hull = cxy[ConvexHull(cxy).vertices]
        inside = MPath(hull).contains_points(xy)
    except Exception:
        lo, hi = cxy.min(0), cxy.max(0)
        inside = np.all((xy >= lo) & (xy <= hi), axis=1)
    n_in = int(inside.sum())
    frac = n_in / max(len(xy), 1)
    if n_in >= 20:
        d, _ = cKDTree(xy[inside]).query(cxy)
        covered = float((d <= 100.0).mean())  # a spot covers ~55 um; 100 um is a generous reach
    else:
        covered = np.nan
    if n_in >= 200 and frac >= 0.05:
        verdict = "RELIABLE"
    elif n_in >= 20:
        verdict = "LIMITED"
    else:
        verdict = "UNUSABLE"
    rows.append(dict(unit=unit, codex_region=region, n_spots=len(xy), n_inside=n_in, frac_inside=frac,
                     n_cells=len(cxy), cells_covered=covered, verdict=verdict))

df = pd.DataFrame(rows)
df.to_csv(OUT / "P1A02_REGION_OVERLAP.tsv", sep="\t", index=False)
print(df.round(3).to_string(index=False))
summary = {"run": "P1A-02",
           "method": ("transformed coords used as provided by the data record (no transform fitted); "
                      "containment measured against the CODEX cell convex hull"),
           "thresholds": {"RELIABLE": ">=200 spots and >=5% of section spots",
                          "LIMITED": ">=20 spots", "UNUSABLE": "<20 spots"},
           "n_units": int(len(df)),
           "verdicts": df.verdict.value_counts().to_dict(),
           "median_frac_inside_reliable": float(df[df.verdict == "RELIABLE"].frac_inside.median()) if (df.verdict == "RELIABLE").any() else None,
           "note": "no biological endpoint was used to define or tune the overlap"}
(OUT / "P1A02_REGION_OVERLAP.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
