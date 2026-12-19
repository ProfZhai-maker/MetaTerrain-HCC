"""Functional smoke test for step 1 (nine channels, NMI, tiles, zones).

Synthetic 120-spot sections exercise the configuration, the merge keys and the
tile/zone aggregation.  No paper number is reproduced.

    python tests/smoke_test_step1.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"

PROGRAMS = {
    "glycolysis": "glycolysis",
    "gluconeogenesis": "gluconeogenesis_go",
    "pentose_phosphate": "pentose_phosphate",
    "tca_cycle": "tca_cycle",
    "fatty_acid_oxidation": "fatty_acid_degradation",
    "lipid_droplet": "lipid_droplet_go",
    "membrane_lipid_remodeling": "membrane_lipid_remodel_go",
    "glutamine_metabolism": "glutamine_glutamate",
    "glutathione_metabolism": "glutathione",
}


def build(root: Path) -> dict:
    rows = []
    for source in PROGRAMS.values():
        for i in range(1, 5):
            rows.append({"program": source, "gene": f"{source}_{i}"})
    genes = root / "gene_sets.tsv"
    pd.DataFrame(rows).to_csv(genes, sep="\t", index=False)

    rng = np.random.default_rng(3)
    spots, protein, marker = [], [], []
    for patient, state in ((70, "Pre"), (71, "Post")):
        section = f"cytassist_{patient}_{state.lower()}"
        for i in range(120):
            barcode = f"BC{i:03d}"
            spot = f"{section}@{barcode}"
            x = (i % 12) * 200.0
            y = (i // 12) * 200.0
            spots.append({"spot": spot, "patient": str(patient), "section": section,
                          "x_um": x, "y_um": y, "depth": float(rng.integers(500, 5000)),
                          **{p: float(rng.normal()) for p in PROGRAMS}})
            protein.append({
                "patient": patient, "state": state, "barcode": barcode,
                "n_cells_100um": 40, "n_Macrophages_100um": 12 + (i % 5),
                "n_Epithelium (INOS+)_100um": 10, "n_Epithelium (INOS-)_100um": 8,
            })
            marker.append({"spot": spot, **{g: float(rng.normal()) for g in
                                            ["CD68", "CD163", "CSF1R", "LYZ", "AIF1", "MRC1", "CD14"]}})
    pd.DataFrame(spots).to_csv(root / "spots.tsv", sep="\t", index=False)
    pd.DataFrame(protein).to_csv(root / "p1a03.tsv", sep="\t", index=False)
    pd.DataFrame(marker).to_csv(root / "marker.tsv", sep="\t", index=False)

    # legacy tile table: one row per 400-um tile, with the nine programme columns
    tiles = []
    for section in sorted({s["section"] for s in spots}):
        for ix in range(6):
            for iy in range(5):
                row = {"section": section, "ix": ix, "iy": iy, "D": float(rng.normal()),
                       "n": 7, "n_neigh": 4, "rule": "extended", "cohort": "Zenodo_19123188"}
                row.update({p: float(rng.normal()) for p in PROGRAMS})
                tiles.append(row)
    pd.DataFrame(tiles).to_parquet(root / "tiles.parquet")

    config = root / "paths.yaml"
    config.write_text(yaml.safe_dump({
        "work_dir": str(root / "work"),
        "inputs": {
            "gene_sets": str(genes),
            "visium_spots": str(root / "spots.tsv"),
            "p1a03_features": str(root / "p1a03.tsv"),
            "marker_spots": str(root / "marker.tsv"),
            "legacy_terrain_tiles": str(root / "tiles.parquet"),
        },
        "params": {"knn": 20},
    }), encoding="utf-8")
    return {"config": config, "work": root / "work"}


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="metaterrain-step1-") as tmp:
        root = Path(tmp)
        built = build(root)
        env = dict(os.environ, METATERRAIN_CONFIG=str(built["config"]))
        result = subprocess.run([sys.executable, str(SRC / "step1_metaterrain_v2_visium.py")],
                                cwd=str(SRC), env=env, capture_output=True, text=True)
        print(result.stdout[-1500:])
        if result.returncode != 0:
            print(result.stderr[-4000:], file=sys.stderr)
            return 1
        work = built["work"]
        spot = pd.read_parquet(work / "tables/spot_v2_metrics.parquet")
        tile = pd.read_parquet(work / "tables/tile_v2_metrics.parquet")
        bench = pd.read_csv(work / "tables/visium_v2_benchmark.tsv", sep="\t")
        assert len(spot) == 240, len(spot)
        assert {"NMI_LD_FAO", "MB", "E_perp", "S_slope"} <= set(spot.columns)
        assert len(tile) > 0 and {"NMI", "slope"} <= set(tile.columns)
        zones = pd.read_csv(work / "tables/visium_terrain_zones_codex.tsv", sep="\t")
        assert {"zone", "mac_nonepi"} <= set(zones.columns) and len(zones) > 0
        assert {"NMI", "E_perp", "slope"} <= set(bench.metric)
        assert (work / "tables/step1_zones_stats.json").exists()
        print("STEP1 SMOKE TEST PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
