"""Functional smoke test for the exported pipeline.

The test builds a tiny synthetic data set (two sections, 300 cells each) and
runs ``step4_xenium_spatial_unmixing.py`` end to end in a temporary directory.
It checks the configuration loader, the manifest handling, the Y = C + R
identity and the output schema.  It does NOT reproduce any paper number and
it never writes inside the repository.

Run from the repository root:

    python tests/smoke_test.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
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
CELL_TYPES = ["Epithelial", "Macrophages", "T_cell", "Stromal"]


def build_inputs(root: Path) -> tuple[Path, Path]:
    genes = [f"{program}_{i}" for program in PROGRAMS.values() for i in range(1, 5)]
    rows = []
    for program, source in PROGRAMS.items():
        for i in range(1, 5):
            rows.append({"program": source, "gene": f"{source}_{i}"})
    gene_sets = root / "gene_sets.tsv"
    pd.DataFrame(rows).to_csv(gene_sets, sep="\t", index=False)

    rng = np.random.default_rng(7)
    records = []
    for key, label in ((101, "S1"), (102, "S2")):
        n = 300
        xy = rng.uniform(0, 2000, size=(n, 2))
        # cell types in spatially ordered stripes so that composition varies
        ct = np.array([CELL_TYPES[min(int(x // 500), 3)] for x in xy[:, 0]])
        counts = rng.poisson(3, size=(n, len(genes))).astype(np.float32)
        # make the lipid-droplet block higher in the macrophage stripe
        ld_idx = [genes.index(f"lipid_droplet_go_{i}") for i in range(1, 5)]
        counts[ct == "Macrophages"][:, ld_idx] += 6
        obs = pd.DataFrame({"major_cell_type": ct}, index=[f"c{i}" for i in range(n)])
        A = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=genes))
        A.obsm["spatial"] = xy
        path = root / f"section_{key}.h5ad"
        A.write_h5ad(path)
        records.append({"sample_key": key, "display_label": label, "h5ad": path.name, "group": "synthetic"})

    manifest = root / "xenium_manifest.tsv"
    pd.DataFrame(records).to_csv(manifest, sep="\t", index=False)
    return gene_sets, manifest


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="metaterrain-smoke-") as tmp:
        root = Path(tmp)
        gene_sets, manifest = build_inputs(root)
        work = root / "work"
        config = root / "paths.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "work_dir": str(work),
                    "inputs": {"gene_sets": str(gene_sets), "xenium_manifest": str(manifest)},
                    "params": {"knn": 20},
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, METATERRAIN_CONFIG=str(config))
        result = subprocess.run(
            [sys.executable, str(SRC / "step4_xenium_spatial_unmixing.py")],
            cwd=str(SRC), env=env, capture_output=True, text=True,
        )
        print(result.stdout[-2000:])
        if result.returncode != 0:
            print(result.stderr[-4000:], file=sys.stderr)
            return 1

        table = pd.read_csv(work / "tables/xenium4_unmixing_and_2v2.tsv", sep="\t")
        assert len(table) == 2, table.shape
        assert {"sample", "label", "varY_LD_minus_FAO", "varC_LD_minus_FAO", "varR_LD_minus_FAO",
                "covCR_LD_minus_FAO"} <= set(table.columns)
        err = (table.varY_LD_minus_FAO
               - (table.varC_LD_minus_FAO + table.varR_LD_minus_FAO + 2 * table.covCR_LD_minus_FAO)).abs()
        # Var(Y) = Var(C) + Var(R) + 2Cov(C,R), up to float32 accumulation error.
        assert float(err.max()) < 1e-5, err.tolist()
        assert set(table.label) == {"S1", "S2"}
        manifest_out = pd.read_csv(work / "tables/xenium4_manifest.tsv", sep="\t")
        assert list(manifest_out.label) == ["S1", "S2"]
        assert "age" not in table.columns and "rfs" not in table.columns
        print("SMOKE TEST PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
