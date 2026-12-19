"""Independent test for tools/audit_release.py.

Builds a tiny synthetic work directory and checks that the four consistency
blocks return the expected values.  Uses no project data.

    python tests/test_audit_release.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "audit_release.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("audit_release", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(root: Path) -> Path:
    work = root / "work"
    (work / "tables_r3").mkdir(parents=True)
    (work / "tables_r2").mkdir(parents=True)
    (work / "plot_cache/gse332850_grids").mkdir(parents=True)
    (work / "plot_cache/xenium4_grids").mkdir(parents=True)

    rows = []
    for sample, varR, r2 in (("xenium_1", 0.70, 0.30), ("xenium_2", 0.80, 0.20)):
        rows.append({"sample": sample, "metric": "NMI", "varY": 1.0, "varC": 0.10,
                     "varR": varR, "covCR": 0.05, "varR_frac": varR, "r2_comp": r2})
    for sample, varR, r2 in (("C001-pre", 0.77, 0.25), ("C002-pre", 0.78, 0.24)):
        rows.append({"sample": sample, "metric": "NMI", "varY": 1.0, "varC": 0.10,
                     "varR": varR, "covCR": 0.05, "varR_frac": varR, "r2_comp": r2})
    for metric, varR, r2, vc in (("DIFF", 0.52, 0.51, 0.27), ("NMI", 0.77, 0.25, 0.11)):
        rows.append({"sample": "xenium_1", "metric": metric, "varY": 1.0, "varC": vc,
                     "varR": varR, "covCR": (1 - varR - vc) / 2, "varR_frac": varR, "r2_comp": r2})
    pd.DataFrame(rows).to_csv(work / "tables_r3/p0_unmixing_dual_metrics.tsv", sep="\t", index=False)

    for name, varR, r2 in (("a", 0.76, 0.25), ("b", 0.78, 0.26)):
        (work / f"plot_cache/gse332850_grids/{name}_meta.json").write_text(
            json.dumps({"sample": name, "varR_frac": varR, "r2_comp": r2}), encoding="utf-8")

    pd.DataFrame({
        "sample": ["C001-pre", "C002-pre"],
        "varR_frac_LD_minus_FAO": [0.80, 0.70],
    }).to_csv(work / "tables_r2/gse332850_unmixing_per_sample.tsv", sep="\t", index=False)

    ann = []
    for sample, mac, hep in (("C001-pre", 40, 100), ("C002-pre", 10, 100), ("C003-pre", 40, 100)):
        for _ in range(mac):
            ann.append({"sample": sample, "major": "macrophage"})
        for _ in range(hep):
            ann.append({"sample": sample, "major": "hepatocyte"})
    pd.DataFrame(ann).to_parquet(work / "tables_r2/gse332850_cell_annotation.parquet")

    cells = pd.DataFrame({
        "cell_type": ["Epithelial", "Macrophages", "Low_quality"],
        "LD": [1.0, 2.0, 3.0],
        "FAO": [1.0, 1.0, 1.0],
    })
    cells.to_parquet(work / "plot_cache/xenium4_grids/1_cells_real.parquet")
    return work


def main() -> int:
    tool = load_tool()
    with tempfile.TemporaryDirectory(prefix="mt-audit-") as tmp:
        work = build(Path(tmp))
        report = tool.audit(work)
        assert report["fig2n"]["cell_level"]["private_n"] == 2
        assert report["fig2n"]["cell_level"]["external_n"] == 2
        assert report["fig2n"]["grid_cache"]["n"] == 2
        assert report["fig2n"]["step6_table"]["n"] == 2
        assert report["fig4m"]["total_cells"] == 3
        assert report["fig4m"]["excluding_low_quality"] == 2
        assert report["fig4m"]["types_excluding_low_quality"] == 2
        assert report["s5s6"]["excluded"][0]["sample"] == "C003-pre"
        assert report["s5s6"]["excluded"][0]["macrophages"] == 40
        assert abs(report["fig2a"]["DIFF"]["r2_comp_pct"] - 51.0) < 1e-9
        assert report["sources"]["tables_r3/p0_unmixing_dual_metrics.tsv"] == "OK"
        assert report["sources"]["tables/spot_v2_metrics.parquet"] == "MISSING"

        result = subprocess.run(
            [sys.executable, str(TOOL), "--work", str(work), "--json"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        parsed = json.loads(result.stdout)
        assert parsed["fig4m"]["total_cells"] == 3

        empty = subprocess.run(
            [sys.executable, str(TOOL), "--work", str(Path(tmp) / "absent")],
            capture_output=True, text=True,
        )
        assert empty.returncode == 0, empty.stderr
        assert "MISSING" in empty.stdout
        print("AUDIT TOOL TEST PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
