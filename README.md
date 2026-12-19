# MetaTerrain HCC — analysis code

Code for the manuscript on spatial metabolic terrain reconstruction in
hepatocellular carcinoma: nine-pathway projection, the normalised metabolic
index (NMI), continuous digital-elevation reconstruction, composition–residual
unmixing (`Y = C + R`), cross-platform validation and clinical association.

This repository is **code only**. It contains no sequencing data, no clinical
data, no derived matrices, no caches and no figures. Every input is supplied by
the user through a configuration file.

## Contents

| Path | Purpose |
|---|---|
| `src/mtconfig.py` | Configuration loader and Xenium manifest reader |
| `src/p1a02_region_overlap.py` | Visium/CODEX registration audit |
| `src/p1a03_crossmodal_object.py` | Spot-level CODEX neighbourhood features |
| `src/step1_metaterrain_v2_visium.py` | Nine channels, brightness, orthogonal residual, NMI, slope, zones |
| `src/step2_scrna_subclusters_endmembers.py` | Macrophage and hepatocyte subclusters, endmember scores |
| `src/step3_clinical_landing.py` | Patient-level Cox scan with BCLC adjustment |
| `src/step4_xenium_spatial_unmixing.py` | Continuous terrain and `Y = C + R` on private Xenium sections |
| `src/step6_gse332850_unmixing.py` | Cross-platform classifier and GSE332850 unmixing |
| `src/step7_signatures_mif_clinical.py` | Subcluster signatures, in-silico antibody ranking, clinical endpoints |
| `src/step9_p0_math_audit_and_moran.py` | Variance identity, composition R², residual Moran's I, leave-one-out predictability |
| `src/step10_p1_terrain_mac_c3_bridge.py` | Visium partial association and Xenium bridge to mac_c3 |
| `src/step11_p2_clinical_remark_and_export.py` | REMARK survival audit, ROC, cut-point sensitivity |
| `src/step12_tcga_validation.py` | TCGA-LIHC validation through cBioPortal, with a local cache |
| `src/step13_master_publication_figures.py` | Four-panel preview figures |
| `src/step14_export_real_plot_cache.py` | Gridded arrays and rendering tables |
| `src/render_fig5_14panel_hermes.py` | Fig. 5, 14 panels |
| `src/render_supp_atlas_S1_to_S7.py` | Supplementary Figs. 1–7 |
| `src/a1_paired_st_sm.py`, `src/a1_fix_qvalues.py`, `src/make_figS8.py` | Supplementary Fig. 8 (paired Visium + MALDI-MSI) |
| `src/a2_pancancer_benchmark.py`, `src/a2_orth_benchmark.py`, `src/make_figS9_v2.py` | Supplementary Fig. 9 (cross-cancer Xenium) |
| `tests/smoke_test.py` | Functional test on synthetic data (step 4) |
| `tests/smoke_test_step1.py` | Functional test on synthetic data (step 1) |
| `tests/test_audit_release.py` | Test for the release audit tool |
| `tools/audit_release.py` | Recompute the four data-consistency checks and the table inventory |
| `REPRODUCE.md` | Figure-by-figure reproduction guide, including gaps |
| `DATA_DICTIONARY.md` | Required inputs, columns and privacy classes |
| `THIRD_PARTY.md` | Dependency licences, data terms and rights to confirm |

## Requirements

Tested with CPython 3.14.9 on macOS. Install the pinned environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

`igraph` and `leidenalg` are copyleft runtime dependencies of scanpy; review
their terms before redistributing an environment. Arial is requested by the
plotting code but is not distributed; matplotlib falls back to DejaVu Sans when
it is absent.

## Configuration

```bash
cp config/paths.example.yaml config/paths.yaml
# edit every entry in config/paths.yaml
export METATERRAIN_CONFIG=config/paths.yaml
```

All paths are resolved relative to `config/paths.yaml` unless absolute. The
private-section manifest is described in `DATA_DICTIONARY.md`; the code reads
section keys and labels from it and contains no section number or clinical
covariate.

## Run order

```bash
python src/p1a02_region_overlap.py
python src/p1a03_crossmodal_object.py
python src/step1_metaterrain_v2_visium.py
python src/step2_scrna_subclusters_endmembers.py
python src/step3_clinical_landing.py
python src/step4_xenium_spatial_unmixing.py
python src/step6_gse332850_unmixing.py
python src/step7_signatures_mif_clinical.py
python src/step9_p0_math_audit_and_moran.py
python src/step10_p1_terrain_mac_c3_bridge.py
python src/step11_p2_clinical_remark_and_export.py
METATERRAIN_ALLOW_NETWORK=1 python src/step12_tcga_validation.py
python src/step13_master_publication_figures.py
METATERRAIN_ALLOW_PATIENT_LEVEL=1 python src/step14_export_real_plot_cache.py all
python src/render_fig5_14panel_hermes.py
python src/render_supp_atlas_S1_to_S7.py
python src/a1_paired_st_sm.py
python src/a1_fix_qvalues.py
python src/make_figS8.py
python src/a2_pancancer_benchmark.py
python src/a2_orth_benchmark.py
python src/make_figS9_v2.py
```

`step12` needs network access on its first run and uses the local cache
afterwards. `step14 all` includes the clinical stage, which writes a
per-patient table and therefore requires
`METATERRAIN_ALLOW_PATIENT_LEVEL=1`; run `step14 visium`, `step14 xenium`,
`step14 gse`, `step14 scrna` and `step14 manifest` separately if you do not
need it. That table is restricted data and must remain on the analysis machine.

## Test

```bash
python tests/smoke_test.py
python tests/smoke_test_step1.py
python tests/test_audit_release.py
python tools/audit_release.py --work work
```

`smoke_test.py` builds two synthetic 300-cell sections in a temporary
directory, runs `step4` end to end and checks the `Y = C + R` variance identity,
the output schema and the absence of clinical columns. `smoke_test_step1.py`
builds two 120-spot sections with the nine programme columns and runs `step1`
through tiling and zone assignment. `test_audit_release.py` exercises the audit
tool on a synthetic work directory. None of the tests reproduces a paper number.

`tools/audit_release.py` reads an existing `work/` tree and prints the four
consistency checks (Fig. 2n, Fig. 4m, S5/S6, Fig. 2a) plus the presence of the
38 tables needed by the main-figure panels. It writes nothing.

## Reproduction status

| Scope | Status |
|---|---|
| Statistical tables and gridded arrays | Reproducible from the configured inputs |
| Data-consistency audit (Fig. 2n, Fig. 4m, S5/S6, Fig. 2a) | 4/4 resolved; see `REPRODUCE.md` |
| Fig. 5 and Supplementary Figs. 1–9 | Renderers are included |
| Main Figs. 1–4, 6, 7 composites | Statistical panels are reproducible; final assembly is not in this repository |
| Visium input | `spots.tsv` missing; exact rebuild not confirmed (expected SHA-256 recorded); `visium_all.h5ad` public path unresolved |
| mIF images (Fig. 7g–l) | Not performed; no data and no code |

See `REPRODUCE.md` for the per-figure breakdown and for the exact table
versions behind Fig. 2n, Fig. 4m and Supplementary Figs. 5–6.

## Data protection

* Private sequencing data, clinical workbooks and every patient-level
  derivative stay outside this repository and outside version control.
* Outputs under `work/` are excluded by `.gitignore`; that exclusion is a
  safety net, not a permission to share them.
* `work/plot_cache/clinical/` contains one row per patient. Treat it as
  restricted data.
* No credential, token or private absolute path is stored in the code.

## Licence

No licence has been applied to this code. No copyright has been assigned. The
rights holders and the licences of the data and gene-set collections must be
confirmed before any release; see `THIRD_PARTY.md`. Do not add a permissive
licence on behalf of a rights holder who has not agreed.
