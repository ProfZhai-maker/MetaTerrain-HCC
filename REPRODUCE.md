# REPRODUCE.md — figure-by-figure reproduction guide

This guide describes how each figure of the MetaTerrain HCC manuscript can be
rebuilt from the code in this repository. It follows the current figure
legends (seven main figures and nine supplementary figures). It records both
steps separately for every figure:

* **Step A — raw data to statistics**: which script reads which inputs and
  writes which tables.
* **Step B — statistics to figure**: which script turns those tables into the
  panel or composite, or why that step cannot be run from this repository.

Nothing here claims that a figure was regenerated during the export. The
"Verification status" section at the end lists exactly what was executed.

---

## 0. Before you start

```bash
export METATERRAIN_CONFIG=config/paths.yaml
```

Every command below assumes this environment variable and the repository root
as the working directory. `work/` is the directory named by `work_dir` in the
configuration file; it receives all tables, caches and figures.

The two upstream scripts write into `work/p1a/`. If you regenerate the CODEX
features rather than using an existing table, point `inputs.p1a03_features` at
`work/p1a/P1A03_SPOT_PROTEIN_FEATURES.tsv.gz` before running steps 1, 10, 14
or A2.

Reading order of the pipeline:

```bash
python src/p1a02_region_overlap.py          # CODEX/Visium registration audit
python src/p1a03_crossmodal_object.py       # spot-level CODEX features
python src/step1_metaterrain_v2_visium.py   # nine channels, NMI, DEM, zones
python src/step2_scrna_subclusters_endmembers.py
python src/step3_clinical_landing.py
python src/step4_xenium_spatial_unmixing.py
python src/step6_gse332850_unmixing.py
python src/step7_signatures_mif_clinical.py
python src/step9_p0_math_audit_and_moran.py
python src/step10_p1_terrain_mac_c3_bridge.py
python src/step11_p2_clinical_remark_and_export.py
python src/step12_tcga_validation.py
python src/step13_master_publication_figures.py      # optional preview set
METATERRAIN_ALLOW_PATIENT_LEVEL=1 python src/step14_export_real_plot_cache.py all
python src/render_fig5_14panel_hermes.py             # Fig. 5 composite
python src/render_supp_atlas_S1_to_S7.py             # Supplementary Figs. 1–7
python src/a1_paired_st_sm.py                        # Supplementary Fig. 8
python src/a1_fix_qvalues.py
python src/make_figS8.py
python src/a2_pancancer_benchmark.py                 # Supplementary Fig. 9
python src/a2_orth_benchmark.py
python src/make_figS9_v2.py
```

`step12` refuses to touch the network unless `METATERRAIN_ALLOW_NETWORK=1` is
set. `step14 clinical` refuses to write the per-patient table unless
`METATERRAIN_ALLOW_PATIENT_LEVEL=1` is set.

### Status labels used below

| Label | Meaning |
|---|---|
| **FULL** | An in-tree renderer covers the whole composite. It was **not executed** during this export (see Verification status). |
| **PARTIAL** | Every statistical panel is reproducible, but the composite layout is not in the repository. |
| **GAP** | The source needed for Step B is absent. |
| **NOT PERFORMED** | No data and no code exist for the panel; it must remain a placeholder. |

### Data-consistency audit (Phase 2)

Four printed values were traced back to tables and to the manuscript Methods.
All four are now resolved; none was changed in the manuscript or in any result
table.

| Item | Verdict | Evidence |
|---|---|---|
| Fig. 2n NMI variance | **RESOLVED** | The printed 72.9 / 28.5 % and 77.7 / 25.4 % are the medians of `tables_r3/p0_unmixing_dual_metrics.tsv` (4 private + 17 external rows). The 77.3 / 25.2 % pair belongs to the 60 µm grid cache used by Supplementary Fig. 6. |
| Fig. 4m cell count | **RESOLVED (rounding)** | `*_cells_real.parquet` has 146,880 cells in 13 classes; excluding `Low_quality` leaves 142,859 cells in 12 classes, which the legend rounds to 143,000. The panel script itself is missing. |
| S5/S6 15 vs 17 sections | **RESOLVED** | The galleries use all 17 annotated sections. The 15-row table drops `C003-Non_PR` and `C003-pre` because each has fewer than 30 macrophages (17 and 16). |
| Fig. 2a R²_comp vs Var(C)/Var(Y) | **RESOLVED** | The "C" inset is `R²_comp`, exactly as defined in the Methods. DIFF: 51.203 % vs Var(C)/Var(Y) 26.938 %; NMI: 25.381 % vs 11.378 %. The label is shorthand, not an error. |

The numbers can be recomputed without opening any data file other than the
generated tables:

```bash
python tools/audit_release.py --work work
```

### Reproduction categories

| Category | Meaning | Scripts / figures |
|---|---|---|
| **A. Directly runnable** | Code and inputs are local; no network, no restricted data | `tests/smoke_test.py`, `tests/smoke_test_step1.py`, `tests/test_audit_release.py`, `tools/audit_release.py` on generated tables |
| **B. Requires an external public download** | Public archive must be obtained by the user | `step6` (GSE332850), `step12` (TCGA/cBioPortal), `step1`/`step10`/`step14` (Zenodo Visium), `a1_*` (SpatialMETA), `a2_*` (SpatialFusion) |
| **C. Requires internal authorisation** | Private cohort data; not redistributable | `step2`, `step3`, `step4`, `step7`, `step9`, `step10`, `step11`, `step14 clinical`, `render_fig5_14panel_hermes.py` |
| **D. Not fully reproducible** | Source or input missing | Fig. 1–4, 6, 7 composites; `spots.tsv`; Fig. 7g–l (not performed) |

Category C does not mean "cannot be run"; it means the run requires the
private data and must occur on an authorised machine. Category D is detailed in
the figure inventory below.

### Figure source inventory (Phase 2)

The search covered `20_MetaTerrain_v2`, `11_figures`, `10_manuscript` and
`99_export_bundle` for `save_pub`, `14panel`, `figures_publication`, `Fig1_` …
`Fig7_`, and for the string `Figure Factory`. **No in-tree script produces the
final a–n composites of Fig. 1–4, 6 or 7.** The scripts that do exist are:

| Figure | Category | In-tree script | Output | Coverage | Missing panels | Data dependencies for the missing panels |
|---|---|---|---|---|---|---|
| Fig. 1 | B + D | `step13` `fig1()` | `work/figures_final/Fig1_MetaTerrain_Concept_and_DeCollinearity.{png,pdf}` | 4-panel preview: channel bubble, one terrain, metric–endpoint bubble, paired zones | a schematic; c PCA; d 400 µm vs continuous; e–h paired Visium/CODEX and pre/post maps; i zone fractions; n coupling with CI | `plot_cache/tables/visium_pca_scree.tsv`; `visium_grids/*_grid_raw400.npy`, `_grid_nmi.npy`, `_grid_codex_epi.npy`, `_grid_codex_mac.npy`; `visium_48sec_zone_props.tsv`; `visium_codex_16sec_corrs.tsv` |
| Fig. 2 | B + C + D | `step13` `fig2()` | `work/figures_final/Fig2_Spatial_Unmixing_21Samples_and_Moran_Proof.{png,pdf}` | 4-panel preview: residual share, composition R², Moran, LOO | a schematic; b–c classifier; f patient paired; g identity; j–n GSE maps/rings/cross-platform | `p0_unmixing_dual_metrics.tsv`; `endmember_classifier_cv.tsv`; `endmember_cv_confusion_matrix.tsv`; `gse332850_grids/*`; `gse332850_grid_meta.tsv`; `gse332850_distance_gradients.tsv` |
| Fig. 3 | C + D | `step13` `fig3()` | `work/figures_final/Fig3_Private_Xenium4_Topography_and_Exploded_Unmixing.{png,pdf}` | preview: four terrain maps, residual share, slope decomposition, text | b ROI; d 3D; e–f six-channel; g–h transects; j–n pathway/ring/zone/bridge | `xenium4_grids/*_cells_real.parquet`, `_meta.json`, `_LD/_FAO/_C_nmi/_R_nmi.npy`, `_transect_AA.tsv`; `xenium4_unmixing_and_2v2.tsv`; `xenium4_distance_gradients.tsv`; `p1_xenium_mac_c3_loo_bridge.tsv` |
| Fig. 4 | C + D | none for the current figure | — | — | a–n (UMAP, composition, MVI/BCLC, hepatocyte subclusters, gene maps, dot plot, DEGs, correlations, LD/FAO, scatter) | `scrna/umap_global_80k.parquet`, `umap_hep_78k.parquet`, `umap_mac_68k.parquet`; `scrna_79pt_major_props.tsv`; `scrna_hep8_dotplot.tsv`; `signatures_top30_all.tsv`; `mac_subcluster_immune_corr.tsv`; `clinical/private_79_plotdata.tsv` |
| Fig. 5 | C | `render_fig5_14panel_hermes.py` | `work/figures_main/Fig5_MetaTerrain_14panel_hermes.{png,pdf}` | full a–n | none | `plot_cache` (including the local patient table) |
| Fig. 6 | C + D | `step11` previews | `work/figures_r3/FigR3_1…`, `FigR3_2…` | ROC, TTR/OS KM, forest, composition/Moran/bridge | a heatmap; b–c raincloud; e calibration; f–g stage/aetiology; j cut-point audit; l cutpoint-free HR; m risk matrix; n multivariable Cox | `clinical/private_79_plotdata.tsv`; `p2_mvi_roc_delong_logistic.tsv`; `p2_survival_remark_full.tsv`; `p1_*` |
| Fig. 7 | B + D | none | — | TCGA tables only (`step12`) | b–f TCGA KM/forest; m meta-analysis; g–l not performed | `tables_final/tcga_lihc_survival_summary.tsv`; `tcga_lihc_km_curves_data.tsv`; mIF: no data |

Two consequences follow. First, the missing piece for Fig. 1–4 and 6 is the
**composite layout script**, not the data: all 38 tables and caches listed by
`tools/audit_release.py` are present in the reviewed project. Second, the
a–n panel counts in the legend are newer than the PNG/PDF composites stored in
`figures_publication_v2` (those files have 6–7 panels), so neither the
composites nor the previews should be presented as the submitted a–n layout
without checking the journal files. The project records show that the a–n
composites were assembled outside the project tree; that out-of-tree code is
not part of this repository and was not reconstructed here.

### Visium input: public acquisition and reproduction conditions

`inputs.visium_spots` (`spots.tsv`) is the only input that is missing from the
reviewed tree. Its public upstream is **Zenodo DOI 10.5281/zenodo.19123188**
(`https://doi.org/10.5281/zenodo.19123188`; HCC neoadjuvant immunotherapy
spatial cohort). The record's local copy contains:

| File | SHA-256 (from the record's `SHA256SUMS.txt`) |
|---|---|
| `metadata.csv` (48 CODEX regions, 13 patient IDs) | `9e87b7c374db5b06de3bc22e2a1c295232cf61e964c2b0548cf1c9fc3121b882` |
| `Visium-ST.zip` (per-section `*_tissue_positions_list.csv`) | `bd8c5f84ca183c431054b9f7bdd387e37af99b3a193a4a275961755aaf6567f3` |
| `CODEX-MIF.zip` (48 CODEX regions, cell-level) | `afd294100a878f51ecac6f7e79be3a191f8a44cd7440f049dbcae1bc134c8373` |

The expression object `visium_all.h5ad` (4,904,340,797 bytes; 104,418 spots ×
18,085 genes; `obsm["spatial"]`; `obs` fields `array_row`, `array_col`,
`sample_id`, `patient_id`, `tissue_type`, `treatment`, `Response`) is present
locally. The depositor's `plottings.ipynb` **reads** it; it does not build it,
and it is not inside `Visium-ST.zip` or `CODEX-MIF.zip`. The project manifest
records it as "bundle-internal". Its public file listing could not be checked
offline. **UNRESOLVED:** confirm whether the record exposes `visium_all.h5ad`
or the per-section matrices needed to rebuild it.

`spots.tsv` is expected to contain `patient`, `section`, `spot` (`section@barcode`),
`x_um`, `y_um`, `depth`, and the nine programme columns
(`glycolysis`, `gluconeogenesis`, `pentose_phosphate`, `tca_cycle`,
`fatty_acid_oxidation`, `lipid_droplet`, `membrane_lipid_remodeling`,
`glutamine_metabolism`, `glutathione_metabolism`). Its expected SHA-256 is
`4c0845f44b166851cbe8be5a023ccf4681970516154ff5a0e4177438957df759`
(recorded in the v5.x/v6.2R scripts). No builder exists in the project.

Reproduction conditions, if the file is rebuilt:

1. `spot` keys must be unique; `section` must map to one `patient`; no missing
   values; `depth > 0`.
2. `x_um`/`y_um` must equal the P1A03 features' `x`/`y` per `(section, spot)`
   within `1e-5` (this was the original integrity check).
3. The nine program columns must be the same scored quantities used by
   `step1`. The scoring rule is not in the repository, so a rebuild is only
   equivalent if the SHA-256 above matches.
4. `P1A03_SPOT_PROTEIN_FEATURES.tsv.gz` is present and matches
   `e150d13ea153675059d16534f34830314d9c89943a1dfd07f85ed347615b4b71`.

Until conditions 1–4 hold, the Visium branch is **not fully reproducible**;
the rest of the pipeline (Xenium, GSE332850, TCGA) does not depend on this
file.

### Numbering used by this guide

The current legends describe **seven** main figures and **nine**
supplementary figures. The request that commissioned this export referred to
"Fig. 1–8" and "Supplementary Figs. 1–7". There is no eighth main figure in the
current legend. The two additions that post-date the original supplementary
set are Supplementary Fig. 8 (paired Visium + MALDI-MSI) and Supplementary
Fig. 9 (cross-cancer Xenium). They are documented here under their current
numbers. The mapping is:

| Referenced as | Documented here |
|---|---|
| Fig. 1–7 | Fig. 1–7 |
| Fig. 8 | no such main figure; the late additions are Supplementary Figs. 8–9 |
| Supplementary Figs. 1–7 | Supplementary Figs. 1–7 (unchanged) |
| "AFADESI-MSI" | the archive is **MALDI-MSI** (SpatialMETA, Zenodo 14986870). No AFADESI dataset or AFADESI code exists in the project, and none was invented here. |

### How the code set was selected

The entry points were chosen from the run records and dependency graph, not
from file modification dates:

* `20_MetaTerrain_v2/report/00_BATTLE_REPORT.md`,
  `00_ROUND2_REPORT.md`, `00_ROUND3_REPORT.md` and
  `00_FINAL_TCGA_AND_FIGURES_REPORT.md` define the final step order and the
  five main figures of the second-generation pipeline.
* `A1_TRUTH_BRIEF.md` and `A2_TRUTH_BRIEF.md` define the two post-legend
  additions.
* The dependency graph is explicit: `step9` reads the outputs of `step4` and
  `step6`; `step10` reads `step7` and `step1`; `step11` reads `step9` and
  `step10`; `step14` reads almost every table. Earlier figure iterations
  (`step5`, `step8`) are superseded and are not included.
* From `08_immunometabolic_analysis`, only the two registration and
  cross-modal producers (`p1a02`, `p1a03`) are upstream of the figures. The
  exploratory arms (P1B–P4F, S6, S7) and the reliability-model series are not
  inputs to any panel in the current manuscript and are not included; adding
  them would ship analysis that the paper does not report.

**Checked for the separately downloaded 14-panel scripts.** No
`Fig1_MetaTerrain_14panel_v2.py` or `Fig2_MetaTerrain_14panel_v2.py` exists in
the project tree, and no file with such a name exists at the top level of the
Downloads directory. The only in-tree 14-panel renderer is
`render_fig5_14panel_hermes.py`. The Fig. 1 and Fig. 2 composites were
therefore not reconstructed from a missing script; no analysis was rewritten
to fill the gap.

### What "composite" means

Several main figures in the submitted manuscript are assembled from panels
drawn by scripts that are **not in the project tree**. Those composites were
laid out outside the repository (panel placement, lettering, final vector
assembly). Where that is the case, Step A is reproducible and Step B is marked
as a gap. The statistical content of every panel is still traceable to a table
and to the script that wrote it.

---

## Fig. 1 — Multi-channel cartography, de-collinearity and Visium–CODEX benchmarking

**Panels (current legend).** a, framework schematic. b, 9×9 Spearman matrix
across 38 Visium sections. c, PCA scree. d, 400 µm grid versus continuous DEM.
e–g, paired Visium/CODEX maps for one patient. h, pre/post pairs. i, zone area
fractions across 38 sections. j, metric-by-endpoint correlation matrix across
16 paired sections. k–m, zone comparisons for epithelium, macrophages and the
myeloid score. n, per-section coupling with confidence intervals.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Script | `src/step1_metaterrain_v2_visium.py` (tables), `src/step14_export_real_plot_cache.py visium` (grids and matrices) |
| Inputs | `visium_h5ad`, `visium_spots`, `marker_spots`, `legacy_terrain_tiles`, `p1a03_features`, `gene_sets` |
| Command | `python src/step1_metaterrain_v2_visium.py` then `python src/step14_export_real_plot_cache.py visium` |
| Outputs | `work/tables/spot_v2_metrics.parquet`, `tile_v2_metrics.parquet`, `visium_v2_benchmark.tsv`, `visium_terrain_zones_codex.tsv`; `work/plot_cache/tables/visium_9ch_corr_matrix.tsv`, `visium_pca_scree.tsv`, `visium_codex_16sec_corrs.tsv`, `visium_paired_zones_13.tsv`, `visium_48sec_zone_props.tsv`; `work/plot_cache/visium_grids/*` |
| Panel sources | b, c: `visium_9ch_corr_matrix.tsv`, `visium_pca_scree.tsv`. d–h: `visium_grids/{section}_grid_raw400.npy`, `_grid_nmi.npy`, `_grid_codex_epi.npy`, `_grid_codex_mac.npy`, `_meta.json`. i: `visium_48sec_zone_props.tsv`. j, n: `visium_v2_benchmark.tsv` and `visium_codex_16sec_corrs.tsv`. k–m: `visium_paired_zones_13.tsv` and `visium_terrain_zones_codex.tsv`. |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap.** The statistical panels are reproducible; the composite renderer is not in the project tree. |
| In-tree alternative | `python src/step13_master_publication_figures.py` writes `work/figures_final/Fig1_MetaTerrain_Concept_and_DeCollinearity.{png,pdf}`. It is a four-panel preview (a–d of the earlier layout), not the submitted a–n composite. |
| Missing | Panel placement, lettering and the final vector assembly of the a–n figure. |

**Version note.** Panel b uses the 38-section correlation matrix written by
`step14`, not the 16-section paired subset. Panels j and n use the 16-section
paired set. Do not interchange the two denominators.

---

## Fig. 2 — Spatial unmixing (Y = C + R), dual-metric proof and residual validation

**Panels (current legend).** a, schematic with the variance shares for DIFF and
NMI. b, c, endmember classifier confusion and per-class precision/recall.
d, e, variance share and compositional R² across 21 sections. f, patient-level
paired comparison. g, exact variance-identity check. h, residual Moran's I
against the permutation null. i, Moran's I versus leave-one-out predictability.
j, k, example GSE332850 sections (observed and residual). l, treatment groups
in GSE332850. m, macrophage distance-ring profiles. n, cross-platform summary.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Scripts | `src/step9_p0_math_audit_and_moran.py` (a, d–i, n private side), `src/step6_gse332850_unmixing.py` (b, c, j–m), `src/step14_export_real_plot_cache.py gse` (j–n external grids) |
| Inputs | `gene_sets`, `xenium_manifest`, `gse332850_dir`, `scrna_atlas` |
| Command | `python src/step9_p0_math_audit_and_moran.py`; `python src/step6_gse332850_unmixing.py`; `python src/step14_export_real_plot_cache.py gse` |
| Outputs | `work/tables_r3/p0_unmixing_dual_metrics.tsv`, `p0_residual_moran_nonnoise.tsv`, `p0_diff_variance_check.tsv`, `p0_patient_level_tests.tsv`, `p0_paired_tests.json`, `p0_formula_audit.json`; `work/tables_r2/endmember_classifier_cv.tsv`, `gse332850_unmixing_per_sample.tsv`, `gse332850_distance_gradients.tsv`, `gse332850_cell_annotation.parquet`; `work/plot_cache/gse332850_grids/*`; `work/plot_cache/tables/endmember_cv_confusion_matrix.tsv`, `gse332850_grid_meta.tsv` |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap.** The statistical panels are reproducible; no in-tree script draws the a–n Fig. 2. |
| In-tree alternative | `python src/step13_master_publication_figures.py` writes `work/figures_final/Fig2_Spatial_Unmixing_21Samples_and_Moran_Proof.{png,pdf}`. It is a four-panel preview (a–d), not the submitted a–n composite. |
| Missing | Composite layout and lettering. |

**Panel a — definition of the two inset shares (RESOLVED).** The values come
from `work/tables_r3/p0_unmixing_dual_metrics.tsv`, and the manuscript Methods
define the two quantities explicitly: the "C" share is `R²_comp` (the
composition regression's explained fraction), not `Var(C)/Var(Y)`. The medians
are:

| Metric | `R²_comp` | `Var(C)/Var(Y)` | `Var(R)/Var(Y)` | `2Cov/Var(Y)` |
|---|---:|---:|---:|---:|
| DIFF | 51.203 % | 26.938 % | 52.086 % | 22.855 % |
| NMI | 25.381 % | 11.378 % | 77.393 % | 10.704 % |

The legend's "C = 51 %, R = 52 %" for DIFF and "C = 25 %, R = 77 %" for NMI are
therefore `R²_comp` and `Var(R)/Var(Y)`. They are different quantities and do
not sum to 100 by construction; the Methods also report the conservative
unexplained share `1 − R²_comp`. The numbers are correct; the inset label "C"
should be written as `R²_comp` to avoid reading it as `Var(C)/Var(Y)`.

**Panel n — which variance table is used (RESOLVED).** The legend's external
values **77.7 % / 25.4 %** are the medians of the **cell-level 17-section**
table, not the grid cache:

| Source | Sections | `Var(R)/Var(Y)` | `R²_comp` |
|---|---:|---:|---:|
| `tables_r3/p0_unmixing_dual_metrics.tsv`, private `xenium_*` rows | 4 | 72.899 % | 28.490 % |
| `tables_r3/p0_unmixing_dual_metrics.tsv`, external `C0*` rows | 17 | **77.734 %** | **25.381 %** |
| `plot_cache/gse332850_grids/*_meta.json` (60 µm grid) | 17 | 77.262 % | 25.195 % |
| `tables_r2/gse332850_unmixing_per_sample.tsv` | 15 | 79.153 % | not stored |

The Fig. 2n label therefore matches the cell-level table to the printed
precision. The Supplementary Fig. 6 legend's 77.3 % / 25.2 % matches the grid
cache. These are two representations of the same 17 sections (single cells vs a
60 µm Gaussian grid), not two sample sets. The legends should state which
representation each summary uses; the difference is at most 2.1 percentage
points per section. The 15-section table is a third object and must not be used
for either summary (see Supplementary Figs. 5–6).

---

## Fig. 3 — Topographic unmixing and single-cell architecture of the private Xenium sections

**Panels (current legend).** a, observed NMI panoramas of four sections.
b, high-magnification region of interest. c, residual panoramas. d, layered
three-dimensional view. e, f, six-channel decomposition for two sections.
g, h, boundary transects. i, slope decomposition. j, pathway-resolved
residual slopes. k, l, macrophage lipid score by distance ring and zone.
m, variance share versus the external median. n, intra-macrophage
leave-one-out bridge.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Scripts | `src/step4_xenium_spatial_unmixing.py` (i–l), `src/step14_export_real_plot_cache.py xenium` (a–h, m), `src/step10_p1_terrain_mac_c3_bridge.py` (n) |
| Inputs | `xenium_manifest`, `gene_sets`, `p1a03_features`, `visium_spots` (for n) |
| Command | `python src/step4_xenium_spatial_unmixing.py`; `python src/step14_export_real_plot_cache.py xenium`; `python src/step10_p1_terrain_mac_c3_bridge.py` |
| Outputs | `work/tables/xenium4_unmixing_and_2v2.tsv`, `xenium4_distance_gradients.tsv`, `xenium4_manifest.tsv`; `work/plot_cache/xenium4_grids/{key}_Y_nmi.npy`, `_C_nmi.npy`, `_R_nmi.npy`, `_LD.npy`, `_FAO.npy`, `_cells_real.parquet`, `_transect_AA.tsv`, `_meta.json`; `work/tables_r3/p1_xenium_mac_c3_loo_bridge.tsv` |
| Panel sources | a, c, e, f: the four arrays per section. b: `_cells_real.parquet` plus the `roi_box_um` field in `_meta.json`. g, h: `_transect_AA.tsv`. i–l: `xenium4_unmixing_and_2v2.tsv` and `xenium4_distance_gradients.tsv`. m: `p0_unmixing_dual_metrics.tsv` plus the GSE gallery median. n: `p1_xenium_mac_c3_loo_bridge.tsv`. |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap.** The statistical panels are reproducible; the final assembly is not in the repository. |
| In-tree alternative | `step13` draws a four-panel preview (`Fig3_Private_Xenium4_Topography_and_Exploded_Unmixing`) from the same arrays, but not the a–n composite. |
| Missing | Three-dimensional panel d, six-channel layout and the final assembly. |

**Privacy note.** Section identity is supplied by the local manifest. The code
contains no private section number, no aetiology flag and no follow-up field.
The public release should be run with neutral `display_label` values.

---

## Fig. 4 — 581k single-cell endmember atlas and hepatocyte subclusters

**Panels (current legend).** a, global UMAP (80k subsample). b, patient
composition. c, myeloid fraction by invasion status and stage. d, hepatocyte
subclusters. e–h, marker maps. i, marker dot plot. j, differentially expressed
genes. k, Hep_c6 fraction by invasion and stage. l, patient-level correlation
matrix. m, lipid-droplet versus FAO balance across Xenium cell types.
n, mac_c3 versus Hep_c6 scatter.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Scripts | `src/step2_scrna_subclusters_endmembers.py`, `src/step7_signatures_mif_clinical.py`, `src/step14_export_real_plot_cache.py scrna` and `clinical` |
| Inputs | `scrna_atlas`, `gene_sets`, `clinical_mash`, `clinical_nonmash`, `xenium_manifest` |
| Command | `python src/step2_scrna_subclusters_endmembers.py`; `python src/step7_signatures_mif_clinical.py`; `METATERRAIN_ALLOW_PATIENT_LEVEL=1 python src/step14_export_real_plot_cache.py scrna`; `METATERRAIN_ALLOW_PATIENT_LEVEL=1 python src/step14_export_real_plot_cache.py clinical` |
| Outputs | `work/tables/scrna_macrophage_subclusters.tsv`, `scrna_hepatocyte_subclusters.tsv`, `scrna_*_fine_obs.parquet`; `work/tables_r2/signatures_top30_all.tsv`, `mac_subcluster_immune_corr.tsv`; `work/plot_cache/scrna/umap_global_80k.parquet`, `umap_hep_78k.parquet`, `umap_mac_68k.parquet`; `work/plot_cache/tables/scrna_79pt_major_props.tsv`, `scrna_hep8_dotplot.tsv`, `scrna_mac12_dotplot.tsv`; `work/plot_cache/clinical/private_79_plotdata.tsv` (local only) |
| Panel sources | a: `umap_global_80k.parquet`. b, c, k, l, n: `scrna_79pt_major_props.tsv` joined to the local patient table. d–i: `umap_hep_78k.parquet` and `scrna_hep8_dotplot.tsv`. j: `signatures_top30_all.tsv`. m: `work/plot_cache/xenium4_grids/*_cells_real.parquet` aggregated by `cell_type`. |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap.** The statistical panels are reproducible; the final assembly is not in the repository. |
| In-tree alternative | None. `step13` draws a four-panel preview only. |
| Missing | UMAP panel layout, gene maps, dot plot and final assembly. |

**Panel m — cell count (RESOLVED, with a missing panel script).** The legend
states "12 Xenium endmember cell types (n = 143,000 cells)". The only on-disk
table with per-cell `LD`/`FAO` and a cell-type label is
`work/plot_cache/xenium4_grids/*_cells_real.parquet`, which contains **146,880**
cells in **13** classes. The 13th class is `Low_quality` (4,021 cells).
Excluding it leaves **142,859** cells across exactly **12** classes
(Epithelial 60,302; Macrophages 17,378; Fibroblast 15,785; CD8 T 15,382;
CD4 T 12,390; Endothelial 9,381; Dendritic 4,325; Plasma 2,637; Neutrophil
2,388; B 2,289; NK 545; Mast 57). The legend's 143,000 is this 142,859 rounded
to the nearest thousand. The arithmetic is consistent; the filter itself is
not encoded in any in-tree script because the Fig. 4 composite is missing, so
the panel cannot be regenerated exactly. The legend should state "12 classes,
`Low_quality` excluded, n = 142,859".

---

## Fig. 5 — Macrophage mac_c3 LAM state, immune-suppression niche and cross-scale bridging

**Panels.** a, macrophage UMAP with 12 subclusters. b, SPP1 map. c–e, lipid
droplet, LAM and Kupffer identity maps. f, 16-gene dot plot. g, mac_c3
signature. h, correlations with T-cell states. i, antibody specificity ranking.
j, k, partial correlation and retention across 16 Visium sections. l,
incremental variance. m, Xenium leave-one-out bridge. n, cross-scale schematic.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Scripts | `step2`, `step7`, `step10`, `step14 scrna` and `step14 clinical` (all listed above) |
| Inputs | `scrna_atlas`, `clinical_*`, `xenium_manifest`, `gene_sets` |
| Outputs | the tables and caches listed under Fig. 4, plus `work/plot_cache/tables/tables_r2__mif_antibody_specificity_ranking.tsv`, `tables_r3__p1_visium_mac_c3_partial_assoc.tsv`, `tables_r3__p1_xenium_mac_c3_loo_bridge.tsv` (copied by `step14 manifest`) |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **FULL**, given `work/plot_cache`. |
| Script | `python src/render_fig5_14panel_hermes.py` |
| Output | `work/figures_main/Fig5_MetaTerrain_14panel_hermes.{pdf,png}` |
| Note | The renderer reads `work/plot_cache` only. It needs the local per-patient table for panels that stratify patients, so it cannot be run on a machine that lacks that table. Panels a–m read or compute their values; panel n is a hand-drawn schematic whose four annotations (15/16 positive, median b₂ = 0.27, ΔR² +6.7 %, b₂ retention 78 %) are transcribed from the analysis, not recomputed. |

---

## Fig. 6 — Clinical translation in the 79-patient cohort

**Panels.** a, clinicopathological heatmap ordered by mac_c3. b, c, invasion
comparisons. d, ROC for invasion. e, calibration. f, stage comparison.
g, aetiology check. h, i, Kaplan–Meier for recurrence and survival. j,
cut-point audit. k, cut-point sensitivity. l, cutpoint-free hazard ratios.
m, recurrence risk matrix. n, multivariable Cox model.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Scripts | `src/step3_clinical_landing.py`, `src/step7_signatures_mif_clinical.py`, `src/step11_p2_clinical_remark_and_export.py`, `src/step14_export_real_plot_cache.py clinical` |
| Inputs | `clinical_mash`, `clinical_nonmash`, `scrna_atlas` (via the step-2 caches) |
| Command | `python src/step3_clinical_landing.py`; `python src/step7_signatures_mif_clinical.py`; `python src/step11_p2_clinical_remark_and_export.py`; `METATERRAIN_ALLOW_PATIENT_LEVEL=1 python src/step14_export_real_plot_cache.py clinical` |
| Outputs | `work/tables/clinical_cox_scan.tsv`, `clinical_pathology_assoc.tsv`, `step3_summary.json`; `work/tables_r2/clinical_mvi_summary.tsv`, `clinical_km_and_mvi_summary.tsv`, `step7_summary.json`; `work/tables_r3/p2_mvi_roc_delong_logistic.tsv`, `p2_survival_remark_full.tsv`, `p2_clinical_dictionary_audit.json`, `p2_summary.json`; `work/plot_cache/clinical/private_79_plotdata.tsv` (local only) |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap.** The statistical panels are reproducible; the final assembly is not in the repository. |
| In-tree alternative | `step11` writes two preview figures: `work/figures_r3/FigR3_1_P0_P1_Unmixing_Moran_and_macC3_Bridge` and `FigR3_2_P2_Clinical_REMARK_KM_ROC_Forest`. These cover ROC, KM and forest panels, not the a–n heatmap/calibration layout. |
| Missing | Heatmap, calibration panel and final assembly. |

**Privacy note.** Every output that contains patient rows stays below
`work/`. The repository `.gitignore` excludes `*.tsv`, `*.csv`, `*.xlsx` and
`plot_cache/`, but that is a safety net, not a licence to share those files.

---

## Fig. 7 — External TCGA-LIHC validation and the planned mIF translational panel

**Panels.** a, workflow schematic. b–d, TCGA overall-survival curves for the
three signatures. e, disease-free survival. f, forest plot. g–l, planned
five-colour mIF images and QuPath ring analyses. m, cross-cohort meta-analysis.
n, mechanism schematic.

**Step A — raw data to statistics**

| Item | Detail |
|---|---|
| Script | `src/step12_tcga_validation.py` |
| Inputs | `gene_sets`, `tcga_cache` (and network on the first run) |
| Command | `METATERRAIN_ALLOW_NETWORK=1 python src/step12_tcga_validation.py` (first run); `python src/step12_tcga_validation.py` (cached run) |
| Outputs | `work/tables_final/tcga_lihc_survival_summary.tsv`, `tcga_lihc_km_curves_data.tsv`, `tcga_lihc_vascular_invasion.tsv`, `tcga_summary.json` |
| Panel sources | b–f: the survival summary and KM tables. m: values from `step11` and `step12`; the forest itself is assembled outside the code. |

**Step B — statistics to figure**

| Item | Detail |
|---|---|
| Status | **PARTIAL — Step B gap** for b–f and m; the mIF panels are **not performed**. |
| mIF panels g–l | **Not performed.** No FFPE/TMA images, no QuPath measurements and no code for these panels exist in the project. They must remain placeholders and must not be filled with illustrative or synthetic images. The legend already marks them as pending. |
| Missing | TCGA composite layout, meta-analysis forest, all mIF panels. |

**Do not add immunofluorescence that was not performed.** Panel i of Fig. 5
(antibody ranking) is an *in-silico* ranking computed from single-cell
expression; it is not an immunofluorescence experiment. The same rule applies
here: the mIF panels are planned, not executed.

---

## Supplementary Fig. 1 — Continuous NMI atlas, 16 Visium sections

* **Step A**: `step14 visium` writes `visium_grids/*_grid_nmi.npy` and
  `visium_codex_16sec_corrs.tsv`.
* **Step B**: `python src/render_supp_atlas_S1_to_S7.py` writes
  `work/figures_supp/FigS1_Visium16_Continuous_NMI_Atlas.{pdf,png}`.
* **Status**: FULL, given `work/plot_cache`.

## Supplementary Fig. 2 — CODEX ground truth, 16 sections

* **Step A**: `step14 visium` writes `*_grid_codex_epi.npy` and
  `*_grid_codex_mac.npy`.
* **Step B**: same renderer, `FigS2_Visium16_CODEX_GroundTruth_Atlas`.
* **Status**: FULL.

## Supplementary Fig. 3 — 400 µm grid versus continuous DEM

* **Step A**: `step14 visium` writes `*_grid_raw400.npy` and `*_grid_nmi.npy`.
* **Step B**: same renderer, `FigS3_Visium_400um_vs_Continuous_DEM_Benchmark`.
* **Status**: FULL.

## Supplementary Fig. 4 — Six-channel unmixing and transects

* **Step A**: `step14 xenium` writes `*_LD.npy`, `*_FAO.npy`, `*_Y_nmi.npy`,
  `*_C_nmi.npy`, `*_R_nmi.npy`, `*_transect_AA.tsv`.
* **Step B**: same renderer, `FigS4_Private_Xenium4_6Channel_Unmixing_and_Transects`.
* **Status**: FULL.

## Supplementary Fig. 5 — Observed NMI atlas, 17 GSE332850 sections

* **Step A**: `step14 gse` writes `gse332850_grids/*_Y_nmi.npy` and
  `tables/gse332850_grid_meta.tsv`.
* **Step B**: same renderer, `work/figures_supp/FigS5_GSE332850_17Sec_Observed_Y_Atlas.{pdf,png}`.
* **Status**: FULL.
* **Version note (RESOLVED).** The gallery uses the **17-section** annotation
  and grid cache. The per-sample table
  `work/tables_r2/gse332850_unmixing_per_sample.tsv` has **15** sections because
  `step6` requires at least 30 macrophages and 30 hepatocytes per section.
  `C003-Non_PR` (3,914 cells, 17 macrophages) and `C003-pre` (15,806 cells,
  16 macrophages) fail that filter and are absent from the 15-row table.
  Supplementary Fig. 7 panels g–h, which use the 15-section slopes, are
  therefore correctly labelled "n = 15 evaluable". Supplementary Figs. 5–6 and
  Fig. 2n use all 17 sections. Do not mix the denominators.

## Supplementary Fig. 6 — Residual atlas, 17 GSE332850 sections

* **Step A**: `step14 gse` writes `gse332850_grids/*_R_nmi.npy`; the variance
  share and Moran's I per section are in `*_meta.json`.
* **Step B**: same renderer, `work/figures_supp/FigS6_GSE332850_17Sec_Intrinsic_Residual_R_Atlas.{pdf,png}`.
* **Status**: FULL.
* **Version note (RESOLVED).** The 17-section medians are
  `Var(R)/Var(Y) = 77.3 %`, `R²_comp = 25.2 %`, `Moran's I = 0.67`. These match
  this legend and come from the 60 µm grid cache. Fig. 2n prints 77.7 % / 25.4 %
  from the cell-level 17-section table; the two differ by the spatial
  representation, not by sample selection (see Fig. 2, panel n). The 15-section
  per-sample table is a third object and is used only by Supplementary Fig. 7
  panels g–h.

## Supplementary Fig. 7 — Extended survival and slope unmixing

* **Step A**: `step12` (TCGA DFS), `step11` (private KM and cut-point audit),
  `step14 clinical` (patient table), `step6` (GSE332850 per-sample slopes),
  `step14 gse` (maps).
* **Step B**: same renderer, `FigS7_Extended_Survival_Sensitivity_and_Unmixing_Audit`.
* **Status**: FULL, but the private KM panels require the local per-patient
  table and therefore cannot be reproduced from public data alone.

## Supplementary Fig. 8 — Paired Visium + MALDI-MSI validation

* **Step A**: `python src/a1_paired_st_sm.py` then
  `python src/a1_fix_qvalues.py`.
  Inputs: `st_sm_dir` (`adata_joint_Y7_T_raw.h5ad`), `gene_sets`.
  Outputs: `work/A1_st_sm_validation/tables/tables_A1__unmixing_summary.tsv`,
  `tables_A1__st_sm_biochemical_concordance.tsv`,
  `tables_A1__top_metabolites_per_sample.tsv`, `A1_spot_table.tsv`.
* **Step B**: `python src/make_figS8.py` writes
  `work/A1_st_sm_validation/figures/FigS8_Paired_ST_SM_Biochemical_Validation.{pdf,png}`.
* **Status**: FULL.
* **Platform note**: the archive is MALDI-MSI, not AFADESI-MSI. The analysis
  covers one paired section (`Y7_T`, 1,914 spots) because the archive provides
  expression and mass spectrometry for that section only.

## Supplementary Fig. 9 — Cross-cancer Xenium and method benchmark

* **Step A**: `python src/a2_pancancer_benchmark.py` then
  `python src/a2_orth_benchmark.py`.
  Inputs: `pancancer_dir`, `xenium_manifest`, `gene_sets`, `visium_h5ad`,
  `visium_spots`, `p1a03_features`, `marker_spots`, and the mac_c3 signature
  table `work/plot_cache/tables/tables_r2__signatures_top30_all.tsv` produced
  by `step14 manifest`.
  Outputs: `work/A2_pancancer_xenium_benchmark/tables/tables_A2__pancancer_unmixing.tsv`,
  `tables_A2__method_benchmark.tsv`, `tables_A2__method_benchmark_orth.tsv`,
  `tables_A2__visium_orth_supplement.tsv`, `tables_A2__orth_gene_coverage.tsv`.
* **Step B**: `python src/make_figS9_v2.py` writes
  `work/A2_pancancer_xenium_benchmark/figures/FigS9_CrossCancer_Xenium_and_Method_Benchmark.{pdf,png}`.
* **Status**: FULL.
* **Version note**: use `make_figS9_v2.py` with the orthogonal benchmark. The
  earlier `make_figS9.py` (not included) drew the non-orthogonal benchmark and
  is superseded.

---

## Manual and out-of-tree layout

The following work was done outside the code in this repository and cannot be
replayed:

1. Panel placement, panel lettering and final vector assembly of main
   Figs. 1–4, 6 and 7. The submitted composites are not produced by any script
   here.
2. The three-dimensional panel in Fig. 3d and the schematics in Figs. 1a, 2a,
   5n, 7a and 7n.
3. Any Illustrator step that repositioned labels, corrected overlaps or
   combined vector panels. Such edits change layout, not data.
4. The meta-analysis forest in Fig. 7m, whose values are traceable to the
   step-11 and step-12 tables but whose drawing has no in-tree script.

When reusing the vector PDFs from `work/figures_main/` or
`work/figures_supp/`, keep text as text (the scripts set `pdf.fonttype = 42`)
and do not resample the raster layers.

---

## Missing inputs and missing code

| Item | Consequence |
|---|---|
| `inputs.visium_spots` (`spots.tsv`) | Absent from the reviewed project tree; expected SHA-256 `4c0845…df759`, no builder. Steps 1, 10, 14-visium and the A2 Visium supplement cannot run until it is rebuilt and the hash matches. See "Visium input" above. |
| `visium_all.h5ad` public path | The 4.9 GB expression object is local and recorded as "bundle-internal"; the depositor notebook reads it but does not build it. Its public file listing is **UNRESOLVED** offline. |
| Final composite renderers for main Figs. 1–4, 6, 7 | Not in the project; Step B cannot be replayed for those figures. All 38 tables/caches they need are present (audit tool: 0 missing). |
| mIF images and QuPath measurements (Fig. 7g–l) | Not performed; no data and no code. |
| `make_figS9.py` (first version) | Superseded by `make_figS9_v2.py`; not included. |
| `step5`, `step8` (earlier figure iterations) | Superseded by `step13`/`step14`; not included. |
| Notebooks | None were used; no notebook code was extracted. |

---

## Verification status

Executed during this export:

1. **Syntax**: every `.py` file in `src/`, `tools/` and `tests/` passed
   `python -m py_compile` with CPython 3.14.9.
2. **Functional smoke test, step 4**: `python tests/smoke_test.py` built two
   synthetic sections (300 cells each), wrote a manifest and a configuration
   file in a temporary directory, ran `step4_xenium_spatial_unmixing.py` end to
   end, and checked:
   * two output rows with the expected schema;
   * `Var(Y) = Var(C) + Var(R) + 2Cov(C,R)` to better than `1e-5`
     (observed maximum error `4.8e-7`, float32 accumulation);
   * manifest labels propagated to the output;
   * no clinical columns in the output.
   Result: **PASSED**. This validates path handling, manifest handling and the
   unmixing arithmetic. It does **not** reproduce a paper number.
3. **Functional smoke test, step 1**: `python tests/smoke_test_step1.py` built
   two synthetic 120-spot sections carrying the nine programme columns, ran
   `step1_metaterrain_v2_visium.py` end to end, and checked the per-spot metric
   table (240 rows), the tile table, the benchmark table and the zone table.
   Result: **PASSED**. The zone Kruskal–Wallis table is empty on two sections,
   as expected from the `>= 3 groups` guard; that is not a failure.
4. **Consistency audit on the reviewed project (read-only)**:
   `python tools/audit_release.py --work <project>/20_MetaTerrain_v2` returned
   the four resolved values in the table above and reported **0 of 38**
   source tables missing. This is a read of generated tables only; no analysis
   was re-run and no file was written.
5. **Synthetic test of the audit tool**: `python tests/test_audit_release.py`
   built a tiny work directory and asserted the Fig. 2n, Fig. 4m, S5/S6, Fig. 2a
   and source-presence blocks. Result: **PASSED**.
6. **Static privacy scan**: no absolute home path, private directory name,
   section number, per-patient covariate, credential or token remains in
   `src/`, `tools/`, `config/`, `tests/` or the documentation.

Not executed:

* Any real-data analysis step. The scRNA atlas is 11 GB, the GSE332850 and
  SpatialMETA archives are multi-gigabyte, and the private data are not
  redistributable.
* `step12` against cBioPortal (network disabled during the export).
* Any figure renderer, because `work/plot_cache` was not rebuilt. The audit
  only read the existing cache tables.
* A1/A2, because the archives were not re-read.

Consequently, no statement in this document should be read as "the paper
figure was regenerated". The reproducible units are the tables, the arrays and
the renderers that are present in the tree.
