# Third-party software, data and rights

This repository contains only original analysis code written for the
MetaTerrain HCC study. No third-party source code, vendored module, notebook or
figure was copied into it. No copyright assignment has been made and no
open-source licence has been applied to this code; see "Rights to confirm".

## 1. Python dependencies

The versions used for the export-time checks are pinned in `requirements.txt`.
Licences below are the ones declared by each upstream project at the time of
writing; confirm them against the installed distribution before redistribution.

| Package | Licence (from the installed distribution metadata) | Role |
|---|---|---|
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (bundled components) | arrays, linear algebra |
| pandas | BSD-3-Clause | tables |
| scipy | BSD-3-Clause | statistics, sparse matrices, KD-trees |
| scikit-learn | BSD-3-Clause | logistic regression, group CV, metrics |
| statsmodels | BSD-3-Clause | Benjamini–Hochberg correction |
| matplotlib | PSF-based (BSD-compatible) | all figures |
| anndata | BSD-3-Clause | h5ad I/O |
| scanpy | BSD-3-Clause | normalisation, PCA, neighbours, Leiden, rank tests |
| h5py | BSD-3-Clause | 10x HDF5 matrices |
| pyarrow | Apache-2.0 | parquet I/O |
| openpyxl | MIT | reading the clinical workbooks |
| PyYAML | MIT | configuration files |
| numba | BSD (BSD-2-Clause) | scanpy acceleration |
| umap-learn | BSD (BSD-3-Clause) | UMAP embeddings |
| igraph | GPL-2.0-or-later | graph backend called by scanpy |
| leidenalg | GPL-3.0-or-later | Leiden clustering called by scanpy |
| harmonypy | **GPL-3.0-or-later** | Harmony integration called by scanpy |

`igraph`, `leidenalg` and `harmonypy` are copyleft runtime dependencies. They
are not modified, bundled or linked into this source tree; they are installed by
the user from their own channels. Any redistribution that bundles a complete
environment must comply with their terms.

`pypdfium2` and `Pillow` are optional: they are used only by the final PDF
self-check in `src/render_fig5_14panel_hermes.py`, after the figure has been
written. They are not required to produce any figure.

## 2. Fonts

The plotting code requests `Arial`, then `Helvetica`, then `DejaVu Sans`.
Arial and Helvetica are proprietary fonts and are **not** distributed here.
When they are absent, matplotlib falls back to DejaVu Sans, which changes glyph
metrics but not the data or the statistics. Do not redistribute the commercial
font files with any figure package.

## 3. Study data

No data file is included. Each input must be obtained by the user under the
terms of its depositor:

| Input | Source | Redistribution status |
|---|---|---|
| Visium + CODEX HCC cohort | Zenodo record 19123188 | Public record; licence field on the record must be checked before any reuse or redistribution |
| GSE332850 (Xenium HCC) | NCBI GEO | Public series; check the series-level terms |
| GSE238264, GSE281759, GSE245908 | NCBI GEO | Public series; used in upstream steps only |
| SpatialMETA paired ST + MALDI-MSI | Zenodo record 14986870 | Public record; licence field must be checked |
| SpatialFusion cross-cancer Xenium | Zenodo record 20934900 | Public record; licence field must be checked |
| TCGA-LIHC | cBioPortal, study `lihc_tcga_pan_can_atlas_2018` | Open-access TCGA data accessed through cBioPortal; TCGA data-use terms apply |
| Private HCC scRNA-seq, Xenium and clinical workbooks | Study investigators | Not public; not redistributed; ethics approval and participant consent govern any reuse |

The export does not assert that any of these datasets may be redistributed.
Where a record's licence could not be verified locally, this document says so
rather than guessing.

## 4. Gene sets

`inputs.gene_sets` is a locally built table whose rows come from four sources,
recorded in its `source` column:

| `source` value | Rows | Terms |
|---|---:|---|
| `Enrichr MSigDB_Hallmark_2020` | 1,320 | MSigDB Hallmark collection |
| `Enrichr KEGG_2021_Human` | 988 | KEGG pathway definitions |
| `Enrichr GO_Biological_Process_2023` | 401 | GO Biological Process |
| `curated_marker_panel` | 89 | Project-authored marker panels |

(2,798 rows in total in the reviewed `METABOLIC_GENE_SETS_v2.tsv`; the
exported pipeline uses a subset of nine programmes.) Those collections are
**not** redistributed here, and the derived table is not either.

* KEGG pathway definitions are distributed under KEGG's own academic-use
  terms; confirm the current terms with the Kanehisa Laboratories.
* MSigDB collections are distributed under the terms stated on the MSigDB
  download page, which have changed over time; confirm the terms for the
  exact release used.
* GO Biological Process terms and annotations are distributed by the Gene
  Ontology Consortium under its own licence (CC BY 4.0 at the time of
  writing); attribution is required.

Before publishing the gene-set table or any file derived from it, confirm that
the applicable terms permit redistribution. If they do not, publish only the
programme names, the build script and the checksums, and require users to
obtain the source collections themselves.

## 5. Rights to confirm before publication

The following rights holders and permissions have **not** been confirmed by
this export:

1. The copyright holder of the analysis code (author and institution), and the
   licence under which the code will be released. No licence file has been
   added deliberately.
2. Permission to redistribute any derived table that embeds gene-set
   membership (KEGG, MSigDB, GO).
3. Permission to redistribute any per-sample or per-patient output, including
   the contents of `work/plot_cache/clinical/`, which is patient-level.
4. The licence terms of the four public archives listed above, as recorded on
   the record pages at the time of publication.
5. Any figure that incorporates a third-party image, icon or font.

If a rights holder cannot be identified, do not add a permissive licence on
their behalf.
