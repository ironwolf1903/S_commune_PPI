# Pooled analysis configuration and metric reference

The only public YAML is `configs/embeddings/analysis.yaml`. All paths are
resolved relative to that file; source FASTA/cache paths/reference status are
read from the generation YAML named by `embedding_config`. Unknown keys and
duplicate YAML keys raise errors. There is no alignment, residue representation,
PCoA, precomputed residue-distance or GPU mode.

## Sections

| Key | Meaning |
| --- | --- |
| `embedding_config` | Generation YAML containing input/cache paths |
| `model_overrides` | Optional settings selected by the generation YAML's backend; shared settings are inherited |
| `output_dir` | Named-run output root |
| `defaults.embedding_view` | One pooled-cache view used when a run does not override it |
| `defaults.partition` | `per_hd_type` or `uniform` |
| `defaults.hd_types` | Subset of AaHD1, AaHD2, AbHD1, AbHD2 |
| `defaults.clustering` | Shared estimator and parameters |
| `runs.NAME.space` | Native, PCA or UMAP **clustering** coordinates |
| `runs.NAME.clustering` | Estimator override |
| `runs.NAME.overrides` | HD-specific estimator parameters; per-HD partition only |
| `runs.NAME.visualizations` | Named PCA/UMAP/t-SNE **display** projections |
| `runs.NAME.baseline` | Optional biological-label permutation null model |
| `plots` | Global figure dimensions, reference labels, noise/center style, DPI |
| `execution.total_cpus` | Explicit budget, otherwise Slurm allocation, otherwise 1 |
| `execution.existing_output` | `archive` or `error` |

Named runs may select one embedding view for every HD class or provide a
complete per-HD mapping, for example Aα `pre_homeodomain` and Aβ `full_length`.
Mixed mappings require `partition: per_hd_type`, preventing incomparable vector
distributions from entering one clustering fit. Runs may also override the HD
classes or partition. Switching an estimator/reduction method replaces that
method's old parameters instead of silently inheriting irrelevant keys.

`model_overrides.prott5` and `.esmc` can override `output_dir`, `defaults`,
`plots`, and `runs`. The active backend is read from `embeddings.yaml`; there is
no second selector to keep synchronized. `{cache_name}` expands in the analysis
output root and generation cache paths, separating representations such as
`esmc_layer80`. The provided ESM-C override uses cosine
distance and resets the HD-specific epsilon values to zero, while the common
ProtT5 settings retain the established Euclidean thresholds.

## Fit versus display

`space: {method: native}` fits the complete pooled-vector space. PCA and UMAP
clustering reductions are explicit alternatives. `visualizations` never changes
the saved fit. Production HDBSCAN uses Euclidean native pre-HD means, preserving
the user's Aα epsilon .375/.325 and exploratory Aβ .35, samples 2. No diameter
cap or post-fit split is enabled.

Display `dimensions` may be overridden per visualization. PCA 3D retains the
three largest-variance axes and saves a combined overview plus per-HD PC1–PC2
and PC2–PC3 PNGs. Larger requests add consecutive pairs from one projection fit;
PCA cannot exceed available sample/features. t-SNE > 3 dimensions uses its exact
solver. UMAP/t-SNE axes are not ordered by variance and have no explained-variance
percentage.

## Diagnostics

Cluster IDs are numbered deterministically by minimum member protein ID.
Noise is -1, never silently forced into a group. Full-space arithmetic centroids,
medoids, support, mean/max pair distances and membership probabilities (when
available) are saved. Original density labels remain auditable if an optional
diameter cap is explicitly enabled; production does not enable it.

The QC heatmap uses Euclidean centroid distances off the diagonal and mean
distinct within-cluster Euclidean pair distances on the diagonal. The latter is
NA for singleton clusters. Only one triangle is displayed by default. The mean
inter-centroid metric averages all distinct unordered centroid pairs, excluding
the diagonal. These are descriptive embedding-space quantities, not evolutionary
distances.

Silhouette is reported using the fitted pair-distance matrix and fitted
coordinates. Calinski–Harabasz and Davies–Bouldin use Euclidean coordinate
geometry. Noise is excluded from these scores. A label-permutation baseline
tests biological-label association while holding coordinates/cluster labels
fixed; it cannot independently validate alleles and is not informative for a
shard containing just one biological HD class.

## Reproducibility and testing

Each run saves resolved settings, source/config/code checksums and package
versions, plus explicit random seeds for stochastic projections. Old selected
outputs move into `output_dir/archive/` before a fresh fit when configured.
Plot-only reuses assignments. All figures are PNG.

```bash
conda run -n embeddings-analysis pytest -q tests/test_embedding_analysis.py tests/test_unified_embedding_analysis.py tests/test_assign_unique_fasta_ids.py
```
