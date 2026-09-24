# Pooled protein-embedding analysis

This suite starts from the generator's `per_protein_embeddings.h5` and
`metadata.tsv` files. It never loads per-residue embeddings and does not change
the working ProtT5 generator. Clustering and plotting are deliberately separate
entrypoints:

```text
scripts/embeddings/
├── generation/                 # existing ProtT5 generator
└── analysis/
    ├── analysis_common.py      # library only: IO, labels, reductions, provenance
    ├── clustering/
    │   ├── clustering.py       # unsupervised structure and diagnostics
    │   └── run_clustering.sh   # CPU Slurm wrapper
    ├── plotting/
    │   ├── plotting.py         # independent low-dimensional views
    │   └── run_plotting.sh     # CPU Slurm wrapper
    └── analysis_environment.yml
```

Create the CPU environment and run each concern separately:

```bash
conda env create -f scripts/embeddings/analysis/analysis_environment.yml
conda activate embedding-analysis

python -m scripts.embeddings.analysis.clustering.clustering \
  --config configs/embeddings/clustering.yaml

python -m scripts.embeddings.analysis.plotting.plotting \
  --config configs/embeddings/plotting.yaml
```

The plotting example names clustering outputs, so run clustering first or
remove `clustering_results` to generate biological-label projections alone.

## Workflow and Slurm jobs

```text
Stage-05 renamed FASTAs
          |
          v
scripts/embeddings/generation/embed.py
          |
          v
pooled per_protein_embeddings.h5 + metadata.tsv
          |                              |
          v                              v
clustering.py                       plotting.py
          |                              |
          v                              v
cluster TSVs, representatives,      coordinates and biological/
distance matrices, heatmaps         cluster/baseline figures
```

Plotting operates directly on pooled embeddings. It does not require a
clustering run; only optional cluster-colored plots consume configured
clustering outputs.

The two analysis jobs are CPU-only and use fixed YAML configurations:

```bash
sbatch scripts/embeddings/analysis/clustering/run_clustering.sh
sbatch scripts/embeddings/analysis/plotting/run_plotting.sh
```

Both request 8 CPUs, 16 GiB, and two hours on `biohpc_gen_normal`. The wrappers
activate `EMBEDDINGS_ANALYSIS_ENV` from `scripts/configuration/env.sh`, log job
and environment details, and pass only `configs/embeddings/clustering.yaml` or
`configs/embeddings/plotting.yaml` to the executable module. There is no Slurm
wrapper for `analysis_common.py` because it is shared library code.

## Shared inputs and biological labels

Both configurations refer to `configs/embeddings/analysis_inputs.yaml`, avoiding
duplicate paths and roles:

```yaml
inputs:
  arbitrary_dataset_name:
    embedding_h5: path/to/per_protein_embeddings.h5
    metadata_tsv: path/to/metadata.tsv
    role: target                 # target | outgroup
    biological_class: mat_Aa    # optional parser fallback
```

The loader requires `embeddings` (`N x D`) and row-aligned `protein_ids` in the
HDF5 file, exact ID agreement with `metadata.tsv`, and the same `D` across all
datasets. IDs are never renamed. Source metadata columns are retained; the
configured name and role become the analysis `dataset_name` and `role`.

Final `Aax/Abx` identifiers and curated `Aa.../Ab...` identifiers provide the
default target labels `Aa HD1`, `Aa HD2`, `Ab HD1`, and `Ab HD2`. Any outgroup
identifier containing HD1/HD2 becomes `Outgroup HD1`/`Outgroup HD2`; otherwise
it is `Outgroup`. These labels are interpretation metadata only. They never
affect a reduction fit, cluster fit, centroid, or neighborhood.

## Clustering schema and behavior

```yaml
inputs_file: analysis_inputs.yaml
output_dir: ../../data/processed/embedding_analysis/clustering
overwrite: false

clustering_runs:
  one_run:
    reduction:
      method: pca               # none | pca | umap
      dimensions: 50
    algorithm:
      method: hdbscan
      min_cluster_size: 5
      min_samples: 5
      metric: euclidean
      cluster_selection_epsilon: 0.0
      cluster_selection_method: eom
    outgroup_mode: reference_only  # default; optional include

outgroup_normalization:
  mode: nearest_compatible       # or reference_group + reference_group key
heatmaps:
  formats: [png, pdf]
  annotate: true
execution:
  total_cpus: null               # Slurm allocation, then safe one-job fallback
```

The schema is conditional and strict. `method: none` accepts no dimensions;
PCA accepts only dimensions; UMAP accepts dimensions, neighbors, minimum
distance, metric, and seed. t-SNE is rejected as clustering preprocessing.
Likewise, DBSCAN `eps` cannot appear under HDBSCAN, and UMAP `min_dist` cannot
appear under PCA.

Supported clustering methods and parameters are:

- HDBSCAN: `min_cluster_size`, `min_samples`, `metric`,
  `cluster_selection_epsilon`, `cluster_selection_method`.
- DBSCAN: `eps`, `min_samples`, `metric`.
- OPTICS: `min_samples`, `max_eps`, `metric`, `cluster_method`, with `xi` for
  xi extraction or `eps` for DBSCAN extraction.
- K-means: `n_clusters`, `random_state`, `n_init` (Euclidean objective).
- Agglomerative: `n_clusters`, `linkage`, `metric`; Ward requires Euclidean.
- Fuzzy c-means: `n_clusters`, `fuzziness`, `tolerance`, `max_iter`, `seed`
  (Euclidean objective).

Euclidean and cosine are available only on algorithms that accept a metric.
The diagnostic metric defaults to the run's clustering metric; algorithms with
a fixed Euclidean objective use Euclidean diagnostics.

`reference_only` is the intended biological default. Only target rows are used
to fit native/PCA/UMAP preprocessing and the cluster estimator. Outgroups are
transformed into that already fitted space (UMAP/PCA) and retained for
references, but receive no target cluster label. `include` explicitly lets
outgroups influence the exploratory reduction and cluster fit.

`execution.total_cpus` follows the repository's execution convention. A
configured value wins, then `SLURM_CPUS_PER_TASK`; without either, estimators
use one conservative job so an unknown scheduler allocation is not
oversubscribed.

Each run writes:

```text
cluster_assignments.tsv
cluster_summary.tsv
cluster_representatives.tsv
reduction_coordinates.tsv              # only PCA/UMAP runs
membership_probabilities.tsv            # only fuzzy c-means
centroid_distances_raw.tsv/.png/.pdf
centroid_distances_outgroup_normalized.tsv/.png/.pdf
separation_dispersion.tsv/.png/.pdf
run_config.json
```

Fuzzy membership output contains every coefficient plus the hard argmax,
maximum membership, second membership, and margin. Fuzzy centroid `k` is

```text
sum_i(u_ik ** fuzziness * x_i) / sum_i(u_ik ** fuzziness)
```

and fuzzy dispersion uses the same weights. Every medoid is an actual member
nearest its centroid under the diagnostic metric.

### Matrix semantics

All matrices use the clustering space, never a plotting UMAP:

- Raw off-diagonal: distance between cluster/reference centroids.
- Raw diagonal: mean member-to-own-centroid distance, **not zero** and not the
  mean of all pairwise member distances.
- Singleton cluster/reference diagonal: `NA`, because population spread is not
  estimable.

Outgroups are grouped by biological label into reference centroids. The default
normalization selects the nearest reference matching each target cluster's
dominant HD type (hard counts, or fuzzy `u ** fuzziness` weights) when matching
HD metadata exists, then defines `D_ref` as the median of those
selected target-cluster-to-reference distances. Every raw matrix cell is
divided by `D_ref`. A configured `reference_group` is the deterministic
alternative. This is an outgroup-referenced embedding-space scale, **not an
evolutionary distance**.

For different groups `i,j`, the separation/dispersion matrix is

```text
distance(centroid_i, centroid_j) / ((dispersion_i + dispersion_j) / 2)
```

Zero or non-estimable denominators yield `NA`. Values near one mean separation
is similar to internal spread; large values mean separation exceeds internal
spread. No significance threshold is implied.

## Plotting schema and baseline

```yaml
inputs_file: analysis_inputs.yaml
output_dir: ../../data/processed/embedding_analysis/plots
formats: [png, pdf]

plot_reductions:
  pca2:
    method: pca
    dimensions: 2
  umap3:
    method: umap
    dimensions: 3
    n_neighbors: 15
    min_dist: 0.1
    metric: cosine
    random_state: 42
  tsne2:
    method: tsne
    dimensions: 2
    pre_pca_dimensions: 50       # null disables pre-PCA
    perplexity: 30
    random_state: 42

clustering_results:
  one_run:
    run_dir: path/to/clustering/one_run

baseline:
  method: permute_labels
  repeats: 100
  seed: 42
  noise_policy: exclude          # or as_cluster
```

PCA supports 2D/3D, UMAP supports 2D/3D, and t-SNE supports 2D with optional
pre-PCA. Outgroups participate in the projection fit by default. PCA and UMAP
may set `include_outgroups_in_fit: false` and transform held-out outgroups;
t-SNE rejects that choice because it has no held-out transform.

Every projection directory contains coordinates, an initial biological-label
plot, configured cluster-colored plots, fuzzy certainty views when available,
one representative shuffled-label plot, baseline scores, and `run_config.json`.
Target clusters, noise, and reference-only `OUTGROUP` points are explicit.

The baseline keeps the exact coordinates fixed, permutes target biological
labels while preserving class counts, and fixes outgroup roles/classes. For
each supplied clustering run it reports observed ARI and NMI, shuffled mean and
standard deviation, and a plus-one empirical p-value. The default noise policy
excludes target noise; the policy is recorded in the TSV and provenance. This
is a label-association null comparison, not proof of biological validity.

## Reproducibility and interpretation

Each run records source files, roles, counts, embedding/clustering dimensions,
all validated method parameters, distance metric, seeds, package versions, UTC
timestamp, and matrix/baseline semantics. The analysis is CPU-oriented and
does not assume a GPU.

Use neutral terms such as *embedding cluster*, *embedding-space distance*,
*outgroup-referenced distance*, and *biological class enrichment*. The suite
does not automatically call clusters alleles and does not infer evolutionary
ancestry or recombination.
