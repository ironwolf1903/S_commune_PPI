# Pooled embedding analysis

This CPU-only pipeline consumes cached **pooled protein embeddings**. It selects
full-length or full-context pre-homeodomain means, clusters them, saves quantitative
diagnostics, then makes PCA/UMAP/t-SNE plots. It does not align sequences, run vcMSA,
calculate residue-site distance matrices, perform PCoA, or request a GPU.
Residue caches and slicing remain in embedding generation; alignment and tree
inference belong to the separate tree pipeline.

## Submit and rerun

From the repository root:

```bash
# Cluster, diagnose and plot the production run.
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native

# Replot saved assignments without fitting clusters again.
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native --stage plot

# Equivalent smaller CPU-stage shortcuts.
sbatch scripts/embeddings/analysis/clustering/run_clustering.sh --run pooled_native
sbatch scripts/embeddings/analysis/plotting/run_plotting.sh --run pooled_native
```

The canonical submitter retains the configured Cool HPC partition/resources.
Override these with normal `sbatch` flags on another cluster. A suitable LRZ
submission for this small dataset is:

```bash
sbatch --clusters=lrz --partition=lrz-cpu --qos=cpu \
  --cpus-per-task=4 --mem=16G --time=02:00:00 \
  scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native
```

Complete generation caches are required. Analysis does not automatically submit
allele definition. Stages are `cluster`, `plot`, or `all` (default). Named
`--run` selectors may be repeated. Plot-only requires
`RUN/metadata/clustering_complete.json`.

## Configuration and deterministic outputs

`configs/embeddings/analysis.yaml` is the single analysis YAML. Input FASTAs,
reference status and caches are read from `configs/embeddings/embeddings.yaml`.
There is no representation/GPU/alignment selector: this pipeline is pooled-only.
See [shared/CONFIGURATION.md](shared/CONFIGURATION.md) for the schema and metric
definitions, and [shared/environment.yml](shared/environment.yml) for dependencies.

```text
analysis/
  README.md
  orchestration/      canonical CPU Slurm submitter and named-run CLI
  shared/             input/configuration/reduction helpers and environment
  clustering/         estimators, quantitative pipeline and cluster-only submitter
  plotting/           figures/projections and plot-only submitter

output_dir/
  metadata/latest_invocation.json
  pooled_native/
    tables/                             # TSV only
      summary.tsv
      shards/AaHD1/                    # selected HD classes only
        proteins.tsv
        space/, distances/, clustering/, visualizations/
    arrays/                             # NPY/NPZ only; same shard/stage tree
      shards/AaHD1/space/, distances/, clustering/, visualizations/
    metadata/                           # JSON only; same shard/stage tree
      resolved_config.json
      provenance.json
      clustering_complete.json
      plotting_complete.json
      shards/AaHD1/space/, clustering/, visualizations/
    plots/pca/, umap/, tsne/, qc/       # PNG only
  archive/                              # previous selected runs
```

Protein IDs, stable sorted HD classes and ID-based cluster numbering make joins
reproducible. Each run saves source/config/code checksums and package versions.
The format-separated trees use identical biological/stage subpaths, so outputs
remain easy to locate without mixing TSV, binary array, JSON and PNG files.
Changing input data or methods requires clustering again. With
`execution.existing_output: archive`, only the selected run is archived before
replacement; allele outputs elsewhere under the analysis root are not moved.

## Plots and interpretation

Fit coordinates and display coordinates are independent. Production HDBSCAN uses
native Euclidean pooled vectors; PCA/UMAP/t-SNE do not change those assignments.
PCA uses three display axes and additionally writes per-HD PC1–PC2 and PC2–PC3
panels. For any projection with dimensions >= 3, consecutive-axis panels are
written from a **single** projection fit. UMAP/t-SNE have no explained variance.

Cluster colours use a deterministic contrasting palette. Noise optionally uses a
black X. Cluster-only centroid stars represent means in the displayed coordinates;
biological-label plots do not contain cluster centers. Reference names remain
foreground labels. Symmetric heatmaps hide the duplicate upper triangle, retain
mean within-cluster pair distance on the diagonal, mark singleton diagonals NA,
and state the mean over distinct unordered inter-centroid pairs.

The production Aα/Aβ clustering settings are unchanged by this cleanup. Noise
remains noise; no cluster-count target or forced singleton assignment is applied.
Distances and density groups are descriptive, not independent allele validation.
