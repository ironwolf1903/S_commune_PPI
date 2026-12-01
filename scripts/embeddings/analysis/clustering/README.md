# Pooled clustering stage

Normally submit `scripts/embeddings/analysis/orchestration/run_analysis.sh`;
it clusters, diagnoses and plots sequentially. This folder provides reusable
estimators plus the pooled-vector execution stage.

```bash
sbatch scripts/embeddings/analysis/clustering/run_clustering.sh --run pooled_native
# Same stage through the canonical launcher:
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native --stage cluster
```

The shortcut requests 4 CPUs, 16 GB and one hour and does not submit plots.
`clustering.py` validates HDBSCAN, DBSCAN, OPTICS, k-means, agglomerative and
fuzzy c-means. `pipeline.py` validates cached pooled inputs, fits the configured
full-dimensional/native or reduced coordinates, deterministically numbers clusters,
and writes assignments, matrices, centers, medoids and metrics.

Output: `RUN/tables/shards/HD_TYPE/clustering/cluster_assignments.tsv`.
Noise is retained as -1. Per-HD overrides are allowed only for per-HD partitioning.
Display projections do not affect clustering. No sequence alignment, residue-site
comparison or GPU kernel is invoked. See [../README.md](../README.md).
