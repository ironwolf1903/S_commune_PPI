# Pooled plotting stage

The complete analysis job plots after clustering. To replot without changing
assignments:

```bash
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native --stage plot
sbatch scripts/embeddings/analysis/plotting/run_plotting.sh --run pooled_native
```

The shortcut requests 4 CPUs, 16 GB and one hour. Plot-only requires saved
`RUN/metadata/clustering_complete.json`, pooled vectors and assignments. PCA/UMAP/t-SNE
display coordinates are recalculated from those vectors as configured, not
used to refit clusters. `plotting.py` supplies projection, palette and baseline
helpers; `figures.py` renders figures; `pipeline.py` orchestrates current plots.

PNG files go under `RUN/plots/`; exact display coordinate tables, arrays and
settings go under matching `RUN/{tables,arrays,metadata}/shards/HD_TYPE/visualizations/`
paths. Only selected HD types get panels.
Biological and cluster views share coordinates and show short reference labels.
Optional noise X markers and outlines improve visibility. Centroid stars are
cluster-plot-only display-space means. PCA variance labels are reported;
UMAP/t-SNE explained variance is undefined. For dimensions >= 3, supplementary
per-HD consecutive-axis panels use 1–2, 2–3, 3–4, etc.

QC centroid matrices use the full saved clustering coordinates, not projected
plots. The diagonal is mean distinct within-cluster pair distance (singleton NA),
and off-diagonals are Euclidean centroid distances. See
[../shared/CONFIGURATION.md](../shared/CONFIGURATION.md).
