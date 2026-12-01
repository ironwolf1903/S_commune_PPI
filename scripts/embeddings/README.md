# Embeddings workflow

Generation makes full-length residue states/pooled means on a GPU and extracts
annotation-derived pre-homeodomain residue slices and pooled slice means.
Analysis consumes pooled caches on CPUs and performs clustering, diagnostics
and plotting sequentially. Alignment/tree inference is a separate pipeline.

```text
Full-length FASTAs + HD annotation
  -> generation/submit_embeddings.sh                  GPU
     full-length residue states and pooled means
     pre-HD residue slices and pooled slice means
  -> analysis/orchestration/run_analysis.sh            CPU
     selected pooled view -> clustering -> diagnostics -> plots
  -> optional allele definition                       separate submission
```

Generation does not automatically submit analysis. To wait on generation, use
`sbatch --dependency=afterok:JOB_ID ...` for the analysis submission.

## Commands

From the repository root:

```bash
sbatch scripts/embeddings/generation/submit_embeddings.sh
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run mixed_context_native
sbatch scripts/embeddings/analysis/orchestration/run_analysis.sh --run pooled_native --stage plot
```

| Configuration | Purpose |
| --- | --- |
| `configs/embeddings/embeddings.yaml` | FASTAs, references, model, caches and HD-annotation slicing |
| `configs/embeddings/analysis.yaml` | Pooled view, HD classes, clustering, projections and QC |

There are exactly two public YAMLs. In `embeddings.yaml`, change
`embedding.model.backend` between `prott5` and `esmc`. Their model settings live
under `embedding.model.options`; FASTAs, slicing and batching are shared.
`{cache_name}` in cache paths expands to the selected representation (currently
`prott5` or `esmc_layer80`). Analysis resolves
the same paths and applies `model_overrides` from `analysis.yaml` automatically.
The established ProtT5 thresholds are retained; ESM-C uses cosine distance and
zero epsilon. Cache signatures also reject incompatible model/layer reuse.

The single generation launcher selects the installed Conda runtime for the
backend (overridable with `--conda-env`). Its default A100/H100 resources support
both models; for ProtT5 they may be overridden through ordinary `sbatch` options.
ESM-C reuses the installed language-model weights and libraries; it does not
execute the folding pipeline. Caches and analysis outputs are model-scoped:
`data/embeddings/{cache_name}/...` and
`data/embeddings/analysis/{cache_name}/...`. ProtT5 data are stored as real
directories under `prott5`; no compatibility symlinks are required.

ESM-C currently saves final-layer (layer 80) states. `cache_name` includes the
layer so a later layer-60 comparison cannot resume or overwrite these vectors.

Analysis uses `full_length` or `pre_homeodomain` pooled vectors. Current settings
include all four HD classes, native HDBSCAN, 3D PCA with consecutive-axis
panels, and 2D UMAP/t-SNE. No MSA, vcMSA, residue-distance/PCoA or GPU application
remains in embedding analysis. Generation still saves residue vectors for other
analyses, including the tree workflow and standalone residue visualizations.
`pooled_native` is the established all-pre-homeodomain run.
`mixed_context_native` is opt-in: Aα uses pre-homeodomain vectors while Aβ uses
full-length vectors. A run's `embedding_view` may be one view string or a
complete per-HD mapping; mixed views require per-HD partitioning.

## Repository map

- [generation/README.md](generation/README.md): GPU generation, slicing, resume and cache format.
- [analysis/README.md](analysis/README.md): CPU stages, submitters and deterministic outputs.
- [analysis/shared/CONFIGURATION.md](analysis/shared/CONFIGURATION.md): analysis YAML and metric definitions.
- `analysis/orchestration/`: named-run CLI and Slurm launcher.
- `analysis/shared/`: input/configuration/reduction helpers and CPU environment.
- `analysis/clustering/`: estimators, quantitative pipeline and cluster-only submitter.
- `analysis/plotting/`: figures/projections and plot-only submitter.

Clustering and plotting are stages, not mandatory separate jobs. Complete
`--stage all` work runs in one CPU job. Allele definition is separate.
