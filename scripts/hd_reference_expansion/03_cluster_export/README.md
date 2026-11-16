# Stage 03 — MMseqs clustering and export

Config: `configs/hd_reference_expansion/03_cluster_export.yaml` plus shared
`configs/hd_reference_expansion/pipeline.yaml`

After Stage 02 succeeds:

```bash
sbatch scripts/hd_reference_expansion/03_cluster_export/run_cluster_export.sh
```

Outputs are under `data/reference_expansion/03_cluster_export/`, including the
final tables, cluster diagnostics, additions-only FASTAs, and extended Miniprot
libraries.
