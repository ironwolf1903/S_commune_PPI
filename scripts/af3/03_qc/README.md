# AF3 quality control

This is stage 03 of the AF3 pipeline. It reads selected models from
`data/af3/full_length_references/output/inference/` and writes plots and audit tables under
`data/af3/full_length_references/qc/` according to `configs/af3/stage_yamls/03_qc.yaml`.

Run it after inference and review its outputs before structure annotation:

```bash
sbatch scripts/af3/03_qc/run_qc.sh
```

The stage validates that the root model matches the highest-ranked AF3 sample,
then records winning seed/sample, ranking margin, pTM, disordered fraction,
clashes, residue pLDDT and off-diagonal PAE. It creates per-protein pLDDT/PAE
plots plus cross-protein confidence and sample-ranking summaries. QC reports
quality; it does not automatically exclude models.
