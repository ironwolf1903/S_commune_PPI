# PeSTo interface annotation

Run this stage after the merged DSSP stage:

```bash
sbatch scripts/structure_annotation/pesto/run_pesto.sh
```

The environment is defined by `environment.yml`; the shared setup script is
`scripts/configuration/setup_environment.sh`. Configure the upstream PeSTo
repository, model directory and checkpoint in
`configs/structure_annotation/pesto.yaml`.

Outputs are organized by scope:

- `tables/per_sequence/`: one full-precision five-channel TSV per protein.
- `tables/per_hd_type/<HD type>/`: full and pre-homeodomain aligned summaries.
- `tables/all/pesto_all_residues.tsv`: the aggregate residue table.
- `alignments/<HD type>/`: MAFFT input, alignment, ID map, membership,
  residue-column mapping and log.
- `native/per_sequence/<protein>/`: upstream-style probability PDBs.
- `manifests/per_sequence/` and `manifests/all/`: prediction provenance and run
  audit.
- `plots/<HD type>/`: full summary, pre-homeodomain summary and colored residue
  alignment.

To reorganize validated existing predictions and regenerate plots without model
inference:

```bash
conda run -n pesto python scripts/structure_annotation/pesto/run_pesto.py \
  --config configs/structure_annotation/pesto.yaml --plots-only
```

The protein and nucleic-acid probabilities remain separate columns and curves.
The residue-letter alignment uses protein-binding probability, with gaps and
low-pLDDT residues shown in gray and per-protein DSSP cartoons above each row.
