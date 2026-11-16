# Structure annotation pipeline
Structure annotation contains two independently configured stages:

| Order | Stage | YAML | Main outputs |
|---|---|---|---|
| 1 | DSSP | `dssp.yaml` | Standardized PDB structures, raw DSSP, residue tables and manifest |
| 2 | PeSTo | `pesto.yaml` | Binding probabilities, native PDBs, alignments, tables and HD plots |

AF3 confidence QC now belongs to `scripts/af3/03_qc/`. Review that stage before
starting structure annotation.

```bash
sbatch scripts/structure_annotation/dssp/run_dssp.sh
sbatch scripts/structure_annotation/pesto/run_pesto.sh
```

## DSSP stage

The DSSP entry point includes AF3 mmCIF-to-PDB conversion. It creates conversion
structures, residue maps, raw DSSP and normalized tables in
`data/structure_annotation/dssp/tmp/`. Only after all targets succeed does it
atomically publish these stable outputs:

```text
data/structure_annotation/dssp/
├── structures/   # standardized PDBs consumed by PeSTo
├── raw/          # raw mkdssp output
├── tables/       # per-protein and aggregate normalized tables
└── manifests/    # DSSP audit and provenance
```

The temporary directory is removed in `finally`. Conversion-only manifests,
residue maps and duplicate working PDBs therefore do not remain after the
stage. A failed run keeps the previously published output directories intact.

## PeSTo stage

PeSTo consumes `dssp/structures/` and the aggregate DSSP table. Its organized
output contract is:

```text
data/structure_annotation/pesto/
├── alignments/<HD type>/
├── manifests/{per_sequence,all}/
├── native/per_sequence/<protein>/
├── plots/<HD type>/
└── tables/
    ├── per_sequence/
    ├── per_hd_type/<HD type>/
    └── all/
```

Per-sequence tables retain all five PeSTo channels: protein, nucleic acid, ion,
ligand and lipid. The aggregate table is
`tables/all/pesto_all_residues.tsv`. HD summaries and alignments are grouped as
AaHD1, AaHD2, AbHD1 and AbHD2.

The stage validates and migrates outputs from the former flat PeSTo layout
before reusing them. Prediction receipts are rewritten only after all legacy
artifacts and checksums validate.
