# Structure annotation

This module establishes one traceable PDB representation for structural tools
while retaining every original AlphaFold 3 mmCIF as the authoritative raw
prediction.

```text
AF3 *_model.cif
    ↓
PDB conversion
    ↓
standardized *.pdb
    ↓
DSSP
    ↓
per-residue secondary-structure TSV
    ↓
[future PeSTo]
    ↓
[future integrated interface analysis / HADDOCK]
```

Only conversion and DSSP are implemented. PeSTo and integrated interface
analysis are deliberately out of scope for this version.

## Shared configuration and data layout

[`configs/structure_annotation.yaml`](../../configs/structure_annotation.yaml)
is the single strict configuration for both stages. It lists one or more AF3
output roots, all derived output directories, overwrite policies, `mkdssp`,
validation failure policies, and logging level. Unknown or missing keys fail.

```text
data/structure_annotation/
├── pdb/
│   ├── structures/
│   └── manifests/
└── dssp/
    ├── raw/
    ├── tables/
    └── manifests/
```

AF3's top-ranked root-level `<job_name>_model.cif` is canonical. Seed/sample
models are ignored by the default policy. The conversion manifest records
source and derived paths, SHA-256 checksums, counts, status, mapping need, and
notes; the residue
mapping preserves the exact CIF↔PDB identity needed by DSSP and future PeSTo/
HADDOCK joins. See the [conversion details](pdb_conversion/README.md) and
[DSSP details](dssp/README.md).

## Stage order

Submit from the repository root after AF3 inference completes:

```bash
sbatch scripts/structure_annotation/pdb_conversion/run_pdb_conversion.sh
```

After that job succeeds, submit:

```bash
sbatch scripts/structure_annotation/dssp/run_dssp.sh
```

The stages remain explicit; DSSP does not start conversion. Both wrappers are
standalone, CPU-only, accept no arguments, and use the fixed shared YAML. The
conversion job activates existing `ScPPIenv`. DSSP activates its dedicated
`dssp` environment; its one-time creation command is documented in the DSSP
README. Normal operation does not run pipeline Python on a login node.
