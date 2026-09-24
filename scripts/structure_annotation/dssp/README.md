# DSSP secondary-structure annotation

This stage runs DSSP only on the standardized PDB files from the conversion
stage. It never reads AF3 mmCIF directly and never invokes conversion.

## Dedicated environment

The conda-forge package is named `dssp` and provides `mkdssp`. Create the
dedicated environment once (not inside a batch job):

```bash
conda create -n dssp -c conda-forge \
    python pyyaml biopython dssp -y
```

The wrapper activates exactly `dssp`, requires `mkdssp`, checks
`mkdssp --help`, and logs the resolved executable and version. The Python
runner queries `mkdssp --version`; DSSP 4+ is invoked with
`--output-format=dssp <input.pdb>`, while older releases use their stdout DSSP
syntax. This avoids depending on the modern annotated-mmCIF default.

## Outputs and mapping

For every `<structure_id>.pdb`, the stage writes:

- `paths.dssp_raw_dir/<structure_id>.dssp`, preserving native DSSP-format text;
- `paths.dssp_table_dir/<structure_id>.dssp.tsv`, a normalized residue table;
- aggregate `paths.dssp_table_dir/dssp_all_residues.tsv`;
- `paths.dssp_manifest_dir/dssp_manifest.tsv`.

Normalized fields are structure/chain/residue/insertion identity,
`sequence_index`, amino acid, raw DSSP code, simplified class, absolute and
relative accessibility, phi, and psi. The join uses structure ID plus PDB
chain ID, residue number, and insertion code from
`pdb_residue_mapping.tsv`; sequence positions are never re-inferred. DSSP may
legitimately omit residues it cannot assign. Those residues are not fabricated
and their count/identity is reported in the manifest notes.

Relative accessibility is absolute DSSP ASA divided by the Sander/Rost
maximum ASA values exposed by Biopython's `Sander` table and capped at 1.0.
Unknown/noncanonical amino acids retain absolute ASA and receive an empty
relative value.

Raw DSSP codes are retained. Simplified classes are:

- `H`, `G`, `I` → `helix`
- `E`, `B` → `strand`
- `T`, `S`, blank/`-`, `P` (PPII where emitted), and all other codes → `coil`

With `dssp.overwrite: false`, both raw and normalized outputs must exist to
resume; they are validated and marked `skipped_existing`. A partial pair fails
without destroying either file. Failed commands never create a successful
normalized table.

## Run

After the conversion Slurm job has succeeded:

```bash
sbatch scripts/structure_annotation/dssp/run_dssp.sh
```

The fixed wrapper accepts no arguments, fails when standardized PDBs are
absent, and requests 1 CPU, 4 GiB, and 2 hours on `biohpc_gen_normal` with no
GPU. It reports discovered, newly annotated, skipped, and failed counts.
