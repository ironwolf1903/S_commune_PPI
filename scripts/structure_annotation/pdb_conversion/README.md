# AlphaFold 3 mmCIF to PDB conversion

AlphaFold 3 (AF3) predictions remain authoritative in mmCIF. This stage makes
one derived, validated legacy PDB per canonical prediction so DSSP, future
PeSTo, and HADDOCK consume exactly the same coordinates and identifiers.

## Selection and identity rules

Each configured `inputs.af3_output_dirs` is an AF3 batch output root. With the
default `conversion.process_top_ranked_only: true`, each direct child is one
job directory and only its directly contained `<job_name>_model.cif` is
selected. `seed-<seed>_sample-<n>/..._model.cif` descendants are never selected.
A configured directory containing a root-level model itself is also accepted
as one job directory. The structure ID removes only `_model.cif`; all other ID
tokens are retained. Duplicate IDs across roots fail before conversion.

Conversion uses Biopython `MMCIFParser` with author chain/residue identifiers
and `PDBIO`. If a CIF contains multiple coordinate models, only the first is
written and this is recorded in the manifest. Valid one-character PDB chain
IDs and residue numbers are preserved. An incompatible chain ID is assigned a
deterministic unused alphanumeric PDB ID, never collapsed onto another chain,
and every residue records the explicit old/new IDs. Residues are not otherwise
renumbered. Sequence indices start at one independently in each protein chain.

The program refuses structures that exceed legacy PDB chain, residue-number,
or atom/TER serial limits. It also requires finite coordinates, at least one
`ATOM` record, one model, one non-empty chain, and identical protein-residue
counts before and after conversion. Coordinates, atoms, and geometry are not
rebuilt or relaxed. A SHA-256 comparison checks that the source CIF did not
change during conversion.

## Configuration, outputs, and resume policy

Both stages use [`configs/structure_annotation.yaml`](../../../configs/structure_annotation.yaml).
Its schema is strict: missing and unknown keys fail. Add every AF3 batch root
to `inputs.af3_output_dirs`. Output paths are configured under `paths`.

Outputs are:

- `paths.pdb_output_dir/<structure_id>.pdb`
- `paths.pdb_manifest_dir/pdb_conversion_manifest.tsv`
- `paths.pdb_manifest_dir/pdb_residue_mapping.tsv`

The conversion manifest includes SHA-256 checksums for both the authoritative
input CIF and derived PDB. The residue map connects CIF chain/number/insertion code to PDB
chain/number/insertion code and a per-chain sequence index. With
`conversion.overwrite: false`, a complete existing PDB is parsed and validated
then reported as `skipped_existing`; an invalid file fails and is not replaced.
Outputs and manifests use atomic replacement. No AF3 directory or CIF is
modified or deleted.

## Environment and execution

The existing `ScPPIenv` must provide Python, PyYAML, and Biopython. Submit the
fixed, no-argument CPU job from the repository root:

```bash
sbatch scripts/structure_annotation/pdb_conversion/run_pdb_conversion.sh
```

It requests 1 CPU, 4 GiB, and 2 hours on `biohpc_gen_normal`, with no GPU and
no AF3 container. The log reports the stage, timestamps, host, Slurm job ID,
CPU allocation, config, environment, Python, and discovered/converted/skipped/
failed counts.
