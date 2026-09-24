# Protein phylogenetic tree

This utility combines one or more protein FASTAs into one logical sequence
collection, validates it, performs one joint MAFFT alignment, and infers one
phylogeny from that alignment with IQ-TREE. MAFFT and IQ-TREE remain external
tools; the Python layer provides strict configuration, validation, provenance,
controlled output handling, and command auditing.

## Dedicated environment

Use the dedicated `iqtree` environment. The implementation uses PyYAML but not
Biopython, PyTorch, CUDA, DeepLoc2, or `ScPPIenv`. The complete one-command
environment setup is:

```bash
conda create -n iqtree -c conda-forge -c bioconda mafft iqtree pyyaml -y
```

Equivalently, if the environment was created with the minimal tool command:

```bash
conda create -n iqtree -c conda-forge -c bioconda mafft iqtree -y
conda install -n iqtree -c conda-forge pyyaml -y
```

Activate and validate it:

```bash
conda activate iqtree
mafft --version
iqtree2 --version
```

Some Bioconda builds expose only `iqtree`; in that case use
`iqtree --version`. With `iqtree.executable: auto`, the pipeline searches for
`iqtree2` first and then `iqtree`.

## Configuration

Normal execution is entirely controlled by
[`configs/tree.yaml`](../../configs/tree.yaml). The schema rejects unknown
keys.

```yaml
inputs:
  fastas:
    - /path/to/matAa_allele_assigned.faa
    - /path/to/matAb_allele_assigned.faa

output:
  directory: /path/to/tree_output
  prefix: hd_tree

mafft:
  executable: mafft
  mode: auto

iqtree:
  executable: auto
  model: MFP
  bootstrap_replicates: 1000
  alrt_replicates: 1000
  threads: AUTO

validation:
  fail_on_duplicate_ids: true
  minimum_sequences: 3

execution:
  overwrite: false

logging:
  level: INFO
```

Fields:

- `inputs.fastas`: a list of one or more protein FASTAs. Files are processed
  in YAML order and records in their original FASTA order. Every record from
  every file is included in one combined FASTA and one MAFFT invocation.
- `output.directory`: analysis directory.
- `output.prefix`: safe filename/IQ-TREE prefix, such as `hd_tree`.
- `mafft.executable`: executable name or path.
- `mafft.mode`: currently `auto`, producing `mafft --auto INPUT`.
- `iqtree.executable`: executable name/path or `auto` (`iqtree2`, then
  `iqtree`).
- `iqtree.model`: non-empty model argument passed directly to `-m`; `MFP`
  invokes ModelFinder, while fixed models such as `Q.MAMMAL+F+R5` also work.
- `iqtree.bootstrap_replicates`: positive values add `-B N`; zero or `null`
  omits ultrafast bootstrap support.
- `iqtree.alrt_replicates`: positive values add `--alrt N`; zero or `null`
  omits SH-aLRT support.
- `iqtree.threads`: `AUTO` or a positive integer. Under Slurm, `AUTO` resolves
  to `SLURM_CPUS_PER_TASK`; explicit values are capped to that allocation.
  Outside Slurm, `AUTO` is passed to IQ-TREE.
- `validation.fail_on_duplicate_ids`: duplicate IDs are reported with their
  first and second source FASTAs and block the run when true. IDs are never
  renamed or silently deduplicated.
- `validation.minimum_sequences`: required number of unique sequence IDs;
  default 3.
- `execution.overwrite`: when false, any owned output causes a clear failure.
  When true, only the known files for this prefix plus `run_summary.json` and
  `run_config.resolved.yaml` are replaced; unrelated directory contents stay.
- `logging.level`: Python log level, such as `INFO` or `DEBUG`.

Relative paths resolve from the YAML directory. Protein characters include the
standard amino acids, common ambiguity/non-standard residue symbols, stop/gap
symbols, and `?`. Formatting whitespace is removed, but residue identities and
FASTA headers are otherwise preserved. Empty IDs, empty sequences, invalid
characters, empty FASTAs, and insufficient unique sequences fail validation.

## Running

Direct execution inside the activated environment:

```bash
python scripts/tree/build_tree.py --config configs/tree.yaml
```

Normal HPC execution requires no arguments:

```bash
sbatch scripts/tree/run_tree.sh
```

The wrapper activates `iqtree`, verifies both external tools, prints the start
time, hostname, Slurm allocation, active environment, Python, tool paths and
versions, and fixed config path, then launches the Python entry point.

## Pipeline and outputs

The combined FASTA is passed to `mafft --auto`; MAFFT stdout becomes the
alignment and stderr is retained separately. The alignment must contain the
same IDs/multiplicities as the input and all aligned sequences must have one
length. IQ-TREE runs only after this validation and receives the aligned FASTA,
never the unaligned input.

For prefix `hd_tree`, the output directory contains:

- `hd_tree.input.faa`: exact combined input in deterministic order.
- `hd_tree.sequence_manifest.tsv`: `sequence_id`, absolute `source_fasta`,
  `sequence_length_aa`, and one-based `input_order` for every record.
- `hd_tree.aligned.faa`: validated MAFFT alignment.
- `hd_tree.mafft.log`: MAFFT diagnostic stream.
- `hd_tree.iqtree.runner.log`: IQ-TREE console output captured by the wrapper.
- `hd_tree.treefile`: primary inferred tree.
- `hd_tree.iqtree`, `hd_tree.log`, `hd_tree.mldist`, `hd_tree.model.gz`,
  `hd_tree.splits.nex`, `hd_tree.contree`, and any other normal IQ-TREE files
  generated for the selected analysis are retained.
- `run_summary.json`: input counts/paths, duplicates, tool paths/versions and
  commands, return statuses, alignment count/length, support settings, resolved
  thread count, status, and primary tree path.
- `run_config.resolved.yaml`: absolute inputs/output plus the resolved tool
  paths and effective IQ-TREE thread setting.

External commands are logged exactly using argument arrays and `shell=False`.
MAFFT failure prevents IQ-TREE execution; malformed alignments fail before
IQ-TREE; and IQ-TREE failures retain its diagnostics and produce a failed run
summary.
