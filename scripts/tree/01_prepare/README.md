# 01 — Prepare assigned proteins and exact duplicates

Run through `00_pipeline/submit_pipeline.py`; the preparation job calls
`prepare_inputs.py --config configs/tree/pipeline.yaml`.

Inputs are `inputs.embedding_config`, `inputs.allele_assignments`, and the
optional `inputs.outgroups` TSV. Assigned protein names are joined to caches
using the exact original protein identifier, not approximate strain/header
matching. Empty allele assignments (noise, excluded or unresolved proteins)
do not become ingroup tips. `inputs.include_references` adds the reference
records from the generation configuration. `selection.subloci` selects Aα,
Aβ, or both, giving independent HD1/HD2 shards.

The active `preparation.region: full_length` uses the complete sequence and
complete contextual residue cache. The alternative `pre_homeodomain` uses
the explicitly generated slice FASTA/cache, never relabels full states as a
slice. External outgroups must be prepared for the selected region as well.

Under `<output>/01_prepare/`:

- `catalog.tsv`: every retained input record, original and assigned names,
  allele, HD class, role, full sequence, checksum, and cached H5 location.
- `leaves.tsv`: one stable sequence-hash tree tip per unique sequence/class.
- `deduplication.tsv`: every original member, its tip, allele-specific
  multiplicity, deterministic variant suffix, and short display label.
- `shards/<HD>/sequences.faa` and `leaves.tsv`: the alignment inputs.
- `summary.json`: source FASTA/metadata checksums and selection counts.

`preparation.deduplicate: true` merges **exact amino-acid sequences only**,
not matching prefixes or embedding similarity. It does not merge HD classes.
Identical sequences shared across alleles have one phylogenetic tip but keep
all allele memberships/labels in the audit. Variants within an allele remain
separate tips. `n` counts input protein records (predictions plus included
references), not unique strains; predicted/reference counts are also saved.
An outgroup identical to an ingroup is rejected, not silently merged/rooted.
