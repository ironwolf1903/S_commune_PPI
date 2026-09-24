# Allele definition

This utility assigns *Schizophyllum commune* mating-type `mat_Aa` and
`mat_Ab` allele identities from the current pooled embedding clusters. It does
not contain an allele-to-cluster lookup: known signatures are reconstructed on
every run by exactly joining the curated reference proteins in `sources.tsv`
to `cluster_assignments.tsv`.

## Biological model

`sources.tsv` is the authoritative reference mapping. Its `Protein_header` is
joined exactly (apart from leading/trailing whitespace) to the clustering
`protein_id`. `A-alpha`/`A-beta` are normalized to `mat_Aa`/`mat_Ab`, and
`HD_type` 1/2 to `HD1`/`HD2`. Unknown values, missing reference joins,
duplicate joins, biological-class conflicts, noise references, and signature
collisions are retained in the audits. Noise or ambiguous reference
signatures are never used for automatic known-allele assignment.

An allele is a genomic sublocus instance, not an individual protein. The
grouping key is:

```text
sample + inferred_sublocus + existing_instance_suffix
```

The existing instance suffix is the terminal `tiN` or `aiN` on the strain
token; it is empty for a simple sample. All configured FASTAs form one logical
prediction dataset before grouping, joining, collision checking, and
assignment. The original FASTA path is retained for every protein.

An instance may contain several HD1 and/or HD2 genes. Its signature is the
sorted set of clusters for each type, for example:

```text
HD1:3,7,11|HD2:18,24
```

A complete non-noise signature is matched only against the same sublocus. One
exact consistent reference match yields that known allele. A reference
signature shared by multiple known alleles is ambiguous and remains
unassigned. Unmatched eligible signatures receive deterministic provisional
IDs by lexicographically sorting unique signatures separately within Aa and
Ab (`AaNOVEL001`, `AbNOVEL001`, ...). Thus the same novel signature in several
strains receives the same ID.

## Configuration

Normal execution is fully controlled by
[`configs/allele_definition.yaml`](../../configs/allele_definition.yaml). The
schema is strict: unknown keys are rejected.

```yaml
inputs:
  cluster_assignments: /path/to/cluster_assignments.tsv
  sources: /path/to/sources.tsv
  fastas:
    - /path/to/mat_Aa.renamed.faa
    - /path/to/mat_Ab.renamed.faa

output:
  directory: /path/to/allele_definition
  write_combined_fasta: true
  write_sublocus_fastas: true

allele_assignment:
  require_complete_signature: true
  reject_noise_for_assignment: true
  novel_prefix:
    mat_Aa: AaNOVEL
    mat_Ab: AbNOVEL
  novel_number_width: 3

validation:
  fail_on_missing_prediction_cluster_assignment: true
  fail_on_missing_reference_cluster_assignment: true
  fail_on_reference_class_conflict: true
  fail_on_duplicate_protein_id: true
  fail_on_final_id_collision: true

execution:
  overwrite: false
  resume: false

logging:
  level: INFO
```

Fields:

- `inputs.cluster_assignments`: clustering TSV with `protein_id`,
  `dataset_name`, `role`, `biological_class`, `cluster_label`, and `is_noise`.
- `inputs.sources`: the one curated `sources.tsv`; no second reference lookup
  is needed.
- `inputs.fastas`: a **list of one or more** allele-unassigned FASTAs. Separate
  Aa and Ab files are supported and are the production configuration.
- `output.directory`: destination for every new table, summary, and FASTA.
- `output.write_combined_fasta`: write `allele_assigned_all.faa`.
- `output.write_sublocus_fastas`: write the separate Aa and Ab FASTAs.
- `allele_assignment.require_complete_signature`: when true, an instance
  lacking HD1 or HD2 stays unresolved; when false it may receive a provisional
  novel ID (it cannot match an incomplete reference).
- `allele_assignment.reject_noise_for_assignment`: when true, any noise
  protein makes the instance `unresolved_noise`; reference noise is always
  excluded. Setting false permits an explicit exploratory provisional match.
- `allele_assignment.novel_prefix.mat_Aa` / `.mat_Ab`: visible provisional-ID
  namespaces. Each must begin with `Aa` or `Ab`, respectively.
- `allele_assignment.novel_number_width`: zero-padding width.
- `validation.fail_on_missing_prediction_cluster_assignment`: make missing
  prediction joins block FASTA output.
- `validation.fail_on_missing_reference_cluster_assignment`: make missing
  curated-reference joins blocking.
- `validation.fail_on_reference_class_conflict`: make source-versus-cluster
  class disagreements blocking.
- `validation.fail_on_duplicate_protein_id`: make duplicate primary IDs across
  (or within) FASTAs blocking.
- `validation.fail_on_final_id_collision`: make renamed-ID collisions blocking.
- `execution.overwrite`: replace only this utility's named output files.
- `execution.resume`: return successfully without recomputation only when a
  completed run with the identical result-affecting resolved configuration
  exists (the `execution` switches themselves are ignored for this check). It
  is mutually exclusive with `overwrite`.
- `logging.level`: Python logging level such as `INFO` or `DEBUG`.

Relative paths are resolved from the YAML directory and the resolved absolute
configuration is written to the output directory.

## Running

Direct Python execution:

```bash
python scripts/allele_definition/define_alleles.py \
  --config configs/allele_definition.yaml
```

CPU-only Slurm execution (no additional arguments):

```bash
sbatch scripts/allele_definition/run_allele_definition.sh
```

The input FASTAs are never overwritten. For assigned records, only the initial
`Aax` or `Abx` token is replaced. Every later identifier component—including
HD type, predictor, gene/protein token, strain, `ti`/`ai`, strand `F`/`R`, and
accession—remains byte-for-byte identical. Unresolved record IDs remain
unchanged, and FASTA header descriptions are preserved.

## Outputs

- `reference_cluster_membership.tsv`: exact per-reference joins and normalized
  source fields.
- `reference_allele_signatures.tsv`: multi-gene known signatures and their
  consistency status.
- `gene_cluster_membership.tsv`: one row per prediction protein, including
  source-FASTA provenance.
- `gene_cluster_consistency.tsv`: one row per genomic sublocus instance and its
  assignment decision.
- `allele_catalog.tsv`: known and observed provisional alleles with instance
  and strain counts.
- `allele_assignment.tsv`: protein-level original-to-renamed ID map.
- `validation_issues.tsv`: all reported join, class, noise, duplicate, and
  collision issues with their blocking status.
- `allele_assigned_all.faa`: optional combined assigned FASTA.
- `matAa_allele_assigned.faa`, `matAb_allele_assigned.faa`: optional separate
  sublocus FASTAs.
- `run_summary.json`: reference, FASTA, instance, assignment, unresolved, and
  validation counts.
- `run_config.resolved.yaml`: exact absolute paths and settings used.

When strict validation fails, all audit TSVs, the resolved configuration, and
the failure summary are written, but assigned FASTAs are withheld.
