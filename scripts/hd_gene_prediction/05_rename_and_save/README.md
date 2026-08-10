# Stage 05: consolidate, rename, and save final HD proteins

Before final naming, `consolidate_instances.py` reconstructs physical genomic
groups through the exact provenance chain `Stage-04 candidate_ids` -> Stage-02
`candidates.tsv.query_ids` -> Stage-02 `neighborhoods.tsv`. Unique query IDs
beginning with `Aa` or `Ab` determine the inferred sublocus by simple majority.
The original extraction locus is diagnostic only; sequence similarity, HMM
scores, and protein length never affect this assignment.

Samples containing at most one Aa group and at most one Ab group bypass
instance reconstruction and retain their ordinary strain name. For complex
samples, `ti` means a uniquely determined Aa+Ab pairing on one scaffold. `ai` is a
deterministic bookkeeping pairing and is **not** evidence of biological phase
or nuclear identity. Partial `ai` instances retain a group whose opposite
sublocus was not recovered. Multiple instances per sample are intentionally
preserved. Equal query counts are placed in the ambiguous TSV/FASTA review
outputs and are not automatically paired.

Run cleanup before the existing renamer:

```bash
python src/hd_gene_prediction/05_rename_and_save/consolidate_instances.py \
  --config configs/hd_gene_prediction/consolidate_instances.yaml
```

Cleanup writes `final_HD_all.cleaned.faa`,
`ambiguous_sublocus_review.faa`, `genomic_group_assignments.tsv`,
`locus_instance_assignments.tsv`, and `ambiguous_sublocus_groups.tsv`.
Candidate audit coordinates retain the Stage-02 zero-based, half-open
convention. The renamer reads the cleaned FASTA and qualifies the canonical
strain with the instance suffix directly, for example `ScJCM22674ti1` (never
`ScJCM22674_ti1`). The audit report retains separate base-strain,
instance-type, instance-number, suffix, and final-strain fields.

The final rename step reads one configured consolidated FASTA, validates every
standardized header, and exports unchanged protein sequences to:

```text
<repository>/matAa/mat_Aa.renamed.faa
<repository>/matAb/mat_Ab.renamed.faa
<repository>/rename_report.tsv
```

It does not predict genes, run HMMs, infer alleles, filter proteins, or alter
HD1/HD2 assignments.

## Identifier grammar

For a Stage-04 sample represented by an accession, the identifier is:

```text
<Aax|Abx>_<HD1|HD2>_pred_<source>_<gN>_<pN>_<strain>_<F|R>_<sample>
```

`mat_Aa` maps to `Aax`, `mat_Ab` to `Abx`, `+` to `F`, and `-` to `R`.
Protein and gene suffixes `.aug.protein.N` and `.aug.gene.N` become `pN` and
`gN` independently. Example:

```text
Abx_HD1_pred_augustus_g1832_p1832_ScJCM22674_R_GCA_001599475
```

When `sample=` already contains a strain such as `ScBN26`, no accession is
invented and the redundant trailing sample component is omitted:

```text
Abx_HD1_pred_augustus_g1832_p1832_ScBN26_R
```

## Strain normalization and lookup behavior

Strains are trimmed, all internal whitespace is removed, and exactly one `Sc`
prefix is ensured. Characters outside letters, digits, `.`, `-`, and `_` are
then replaced deterministically with `_`. Whitespace is never converted to an
underscore.

```text
JCM 22674 -> ScJCM22674
MG53      -> ScMG53
NL-1724   -> ScNL-1724
ScTJ1441  -> ScTJ1441
ScBN26    -> ScBN26
```

Known accessions resolve through the TSV. A non-accession sample is treated as
an already supplied strain. An accession absent from the lookup is retained as
an explicit fallback and receives `lookup_accession_unresolved` in the report.
Unused lookup mappings and exact duplicate lookup rows are valid. Conflicting
accession-to-strain mappings remain fatal.

## Validation and atomic installation

All records, shortened IDs, and final-ID collisions are validated before any
output is installed. Identical duplicate IDs with identical sequences produce
one FASTA record and a report warning; different sequences under the same final
ID are fatal. Existing outputs are preserved on failed installation.

Run locally:

```bash
python src/hd_gene_prediction/05_rename_and_save/run_rename_and_save.py \
  --config configs/hd_gene_prediction/rename_and_save.yaml
```

Submit on LRZ:

```bash
sbatch src/hd_gene_prediction/05_rename_and_save/run_rename_and_save.sh
```
