# Stage 05: rename and save final HD proteins

Stage 05 reads the authoritative Stage-04 `final/final_HD_all.faa` directly,
validates every standardized header, and exports unchanged protein sequences
to:

```text
<repository>/matAa/mat_Aa.renamed.faa
<repository>/matAb/mat_Ab.renamed.faa
<repository>/rename_report.tsv
<repository>/instance_assignments.tsv
```

Before identifier construction, it joins Stage-04 `candidate_ids` to the
completed Stage-02 manifest and its selected neighborhoods. One genomic
instance is the tuple `(sample, inferred_sublocus, canonical contig, selected
neighborhood)`. Multiple final HD1/HD2 proteins from that tuple remain one
instance. Final protein count is never used to classify sample complexity.

`inferred_sublocus` is mandatory and authoritative; `original_sublocus` and
the Stage-01 extraction folder never override it. Thus reassigned records use
their inferred Aax/Abx prefix and output directory.

## Simple and complex samples

A sample is simple when it contains at most one Aa genomic instance and at
most one Ab genomic instance, including partial `1+0` and `0+1` observations.
Simple samples retain an unsuffixed strain token. A sample is complex exactly
when either inferred sublocus contains more than one selected genomic
neighborhood.

For complex samples, an unambiguous Aa/Ab pair on the same canonical contig is
assigned `tiN`. When several groups share a contig, only mutual unique nearest
neighborhoods by genomic interval are paired. Remaining Aa and Ab groups are
sorted independently by contig, coordinates, neighborhood ID, and stable group
ID, then paired as `aiN`; unequal leftovers become singleton `aiN` groups. One
counter is shared, so `ti1`, `ti2`, `ai3` is possible. Every protein in one
genomic group inherits the same label.

Explicit `contig=` metadata is preserved completely. If absent, Stage 05 strips
only anchored `__r<digits>__<hash>` and terminal `_start-end` suffixes from the
work-unit/record key. It never splits contig identifiers at underscores.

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

For a complex sample, the group label is appended directly to the normalized
strain without an underscore:

```text
Abx_HD2_pred_augustus_g290_p290_ScJCM22674ti1_F_SAMN19768580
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
Unused lookup mappings, CRLF input, strain names containing spaces, and exact
duplicate lookup rows are valid. Conflicting accession-to-strain mappings are
fatal.

## Validation and atomic installation

All records, shortened IDs, and final-ID collisions are validated before any
output is installed. The group-level `instance_assignments.tsv` records counts,
coordinates, pairing basis, partner, and final strain token;
`rename_report.tsv` maps every protein to that group and final ID. Every
proposed final ID must be unique, even if two colliding records have identical
sequences. Collisions are fatal with full group provenance, and existing
outputs are preserved on failed installation.

The externally visible filenames and identifier grammar are unchanged. Stage
05 now also writes `manifests/05_rename_and_save.json` with its input/output
hashes and resolved configuration, using the same provenance architecture as
the preceding stages.

Run locally:

```bash
python scripts/hd_gene_prediction/05_rename_and_save/run_rename_and_save.py \
  --config configs/hd_gene_prediction/stage_yamls/rename_and_save.yaml
```

Submit on LRZ:

```bash
sbatch scripts/hd_gene_prediction/05_rename_and_save/run_rename_and_save.sh
```
