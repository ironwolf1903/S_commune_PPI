# Stage 03: candidate metadata and optional AUGUSTUS evidence

Stage 03 reads accepted stage-01 parent alignments and selected stage-02
candidates. It does not run an external program. For every selected candidate
it deterministically calculates strand-aware terminal expansion and writes
`candidate_metadata.tsv`. This table—not a GFF feature—is the contract consumed
by stage 04. It contains the core and expanded zero-based half-open intervals,
strand, score, parent alignment IDs, support count, and expansion diagnostics.

```text
miniprot evidence -> stage-02 candidate -> stage-03 candidate metadata
                                      \-> optional AUGUSTUS hints.gff3
```

Turning any hint type off leaves candidate metadata unchanged.

## Independent hint controls

- `alignments.enabled` controls `CDSpart`. `alignments.use` is `all` or a
  positive integer. Ranking is by fewer internal stops, fewer frameshifts,
  higher identity, higher query coverage, longer aligned query, higher optional
  alignment score, then stable parent ID. All CDS children of one selected
  parent retain one parent-specific `grp`; different parents never share one.
  Values such as `"3"`, floats, zero, and negative integers are rejected.
- `intron.enabled` controls exact gaps between consecutive CDS blocks from the
  same selected parent. It never bridges parents.
- `genicpart.enabled` controls candidate occupancy evidence. `expanded_only`
  emits one expanded-interval hint at the unchanged candidate score.
  `core_and_expanded` emits a full-score core and an expanded hint scored as
  `core_score * expanded_score_fraction`.
- `irpart.enabled` controls inferred intergenic evidence after expansion.
  `irpart` receives conservative extrinsic bonuses because absence of a gene is
  inferred, whereas `CDSpart` and candidate occupancy are protein-supported.

Adaptive expansion is configured separately from `genicpart`, so expansion and
candidate identity exist even when no genicpart is emitted. Query and genomic
coordinates are zero-based half-open internally; GFF3 is rendered one-based
inclusive. Missing N residues use the minimum reliable query start and missing
C residues use each query's own length minus its maximum reliable query end.
Biological N/C requests map to genomic left/right according to strand.

## Outputs

Each contig may contain:

- `hints.gff3` and optional `hints.tsv`;
- `candidate_metadata.tsv` (authoritative candidates);
- `alignment_hint_ranking.tsv`.

`alignment_hint_ranking.tsv` proves the selection for every parent. It records
the configured `alignments.use`, parent rank, selected state, identity,
coverage, frameshifts, internal stops, aligned length, available/selected
parent counts, and the numbers of emitted CDSpart and intron hints. Thus a
top-N choice is directly auditable against the `grp` values in `hints.gff3`.

The two audit tables are also aggregated under `summaries/`. GFF source `P`,
feature names, the 0–1 score scale, three bases per amino acid, proportional
gap competition, exact-duplicate removal, and overlap clipping are internal
contracts rather than fake YAML options.

Run locally with:

```bash
python src/hd_gene_prediction/03_hints/build_hints.py \
  --config configs/hd_gene_prediction/hints.yaml
```

Configuration loading is strict. Obsolete names such as
`alignment_selection`, `intron_hints`, `intergenic`, or candidate-level
`output.include_*` are rejected rather than silently ignored.
