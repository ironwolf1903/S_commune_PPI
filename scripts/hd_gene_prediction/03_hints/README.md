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
candidate identity exist even when no genicpart is emitted. All passing member
alignments remain support provenance, but one complete parent alignment—not a
CDS child and not the most extreme terminal coordinate—controls both boundary
projections. Reliable alignments are filtered first using the existing evidence
score, coverage, identity, and PASS requirements. The representative is then
ranked by fewer stops, fewer frameshifts, a configurable
`identity_weight * identity + query_coverage_weight * query_coverage`
composite, longer aligned query, higher alignment score, and stable ID. The
production weights are 0.5/0.5 and must sum to 1.0. Thus a weak cross-hit
reaching query position 1 cannot suppress expansion from a stronger parent.

Query and genomic coordinates are zero-based half-open internally and in the
explicitly suffixed expansion-audit columns; GFF3 alone is rendered one-based
inclusive. For representative query length `L`, start `q_s` and exclusive end
`q_e`:

```text
missing_N_aa = q_s
missing_C_aa = L - q_e
x = missing_terminal_aa / L
f(x) = (1 - exp(-k*x)) / (1 - exp(-k))
intron_allowance = I_max * f(x)
projection = 3 * missing_terminal_aa + boundary_uncertainty + intron_allowance
capped_projection = min(ceil(projection), maximum_expansion_bp)
```

The smooth function is monotonic, satisfies `f(0)=0` and `f(1)=1`, and models
bounded genomic uncertainty rather than an actual intron count.
`dynamic_intron_allowance.maximum_bp` caps only the uncertainty component;
`maximum_expansion_bp` caps coding, boundary, and intronic projection distance
together. Each projection starts at the same representative alignment's exact
CDS span used with its query coordinates: plus-strand N/C use CDS start/end;
minus-strand N/C use CDS end/start. It is never subtracted from or added to the
aggregated Stage-02 core directly.

The representative-projected interval is unioned with the Stage-02 core. Only
the portion of a predicted boundary lying outside that existing core becomes a
new expansion request. A projection contained by the core requests zero new
bases. Contig clipping and internal neighbor competition operate on these
beyond-core requests, so sequence already covered by another candidate-member
alignment is never counted twice.

## Outputs

Each contig may contain:

- `hints.gff3` and optional `hints.tsv`;
- `candidate_metadata.tsv` (authoritative candidates);
- `alignment_hint_ranking.tsv`;
- expansion diagnostics, aggregated as
  `summaries/adaptive_expansion_audit.tsv`.

The expansion audit identifies the representative parent/query, identity,
coverage, composite score and exact genomic CDS span. For both termini it
separately reports the uncapped/capped projection, representative anchor,
predicted and core boundaries, beyond-core request, allocated extension, final
boundary, maximum-distance cap, contig-edge clipping, and competition reason.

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
python scripts/hd_gene_prediction/03_hints/build_hints.py \
  --config configs/hd_gene_prediction/stage_yamls/hints.yaml
```

Configuration loading is strict. Obsolete names such as
`alignment_selection`, `intron_hints`, `intergenic`, or candidate-level
`output.include_*` are rejected rather than silently ignored.
