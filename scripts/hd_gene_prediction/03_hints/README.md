# Stage 03: minimal structural evidence

Stage 03 converts already selected Miniprot alignments into a deliberately
small AUGUSTUS evidence vocabulary:

```text
selected Miniprot alignments -> CDSpart + intron [+ strict start]
```

It neither rescales protein evidence into priority bins nor emits donor,
acceptor, stop, genicpart, or irpart features. Candidate and neighborhood
identity remain authoritative from Stage 02.

Each selected candidate ranks its passing parent alignments by the weighted
mean of Miniprot identity and query coverage (both 0–1 fractions):

```text
selection_score = (identity_weight × identity + coverage_weight × query_coverage)
                  / (identity_weight + coverage_weight)
```

Aa and Ab independently choose `mode: fixed_top_n` or `mode: adaptive_bins`
under `hints.selection`. Fixed mode always retains at most `top_n`. Adaptive
mode compares the single best-ranked parent's identity and coverage against the
configured bins in list order; both minima must be met, and the first matching
bin supplies the candidate's parent limit. The final bin must be a zero/zero
catch-all. `top_n` remains a hard ceiling for every adaptive bin.

The production adaptive bins retain one parent at identity ≥0.90 and coverage
≥0.95, two at ≥0.70/≥0.85, three at ≥0.50/≥0.70, and otherwise at
most five. Thus a 93%-identity, 100%-coverage best parent emits one alignment
group. This only changes the number of retained groups; it does not perform
splice-chain concordance filtering.

Weights must be finite and nonnegative, with a positive sum; they are
normalized, so `0.7/0.3` and `70/30` are equivalent. `top_n` and every bin cap
are positive integers. Missing identity contributes zero. Exact score ties use
fewer stops, fewer frameshifts, higher identity, higher coverage, longer
aligned query, higher raw alignment score, then alignment ID for deterministic
ordering. Stage-01 alignment filtering is unchanged and applies before this
selection.

The cap is **per candidate**, not per region/neighborhood: HD1 and HD2 candidates
do not compete for a shared quota. The settings follow the **inferred** sublocus
from Stage 02, including Aa→Ab and Ab→Aa reassignment. Stage 02 still uses all
of its selected neighborhood's distinct Aa/Ab reference IDs for the original
majority vote; duplicates do not add votes, outgroups do not vote, and ties or
no in-group support retain the original label. Top-N hint selection never
reclassifies candidates or feeds back into that vote. Multiple neighborhoods
on problematic scaffolds retain their independent assignments.

For a Stage-02 fragmented-alignment rescue, the best parent from every recorded
component is retained when the hard `top_n` ceiling allows it, even when an
adaptive bin would otherwise choose fewer parents. Remaining slots are filled
by global rank. The components share a candidate ID only. Every parent keeps a
distinct AUGUSTUS `grp`, so the rescue neither turns them into one alignment
nor emits an intron between them.

The selection score is diagnostic only: it does not introduce hint priorities,
extrinsic score classes, or new AUGUSTUS bonuses. Frameshift/phase and strict
start-codon checks still apply to every chosen alignment.

## Hint rules

- Every retained CDS block becomes a strand-preserving `CDSpart` feature.
  Native Miniprot phase is retained only for an alignment without a frameshift;
  otherwise phase is `.` because the alignment can locate the gene without
  reliably defining its reading frame.
- With `hints.introns: true`, each gap between adjacent genomic CDS blocks from
  the same coherent parent becomes one exact `intron` only when its length is
  at least `hints.minimum_intron_length_bp`. The default of 40 bp omits gaps of
  39 bp or shorter before AUGUSTUS receives them. Touching, overlapping, or
  shorter blocks do not invent an intron. The coordinate conversion is the
  same on both strands because GFF3 always records ascending genomic bounds.
- With `hints.start_codon.enabled: true`, `start` is emitted only when the query
  begins at amino acid 1, its first residue is methionine, the genomic codon in
  the oriented frame is `ATG`, the selected alignment is high-confidence, the
  first CDS phase is compatible, and no frameshift or immediate disruption is
  present. Failure omits the feature and records a reason in
  `start_hint_diagnostics.tsv`.

Internal coordinates are zero-based half-open. GFF3 output is one-based
inclusive. Clipped records are bounded by the available sequence; no invented
flanking sequence or adaptive boundary projection is used.

## Configuration

```yaml
pipeline:
  output_root: /path/to/hd_gene_prediction
upstream:
  candidates_manifest: /path/to/02_candidates.json
hints:
  selection:
    mat_Aa:
      mode: adaptive_bins
      top_n: 7
      identity_weight: 0.5
      coverage_weight: 0.5
      adaptive_bins:
        - {name: high, minimum_identity: 0.90, minimum_query_coverage: 0.95, maximum_parents: 1}
        - {name: medium, minimum_identity: 0.70, minimum_query_coverage: 0.85, maximum_parents: 2}
        - {name: moderate, minimum_identity: 0.50, minimum_query_coverage: 0.70, maximum_parents: 3}
        - {name: fallback, minimum_identity: 0.0, minimum_query_coverage: 0.0, maximum_parents: 5}
    mat_Ab:
      mode: fixed_top_n
      top_n: 7
      identity_weight: 0.5
      coverage_weight: 0.5
      adaptive_bins:
        - {name: high, minimum_identity: 0.90, minimum_query_coverage: 0.95, maximum_parents: 1}
        - {name: medium, minimum_identity: 0.70, minimum_query_coverage: 0.85, maximum_parents: 2}
        - {name: moderate, minimum_identity: 0.50, minimum_query_coverage: 0.70, maximum_parents: 3}
        - {name: fallback, minimum_identity: 0.0, minimum_query_coverage: 0.0, maximum_parents: 5}
  introns: true
  minimum_intron_length_bp: 40
  start_codon:
    enabled: false
execution:
  total_cpus: null
  maximum_parallel_work_units: null
  fail_fast: false
  overwrite: false
  resume: true
logging:
  level: INFO
```

Configuration loading is strict. Removed hint classes and priority settings
are errors rather than ignored compatibility aliases.

## Outputs

Each nonempty record can contain:

- `hints.gff3` and `hints.tsv`;
- `candidate_metadata.tsv`;
- `alignment_hint_ranking.tsv` (including selection score, rank, mode, matched
  bin, applied parent limit, hard top-N ceiling, selected flag and exclusion
  reason; the original evidence score is retained);
- `start_hint_diagnostics.tsv`.

The tables are also aggregated under `summaries/`. Resume signatures include
the relevant hint configuration, selected evidence, query/genomic sequence,
and input hashes, so changing either locus's mode, bins, top-N ceiling, weights,
the minimum intron length, or intron/start behavior invalidates reuse. Stage 04 reads the
selected rankings for its plots;
its fixed visual cap of five alignments per candidate does not limit the number
of parents actually submitted as hints.

Stage 03 also writes candidate-level evidence QC under `summaries/`:

- `candidate_evidence_qc.tsv` reports mean and median identity/coverage across
  all passing candidate parents and the selected top-N subset, parent counts,
  frameshift/stop-free fractions, exact intron support, and whole splice-chain
  concordance for every selected candidate;
- `locus_evidence_summary.tsv` aggregates those metrics for `mat_Aa`, `mat_Ab`,
  and all candidates;
- `qc/03_hints/` contains identity/coverage distributions, an explicit view of
  best-hit adaptive-bin selection and selected parent counts, parent-evidence
  counts, and splice-chain/junction concordance plots. Every count-based panel
  reports its plotted sample size as `n=`. Junction-level multi-parent
  concordance is calculated only where at least two intron-bearing parents were
  selected; intentional one-parent adaptive-bin cases are reported separately
  as `single parent`, not mis-scored as 0% concordance. Plot colors use a
  colorblind-safe blue (`mat_Aa`) and vermillion (`mat_Ab`) palette.

Run locally with:

```bash
python scripts/hd_gene_prediction/03_hints/build_hints.py \
  --config configs/hd_gene_prediction/stage_yamls/hints.yaml
```

Submit the fixed wrapper with:

```bash
sbatch scripts/hd_gene_prediction/03_hints/run_hints.sh
```
