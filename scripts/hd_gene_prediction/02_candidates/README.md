# Stage 02: candidates and neighborhoods

Stage 02 validates `manifests/01_miniprot.json`, reads passing alignments from
their per-contig stage-01 directories, and applies the established constrained
candidate and neighborhood grouping algorithms. It creates neither genomic
windows nor FASTA subsequences.

Candidate grouping remains scaffold/strand aware and retains singleton
alignments. Its genomic span and single-alignment expansion bounds prevent a
transitive chain from silently creating an over-broad locus. The optional
distinct-query bound is disabled in the production configuration because the
number of reference hits grows with the reference library and is not a genomic
gene boundary. Neighborhood selection is record-local: clipped
records retain all neighborhoods, full-scaffold `mat_Aa` selects the leftmost,
and full-scaffold `mat_Ab` selects the rightmost. Candidate and neighborhood
counts remain distinct.

The narrow fragmented-alignment rescue joins only explicitly allowed,
strand-ordered query fragments at the candidate level. It preserves the exact
pre-rescue alignment components in `fragment_component_alignment_ids`; it does
not combine Miniprot parents or imply an intron across the rescued gap.

After neighborhood selection, optional `sublocus_reassignment.enabled`
classifies each selected neighborhood independently. The vote counts unique
query IDs beginning with `Aa`, `Ab`, `ExtAa`, or `ExtAb`; duplicate alignment
rows do not add votes. `ExtAa` and `ExtAb` are extended Schizophyllum reference
sets for their named sublocus, not outgroups. Coprinopsis/Coprinus and every
other outgroup are recorded and warned about but never enter either count.
Aa-majority neighborhoods become `mat_Aa`, Ab-majority neighborhoods become
`mat_Ab`, and a tie preserves the original extraction locus with an ambiguity
warning. Because the unit is the selected neighborhood rather than the
scaffold, two neighborhoods on one scaffold can resolve differently.

`original_sublocus`, `inferred_sublocus`, and `reassigned` are propagated as
candidate metadata; the original label remains provenance only after a
successful reassignment. The per-record and global
`sublocus_reassignment.tsv` additionally lists Aa, Ab, and outgroup IDs and
counts.

```bash
python scripts/hd_gene_prediction/02_candidates/build_candidates.py \
  --config configs/hd_gene_prediction/stage_yamls/candidates.yaml
sbatch scripts/hd_gene_prediction/02_candidates/run_candidates.sh
```

Nonempty results are compact: `candidates.tsv` and `neighborhoods.tsv` under
`samples/<sample>/<locus>/<contig_key>/02_candidates/`. Empty results are valid
without placeholder tables. Status, configuration and passing-alignment
signatures, counts, alerts, and output hashes update the existing single
`contig_manifest.json` atomically. Global completion is recorded in
`manifests/02_candidates.json`.

Upstream hash verification, rejection of failed Stage-01 manifests, output
hashing, and resume verification are mandatory. The best parent alignment uses
the fixed deterministic order evidence score, query coverage, identity,
aligned query length, then alignment ID; these safeguards are no longer YAML
options. Candidate genes are always strand-specific, configured anti-bridging
bounds are always enforced, and neighborhoods may contain the opposing
orientations expected at real MAT loci. The stage version is part of the resume
signature so classification changes invalidate stale record outputs.
