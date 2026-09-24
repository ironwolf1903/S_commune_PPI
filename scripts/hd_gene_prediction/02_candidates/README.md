# Stage 02: candidates and neighborhoods

Stage 02 validates `manifests/01_miniprot.json`, reads passing alignments from
their per-contig stage-01 directories, and applies the established constrained
candidate and neighborhood grouping algorithms. It creates neither genomic
windows nor FASTA subsequences.

Candidate grouping remains scaffold/strand aware and retains singleton
alignments. Its anti-bridging bounds prevent a transitive chain from silently
creating an over-broad locus. Neighborhood selection is record-local: clipped
records retain all neighborhoods, full-scaffold `mat_Aa` selects the leftmost,
and full-scaffold `mat_Ab` selects the rightmost. Candidate and neighborhood
counts remain distinct.

After neighborhood selection, optional `sublocus_reassignment.enabled`
classifies each selected neighborhood independently. The vote counts unique
query IDs beginning with `Aa` and `Ab`; duplicate alignment rows do not add
votes. Coprinopsis/Coprinus and every other outgroup are recorded and warned
about but never enter either count. Aa-majority neighborhoods become `mat_Aa`,
Ab-majority neighborhoods become `mat_Ab`, and a tie preserves the original
extraction locus with an ambiguity warning. Because the unit is the selected
neighborhood rather than the scaffold, two neighborhoods on one scaffold can
resolve differently.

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
