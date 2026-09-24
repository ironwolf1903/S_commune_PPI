# Stage 04: AUGUSTUS prediction and HD model selection

Stage 04 validates the completed stage-03 manifest, reads authoritative
candidate metadata, runs AUGUSTUS once per complete contig record, translates
its transcript alternatives, and selects at most one eligible alternative per
stage-03 candidate. Candidate identity and coordinates always come from the
stage-03 metadata table; emitted `genicpart` features do not define candidates.

## Hard filters and three distinct HMM roles

Every alternative is associated with candidates on the same input record.
Scaffold, strand, candidate-overlap, translated-CDS, internal-stop, and
configured structural HD requirements are hard eligibility filters. A rejected
alternative is written to `candidate_model_rejections.tsv`, never receives a
rank, and cannot affect normalization or selection. Final-output requirements
such as accepted HD type, minimum protein length, internal stops, and optional
complete start/stop are applied before ranking, so an ineligible apparent
winner cannot hide the next valid sibling.

Both Bart structural HMMs are searched for every alternative. HD1 and HD2 each
use the highest accepted domain bit score, never the whole-sequence score or a
sum of domains. The existing score-margin logic assigns `HD1`, `HD2`,
`ambiguous`, or `unclassified` and records the selected domain coordinates.
The selected Bart score remains diagnostic and does not form the InterPro
ranking component. Bart-derived `pre_hd_aa` remains a structural-QC diagnostic.

Every configured InterPro/Pfam/CATH/SUPERFAMILY homeodomain profile is a
separate ranking search with its own GA or domain-E-value acceptance rule. A
profile contributes its highest accepted domain bit score, or zero for no
accepted hit. These raw per-profile scores are combined by `max` (default) or
`mean`; they are not calibrated, converted to binary values, or summed.

The third HMM role is Aa-specific N-terminal evidence. After Bart typing,
`mat_Aa` HD1 uses the configured Z-protein N-terminal profile and HD2 uses the
Y-protein N-terminal profile. `mat_Ab` uses no Y/Z score: its N-terminal
completeness metric is the number of residues before the strongest accepted
InterPro homeodomain (`pre_interpro_hd_aa`). The positional boundary comes from
the globally strongest accepted InterPro domain bit score, independently of
whether the ranking component aggregates profile scores by max or mean. If no
InterPro domain is accepted, the metric is explicitly unavailable and scores
zero; Bart coordinates remain separate QC fields.

## Four-term candidate-relative score

Only eligible alternatives uniquely assigned to the same candidate define the
normalization maxima. Let `H` be AUGUSTUS percent transcript support divided by
100. The remaining terms are:

```text
I = aggregated InterPro homeodomain score / candidate maximum
N = N-terminal raw metric / candidate maximum
L = protein length / candidate maximum
```

If a maximum is zero, its relative term is zero for every sibling. For
`mat_Aa`, the N-terminal raw metric is the best accepted domain bit score from
the configured HMM matching the structural type: HD1 uses the Z-like model and
HD2 uses the Y-protein model. Both searches use the configured GA or domain
E-value rule, and no-hit scores zero. For `mat_Ab`, no Aa N-terminal HMM is run;
the raw metric is `pre_interpro_hd_aa`; its metric type records unavailable when
no InterPro domain passes.

InterPro aggregation is completed before this candidate-relative
normalization. The default score is:

```text
final_score = 0.35*H + 0.35*I + 0.20*N + 0.10*L
```

The four non-negative weights are configured independently under
`candidate_selection.scoring_weights.mat_Aa` and `.mat_Ab`; each block must
contain exactly `hint_support`, `interpro_homeodomain`, `n_terminal`, and
`protein_length`, with at least one positive value. The implementation divides
by their sum. A reconciled candidate uses its inferred sublocus block, never
its original extraction directory. Defaults are currently identical:

```yaml
scoring_weights:
  mat_Aa: {hint_support: 0.35, interpro_homeodomain: 0.35,
           n_terminal: 0.20, protein_length: 0.10}
  mat_Ab: {hint_support: 0.35, interpro_homeodomain: 0.35,
           n_terminal: 0.20, protein_length: 0.10}
```

Protein length deliberately has the smallest default weight because a longer
prediction is not necessarily better.

Eligible models sort by final score, relative hint support, raw InterPro
homeodomain score, raw N-terminal metric, AUGUSTUS probability, and stable
transcript ID, in that order. All but transcript ID sort descending.

## Outputs

Raw AUGUSTUS output and evidence comments are preserved. Per-contig and global
`candidate_model_rejections.tsv` files contain only pre-ranking failures and
their diagnostic reasons. `candidate_model_ranking.tsv` contains only eligible
participants and reports inferred sublocus, assigned HD type, raw/relative
four-term metrics, the exact applied weights, score, rank, and selection.
Selected and final FASTA/GFF outputs retain the existing sample-centric layout.

Run a validation-only plan with:

```bash
python scripts/hd_gene_prediction/04_prediction/run_prediction.py \
  --config configs/hd_gene_prediction/stage_yamls/prediction.yaml --dry-run
```
