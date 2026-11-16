# Stage 04: AUGUSTUS prediction and HMM validation

Stage 04 has separate prediction workers and a collector. After every worker
succeeds, the collector verifies hashes, extracts candidate-associated proteins,
writes all locus plots, and then runs cohort HMM QC. One AUGUSTUS invocation
predicts each complete record. There is no weighted multi-protein selector.

## AUGUSTUS execution

The default species is `schco3`. `augustus.strand` accepts exactly `both`,
`forward`, or `backward` and maps directly to one `--strand` argument. In
particular, `both` is one invocation, not separate forward/reverse runs.
If an installation contains one case-only species-directory match (this
cluster installs `Schco3`), that exact directory spelling is resolved and
recorded without changing the configured biological model.
Transcript sampling is fixed off with
`--alternatives-from-sampling=false`; `alternatives_from_evidence` remains a
scientifically useful diagnostic option. A user-supplied standard protein
extrinsic configuration is passed directly and its path and SHA256 are stored
in provenance.

Before AUGUSTUS starts, Stage 04 verifies that the Stage 03 `hints` manifest
entry is a nine-column GFF3 with the expected record, source `P`, feature count,
and feature vocabulary. It also treats AUGUSTUS hint-parser messages on stderr
as fatal. This prevents a malformed evidence file from silently becoming an
apparently successful ab-initio run.

`upstream.softmask_manifest` points to Stage 00's verified outputs.
`augustus.softmasking: true` emits `--softmasking=1`. Uppercase sequence is used
for protein translation; the case-preserving counterpart is given to AUGUSTUS.
Repeat annotations are matched by original input locus/record, even if Stage 02
reassigns a neighborhood to the other biological sublocus.

Parsed support data include transcript hint-support percentage, supported and
total CDS exons, supported and total CDS introns, fully obeyed hint groups, and
incompatible hint groups.

## HD assignment and validation

Every candidate-associated protein is scored first against both general
full-length protein HMMs, in the same cohort FASTA. Their minimum full-sequence
bit-score thresholds are applied
independently:

- neither valid: `HD_unk`;
- only one valid: `HD1` or `HD2`;
- both valid: the chosen metric wins (higher bit score or lower E-value);
- exact valid-score tie: `HD_unk` with an ambiguity flag.

One weak score never wins merely because it is numerically larger. Sublocus
context then gives `AaHD1`, `AaHD2`, `AbHD1`, `AbHD2`, `AaHD_unk`, or
`AbHD_unk`. Auxiliary models validate that result and never reassign it:

| Final class | Aa N-terminal QC | Homeodomain QC |
|---|---|---|
| AaHD1 | AaHD1 N-terminal | degenerated HD1 domain |
| AaHD2 | AaHD2 N-terminal | all Homeodomain profiles except deg_hd1 and KN |
| AbHD1 | none | all Homeodomain profiles except deg_hd1 |
| AbHD2 | none | all Homeodomain profiles except deg_hd1 |

`hmmer.ranking_metric` accepts `bit_score` (default) or `evalue`. These are
HMMER **full-sequence** columns; the old strongest-domain score is no longer
used for primary assignment. Exact ties, including E-value underflow to zero
for both models, remain unresolved. Each full HMM must set exactly one
acceptance gate: `minimum_score` for a bit-score gate or `maximum_evalue` for
a full-sequence E-value gate. HD1 and HD2 must use the same gate metric. The
gate metric and ranking metric are recorded separately. Full-protein profiles
can yield local alignments; they are not assumed to cover every residue.

The Homeodomain directory is scanned for every `.hmm`. Embedded GA domain
cutoffs are used when available; profiles without GA require independent-domain
E-value <= 1e-5 and a nonnegative domain bit score. All auxiliary results,
including absent hits, appear in `auxiliary_results` in the validation TSV;
raw hits and coordinates remain in `hmm_hits.tsv`. Alternative InterPro domain
detectors need at least one accepted domain, rather than requiring all to hit.

N-terminal support must end before the representative supported homeodomain.
The representative is the accepted region with the smallest independent E-value
(score and position break ties). `pre_hd_length` is its 1-based start minus one.
The AaHD1 100–110 aa range and AaHD2 ~150 aa expectation are QC plot references,
not hard eligibility rules. Domain location is reported separately for every
profile so disagreements can be inspected.

Compatible adjacent fragments from the degenerated AaHD1 domain model are
merged for support reporting. That custom model has no curated GA cutoff, so
its established independent-domain E-value ceiling of `1e-5` remains an
explicit internal scientific assumption; the Pfam auxiliary profiles use their
configured GA-derived bit-score thresholds without an extra E-value filter. A
valid primary assignment with expected
auxiliary support is `PASS`; missing/weak auxiliary evidence is
`PASS_WITH_WARNINGS`; no accepted full-length assignment is `UNRESOLVED`.
Auxiliary warnings do not discard an otherwise valid AUGUSTUS protein.

For cohort visualization only, both Aa N-terminal profiles are also scanned
against every candidate-associated protein. These off-class hits are retained
in `hmm_hits.tsv` and the QC metrics table, but the fixed class-specific matrix
above remains the sole consumer of this evidence during validation.

When evidence alternatives are enabled, this same validation is applied to
each transcript independently. HMM scores are not recombined into a ranking.
The final collection retains the existing explicit protein-length and internal
stop quality gates.

## Diagnostic plots

One PNG is written per selected MAT neighborhood under
`data/hd_gene_prediction/qc/04_prediction/augustus_diagnostics/<sample>/`.
Filenames contain the inferred Aa/Ab
sublocus, unique record key and neighborhood ID, so assembly duplicates remain
separate. The upper track shows AUGUSTUS genes within
the neighborhood plus up to 10 kb available flank, highlighting candidate MAT
models and rendering neighboring predictions neutrally. The lower rows show
up to five top selected Miniprot parent alignments per candidate with CDS
blocks, intron connectors, labels, strand arrows, and nearby identity/query-
coverage values. A green line above a candidate-associated AUGUSTUS model marks
the Stage 02 candidate evidence span; it does not denote a selected alignment.
Reverse/reference-oriented records transform both evidence sources through the
same coordinate mapping.
All PI repeat classes are shown on a separate track, including simple repeats.
Pre-QC plots label HD reference support
as Miniprot support, never as HMM-confirmed. Whole-proteome Schco3 alignments are
not invented: only the pipeline's selected reference alignments are drawn.
After these plots, cohort QC writes matched 300 dpi PNG and vector PDF figures
under `qc/04_prediction/` for protein lengths by class, paired full-HMM bit
scores and E-values, Aa N-terminal score/E-value evidence, N-terminal domain
lengths, AUGUSTUS hint support, pre-homeodomain lengths, and candidate recovery.
The paired full-HMM panels retain every protein: a missing hit to one or both
models is plotted on the labelled dotted lower boundary and counted separately.
Multiple domains from one full-HMM search use HMMER's target-level full-sequence
score and E-value, not an individual domain threshold. Hint-support histograms
include both endpoints, so observations at exactly 0% and 100% remain visible.
The underlying per-prediction values are in
`qc/04_prediction/prediction_qc_metrics.tsv`. All count-based panels report the
plotted data size as `n=`. Candidate-level recovery is also
audited in `summaries/candidate_prediction_qc.tsv`, with per-sample/locus and
run totals in `summaries/candidate_prediction_summary.tsv`. Missing candidate
models and candidate models with zero protein-supported exons/introns are
reported explicitly rather than inferred from a plot.

## Minimal configuration

```yaml
augustus:
  executable: /path/to/augustus
  species: schco3
  strand: both
  extrinsic_config: /path/to/extrinsic.cfg
  alternatives_from_evidence: false
  softmasking: true
hmmer:
  executable: /path/to/hmmsearch
  ranking_metric: evalue
  homeodomain_directory: /path/to/Homeodomain
  models:
    full_hd1: {path: /path/to/full_hd1.hmm, minimum_score: null, maximum_evalue: 1.0e-15}
    full_hd2: {path: /path/to/full_hd2.hmm, minimum_score: null, maximum_evalue: 1.0e-15}
    aa_hd1_nterm: {path: /path/to/aa_hd1_nterm.hmm, minimum_score: 21.4}
    aa_hd2_nterm: {path: /path/to/aa_hd2_nterm.hmm, minimum_score: 32.1}
```

The complete example remains under
`configs/hd_gene_prediction/stage_yamls/prediction.yaml`.

```bash
python scripts/hd_gene_prediction/04_prediction/run_prediction.py \
  --config configs/hd_gene_prediction/stage_yamls/prediction.yaml --dry-run
bash scripts/hd_gene_prediction/submit_array.sh 04_prediction
```

The launcher submits only this stage's array and its `afterok` collector, to
`biohpc_gen` / `biohpc_gen_normal`. Each task receives 20 CPUs and processes
records concurrently (AUGUSTUS itself is single-threaded). Scheduling is set in
`configs/hd_gene_prediction/stage_yamls/prediction.yaml`:

```yaml
array:
  work_units_per_task: 128
  max_concurrent_tasks: 4
  workers_per_task: 20
```

The first value caps the records in one array element, the second supplies the
Slurm `%` throttle, and the third caps simultaneous AUGUSTUS processes inside
each 20-CPU element. The launcher reads all three directly from YAML; there are
no separate shell environment overrides. Prepared plans freeze source, config,
executable, HMM and code hashes. Missing, failed, or changed outputs stop
collection before QC. Stage 05 is started separately after collector success.
