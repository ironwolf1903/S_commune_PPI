# HD gene-prediction refactor migration

The five-stage directory and `configs/hd_gene_prediction/` conventions are
unchanged. Existing resolved configs containing removed keys are intentionally
rejected by strict loading; start from the current stage YAML files.

## Conceptual workflow

```text
00 PI repeat annotations -> derived soft-masked copies (PI inputs read-only)
01 Miniprot alignments on original sequence
 -> 02 candidate neighborhoods and Aa/Ab correction
 -> 03 CDSpart + intron [+ strict start]
 -> 04 AUGUSTUS array -> collector -> locus plots -> cohort HMM QC
 -> 05 unchanged rename/save naming
```

## Removed configuration

- Stage 01: `miniprot.extra_args`, `alignment_evidence_score`,
  `execution.maximum_parallel_work_units`, and
  `provenance.*`. The established extra arguments, evidence-score calibration,
  hashing, and resume verification are fixed internal contracts.
- Stage 02: `upstream.verify_hashes`, `upstream.allow_upstream_failures`,
  `candidate_grouping.require_same_strand`,
  `candidate_grouping.split_overbroad_components`,
  `candidate_grouping.best_alignment`,
  `candidate_neighborhoods.strand_policy`, and `provenance.*`. Hash checking,
  rejection of failed upstream work, strand-specific candidate grouping,
  anti-bridging bounds, mixed-orientation neighborhoods, and deterministic best
  alignment ordering are mandatory.
- Stage 03: `upstream.verify_hashes`, `storage`, `hints.score`,
  `hints.priority_bins`, `phase_handling`, all of
  `candidate_structure_hints`, `provenance`, and `extrinsic_score_classes`.
  Adaptive expansion, genicpart, irpart, score classes, and custom priority
  tiers were removed.
- Stage 04: `upstream.verify_hashes`, `augustus.environment_variable`,
  `augustus.predict_utr`, `augustus.records_without_hints`,
  `augustus.zero_predictions_fatal`, `augustus.extra_args`, the old
  `hmmer.environment_variable`, `hmmer.hd*_model`,
  `hmmer.interpro_homeodomain`, `hmmer.aa_nterminal`,
  `hmmer.cpu_per_model`, `hmmer.run_models_in_parallel`,
  `hmmer.keep_raw_outputs`, `hmmer.extra_args`, `classification`,
  `candidate_selection`,
  `final_collection.accepted_hd_types`, complete-start/stop switches,
  `execution.maximum_parallel_work_units`,
  `execution.fail_stage_on_work_unit_failure`, and `provenance`.
  Transcript sampling is always false and no weighted protein selector remains.

## Current biological configuration

Stage 03 exposes per-sublocus parent selection and minimal structural hints:

```yaml
hints:
  selection:
    mat_Aa: {top_n: 5, identity_weight: 0.5, coverage_weight: 0.5}
    mat_Ab: {top_n: 5, identity_weight: 0.5, coverage_weight: 0.5}
  introns: true
  start_codon:
    enabled: false
```

Stage 04 exposes the AUGUSTUS choices, four full-protein/N-terminal model paths,
and one directory containing all homeodomain profiles:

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
    aa_hd1_nterm: {path: /path/to/aa_hd1.hmm, minimum_score: 21.4}
    aa_hd2_nterm: {path: /path/to/aa_hd2.hmm, minimum_score: 32.1}
```

The two full-length HMMs alone assign `HD1`, `HD2`, or `HD_unk`, using HMMER
full-sequence bit scores or E-values (`ranking_metric: evalue`). This replaces
the earlier strongest-domain metric. Both searches use the same cohort FASTA;
each full model sets exactly one acceptance gate, either `minimum_score` or
`maximum_evalue`, and both full models must use the same gate metric. Auxiliary
HMMs produce QC status and never reassign or rank a protein. Exact valid-score
ties remain unresolved. The custom degenerated AaHD1 homeodomain retains its
independent-domain E-value ceiling of `1e-5`; contiguous fragments can merge.
All other homeodomain profiles use their embedded GA domain cutoff, or i-E
<= 1e-5 if GA is absent. AaHD2 now receives all general homeodomain profiles
except deg_hd1 and KN; both Ab types receive all except deg_hd1. AaHD1 retains
degenerated HD1 plus Z N-terminal validation. AaHD2 retains Y N-terminal
validation. Pre-HD lengths and domain order are reported separately.

The initial refactor's `hmmer.models.degenerate_hd1_homeodomain`,
`ab_hd1_homeodomain`, and `ab_hd2_homeodomain` entries are replaced by directory
discovery. Stage 04 also requires `upstream.softmask_manifest` and
`plots.output_root`. Existing prediction resumes invalidate because the model
matrix, score semantics and masking have changed. Stage 05 naming is unchanged.

## Preserved contracts

- selected-neighborhood Aa-to-Ab and Ab-to-Aa reassignment;
- clipped versus full-scaffold selection and difficult-contig safeguards;
- Miniprot filtering/scoring concepts and deterministic candidate grouping;
- input/output hashes, manifests, atomic writes, and safe resume invalidation;
- complete-record AUGUSTUS prediction and useful support fields;
- Stage-05 output filenames and identifier grammar;
- existing sbatch resource requests and the five wrapper entry points.

Stage 01 now selects both `data/regions/mat_Aa/*.fasta` and `mat_Ab/*.fasta`.
The obsolete test glob and invalid `resume: ftrue` value have been corrected;
the user's current alignment filtering thresholds were retained.

Miniprot and prediction support `prepare`, `worker`, and `collect` array phases.
Use `bash scripts/hd_gene_prediction/submit_array.sh 01_miniprot` (or
`04_prediction`) to submit only that array plus its collector. Both target
`biohpc_gen` / `biohpc_gen_normal`, with 16 and 20 CPUs per task respectively.
Each stage YAML now contains `array.work_units_per_task`,
`array.max_concurrent_tasks`, and `array.workers_per_task`, matching the docking
pipelines' explicit batching/throttling/within-task-worker pattern. The launcher
reads those values directly; the old `HD_ARRAY_TASKS` and
`HD_ARRAY_CONCURRENCY` environment overrides were removed. A plan uses the
smallest number of length-balanced array elements needed to respect the strict
per-element work-unit cap. Scheduling settings are fingerprinted so changing
them during an active array invalidates collection.
Other stages remain explicit submissions. Locus plots precede QC and are saved
under `data/hd_gene_prediction/qc/04_prediction/augustus_diagnostics/<sample>/`
with unique Aa/Ab instance names. Run-wide hint and prediction QC now share the
stage-organized roots `qc/03_hints/` and `qc/04_prediction/`.

## Latest implementation files

- Preparation: `00_softmask/prepare_softmask.py`, `softmask.py`, `run_softmask.sh`,
  `README.md`; `configs/hd_gene_prediction/stage_yamls/softmask.yaml`.
- Array submission: `submit_array.sh`, `common/array_jobs.py`,
  `01_miniprot/run_miniprot.py`, `run_miniprot.sh`, `README.md`;
  `configs/hd_gene_prediction/stage_yamls/miniprot.yaml`.
- Prediction and cohort QC: `04_prediction/run_prediction.py`, `augustus.py`,
  `hmmer.py`, `validation.py`, `plotting.py`, `qc_plots.py`, `run_prediction.sh`,
  `README.md`; `configs/hd_gene_prediction/stage_yamls/prediction.yaml`.
- Shared job reporting: `slurm_common.sh`; workflow documentation in this
  directory's `README.md`, this migration file and the repository `README.md`.
- Regression coverage: `tests/test_hd_masking_arrays_qc.py`,
  `test_hd_prediction_stage.py`, `test_hd_refactor_contracts.py`,
  `test_hd_sample_centric.py`.

The subsequent top-N hint-selection change adds `03_hints/selection.py` and
updates `03_hints/build_hints.py`, its README, `stage_yamls/hints.yaml`,
`tests/test_hd_hints_stage.py`, and this migration note. Stage-03 version 6
invalidates old hint resumes. Top-N and relative identity/coverage weights are
independently configurable per corrected sublocus, per candidate. Stage-02
neighborhood votes and reassignment were not changed. The new selection score
is not passed to AUGUSTUS as a custom priority/bonus.

Paths without a prefix in this list are relative to `scripts/hd_gene_prediction/`
or the preceding stage/test directory. The earlier generic-config, minimal-hint
and unchanged-naming refactor also touched Stages 02/03/05 and their shared
contracts; it is described above. Removed dead code includes the generated
extrinsic-score-class helper/configs and the weighted multi-protein selector.

## Verification and scientific assumptions

The runnable HD pipeline suite passes **163 tests and 72 subtests**. Coverage includes
both correction directions, hints/start/frame boundaries, final naming,
case-only repeat masks, immutable PI inputs, both array collectors, failure
before QC for incomplete arrays, plot-before-QC order, and all four auxiliary
HMM routes. Top-N/weight validation, deterministic weighted selection, independent
per-candidate limits, both reassignment-to-selection handoffs and selection
resume invalidation are covered. The Stage-02 reassignment function also matches
the prior Git version's parsed syntax tree exactly. Shell syntax and whitespace
checks pass. A real installed AUGUSTUS
smoke test on a synthetic 1.5 kb record produced one parsed model using:

```bash
augustus --species=Schco3 --strand=both --gff3=on --UTR=off \
  --alternatives-from-sampling=false --alternatives-from-evidence=false \
  --protein=on --softmasking=1 --hintsfile=hints.gff3 \
  --extrinsicCfgFile=configs/hd_gene_prediction/augustus_ext/extrinsic.M.RM.E.W.P.cfg \
  input.softmasked.fasta
```

The legacy GenBank-export test cannot collect because it refers to the absent
`src/hd_gene_prediction/05_genbank_export/run_genbank_export.py`; it is outside
this five-stage pipeline and was not modified. Slurm scheduling itself has not
been exercised; no production prediction arrays were submitted during
verification.

Stage 00 has been run on the real inputs: **295 FASTAs / 4,214 records**,
213,113,143 total bases, 4,473,637 lowercase masked A/C/G/T bases (2.099%).
SHA256 checks confirmed all 885 original-region/PI-report/PI-hardmask files
remained unchanged. Only derived output files were written. Mask transfer uses
all supplied RepeatMasker intervals; bases outside them are uppercase and
original gap/ambiguity letters are preserved. No repeat-class filtering or
additional repeat discovery is performed.

The 20-bit default full-protein gates remain configurable and apply with either
ranking metric. Auxiliary no-GA cutoffs and GA domain cutoffs are described
above; auxiliary failures only warn. Reference pre-HD lengths are descriptive,
not hard completeness gates. Locus plots are intentionally pre-QC and therefore
cannot claim HMM confirmation; displayed HD labels identify Miniprot reference
support. A synthetic fixture example has the output naming pattern
`data/hd_gene_prediction/qc/04_prediction/augustus_diagnostics/S/`
`S.mat_Aa.record_key.nbhd1.png`; real sample plots appear there only after the
prediction collector runs.
