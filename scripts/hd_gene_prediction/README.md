# HD prediction workflow

Run stages explicitly from the project root. There is no whole-pipeline
submission/dependency chain. The only automatic dependencies are each compute
array's own collector.

1. `sbatch scripts/hd_gene_prediction/00_softmask/run_softmask.sh`
2. `bash scripts/hd_gene_prediction/submit_array.sh 01_miniprot`
3. After the Miniprot collector succeeds:
   `sbatch scripts/hd_gene_prediction/02_candidates/run_candidates.sh`
4. After Stage 02 succeeds:
   `sbatch scripts/hd_gene_prediction/03_hints/run_hints.sh`
5. After Stage 03 succeeds:
   `bash scripts/hd_gene_prediction/submit_array.sh 04_prediction`
6. After the prediction collector and QC succeed:
   `sbatch scripts/hd_gene_prediction/05_rename_and_save/run_rename_and_save.sh`

Create `SLURM/gene_prediction/` before the first direct `sbatch`. Array launchers
create it automatically. Run `source scripts/configuration/env.sh` and activate
the appropriate environment for interactive Python commands. No jobs are
submitted by Stage 00 or any Python stage script.

Submit only one run of a given stage to the shared output root at a time, and
do not change inputs, configs or pipeline Python code while its array is active.
The collector rejects plans whose recorded inputs or implementation changed.

Array sizing is configured beside each biological stage, not through launcher
environment variables. Edit the `array` mapping in `miniprot.yaml` or
`prediction.yaml` under `configs/hd_gene_prediction/stage_yamls/`:

```yaml
array:
  work_units_per_task: 128   # maximum records assigned to one array element
  max_concurrent_tasks: 4    # Slurm array % throttle
  workers_per_task: 8        # processes within each element (20 for AUGUSTUS)
```

Plans remain length-balanced, disjoint, and capped by `work_units_per_task`.
Miniprot uses 2 CPUs per worker in the production config; AUGUSTUS workers are
single-threaded. Therefore the current 16-CPU and 20-CPU wrappers support 8 and
20 workers per task respectively.

Stage 04's collector produces all locus plots before HMM QC starts. Primary
assignment runs both full-protein HMMs on the same complete candidate-protein
cohort. The corrected auxiliary matrix, ranking metric, and outputs are
documented in `04_prediction/README.md`.

The original five biological stages remain; `00_softmask` is preparation.
All configurations stay in `configs/hd_gene_prediction/stage_yamls/`.

## Isolated flank evidence

Stage 01 optionally runs `flank_evidence.query_fasta` as a second Miniprot
query set against the same record index. It writes `flank_alignments.tsv` and
`flank_miniprot.gff`; Stage 02 reads neither file, so flank proteins cannot
retain a contig, form an HD candidate, affect sublocus reassignment, or consume
an adaptive HD-parent slot.

Stage 03 audits every flank rank but, with the production configuration, emits
hints only from the best passing alignment of each rank-1 flank query within
75 kb of a selected candidate of the matching sublocus. Every protein
alignment remains its own AUGUSTUS hint group. Strict flank start/stop hints
are emitted only when their codons and alignment completeness validate. Stop
hints use Miniprot's explicit `stop_codon` child (which lies inside the
terminal CDS in current GFF3), never an inferred adjacent codon; the exact
interval is also included in Stage-03 resume provenance.
`summaries/flank_alignment_summary.tsv` and the compact flank plots under
`qc/03_hints/` report recovery; Stage 04 adds a compact purple context track
and flags candidate predictions that overlap flank protein evidence.
