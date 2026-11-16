# Stage 01: miniprot alignment

Stage 01 discovers genomic FASTA records, creates one immutable work unit for
each sample/locus/contig, runs miniprot on the complete record, parses its GFF
and PAF evidence, and applies the configured alignment filters. It does not
create candidates, windows, hints, or predictions. A scaffold continues into
the downstream biological hierarchy only when at least one alignment is
`PASS`; raw but rejected alignments never make it biologically eligible.

Run locally with:

```bash
python scripts/hd_gene_prediction/01_miniprot/run_miniprot.py \
  --config configs/hd_gene_prediction/stage_yamls/miniprot.yaml
```

Submit the stage array and its collector with:

```bash
bash scripts/hd_gene_prediction/submit_array.sh 01_miniprot
```

Only the collector depends on the array. It does not launch Stage 02 or any
other stage. Each task receives 16 CPUs on `biohpc_gen` / `biohpc_gen_normal`,
using the configured two threads per Miniprot process across parallel records.
Scheduling is configured in `configs/hd_gene_prediction/stage_yamls/miniprot.yaml`:

```yaml
array:
  work_units_per_task: 128
  max_concurrent_tasks: 4
  workers_per_task: 8
```

`work_units_per_task` is a strict maximum number of genomic records in one
array element, `max_concurrent_tasks` is the Slurm `%` throttle, and
`workers_per_task` is the maximum number of concurrent Miniprot processes in
each element. With two threads per process, 8 workers consume the requested 16
CPUs. The launcher reads these values directly; there are no separate shell
environment overrides.
Preparation freezes a disjoint, length-balanced plan and shared query FASTA.
Workers write only record-specific results and task receipts. The collector
verifies every task and record before cleanup and global manifest publication.
Local/single-job use of `run_miniprot.py` or the existing wrapper remains valid.
Original region sequences are used for alignment; Stage 00 creates the separate
case-preserving AUGUSTUS inputs without changing nucleotide coordinates.

Per-contig results are stored in
`samples/<sample>/<locus>/<contig_key>/01_miniprot/`. A hit record normally has
`miniprot.gff`, `miniprot.log`, and `alignments.tsv`; a successful no-hit record
does not receive empty placeholder files. The one adjacent
`contig_manifest.json` contains stage status, counts, signatures, commands, and
output hashes. There are no per-stage status JSON files or global copies of the
alignment tables.

`cleanup_no_hit_contigs.enabled` controls storage only and defaults to `false`
in the Python schema. The production YAML enables it. After all alignments are
filtered, Stage 01 recursively removes the complete pipeline-owned
`samples/<sample>/<locus>/<contig_key>/` root for a successfully processed
record with zero `PASS` alignments. This intentionally deletes
`contig_manifest.json`, `01_miniprot/`, any other generated child stage
directories, and all contig-local files. Original source FASTAs,
reference/query FASTAs, and shared logs, manifests, and summaries live outside
the contig root and are never deletion targets. Failed, interrupted, incomplete,
or otherwise unsuccessful contig roots are retained with their diagnostics.
Disabling cleanup retains successful rejected/no-hit trees for inspection but
does not pass those records to Stage 02.

The global `summaries/contig_cleanup.tsv` survives outside deleted roots and
reports each input record, processing status, raw and passing hit counts,
whether cleanup was enabled, and the final action. Stage 01 does not write a
combined or filtered copy of the regional/scaffold FASTA.

The authoritative global completion record is `manifests/01_miniprot.json`.
Resume requires schema `2.0`, layout `sample_centric_v1`, matching record/query/
configuration/tool signatures, and valid declared outputs. Query coverage
remains `(query_end - query_start) / query_length` for zero-based, half-open
coordinates. Miniprot provides no conventional BLAST-style E-value.

Only scientifically useful Miniprot and post-alignment filters are exposed in
YAML. The established `-J 20 -k 5 -C 1.5` invocation details and evidence-score
calibration are fixed in the Stage-01 module so runs remain comparable. Input,
query, and output hashing plus resume verification are mandatory rather than
configurable.
