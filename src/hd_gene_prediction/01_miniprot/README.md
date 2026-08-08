# Stage 01: miniprot alignment

Stage 01 discovers genomic FASTA records, creates one immutable work unit for
each sample/locus/contig, runs miniprot on the complete record, parses its GFF
and PAF evidence, and applies the configured alignment filters. It does not
create candidates, windows, hints, or predictions.

Run locally with:

```bash
python src/hd_gene_prediction/01_miniprot/run_miniprot.py \
  --config configs/hd_gene_prediction/miniprot.yaml
```

Submit the fixed, argument-free wrapper with:

```bash
sbatch src/hd_gene_prediction/01_miniprot/run_miniprot.sh
```

Per-contig results are stored in
`samples/<sample>/<locus>/<contig_key>/01_miniprot/`. A hit record normally has
`miniprot.gff`, `miniprot.log`, and `alignments.tsv`; a successful no-hit record
does not receive empty placeholder files. The one adjacent
`contig_manifest.json` contains stage status, counts, signatures, commands, and
output hashes. There are no per-stage status JSON files or global copies of the
alignment tables.

The authoritative global completion record is `manifests/01_miniprot.json`.
Resume requires schema `2.0`, layout `sample_centric_v1`, matching record/query/
configuration/tool signatures, and valid declared outputs. Query coverage
remains `(query_end - query_start) / query_length` for zero-based, half-open
coordinates. Miniprot provides no conventional BLAST-style E-value.
