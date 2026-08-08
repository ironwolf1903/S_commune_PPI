# S. commune PPI workflows

## Protein-guided AUGUSTUS HD prediction

The authoritative pipeline is the four-stage implementation under
`src/hd_gene_prediction/`: miniprot alignment, constrained candidates and
neighborhoods, AUGUSTUS hint generation, and complete-record AUGUSTUS/HMMER
prediction and collection. Each FASTA record is an independent
sample/locus/contig work unit, including records from a multi-record FASTA.

Run the stages locally with their production YAML files, or submit the fixed
argument-free Slurm wrappers in order:

```bash
sbatch src/hd_gene_prediction/01_miniprot/run_miniprot.sh
sbatch src/hd_gene_prediction/02_candidates/run_candidates.sh
sbatch src/hd_gene_prediction/03_hints/run_hints.sh
sbatch src/hd_gene_prediction/04_prediction/run_prediction.sh
```

All stages share `configs/hd_gene_prediction/*.yaml` and one output root. The
authoritative hierarchy is sample-centric:

```text
hd_gene_prediction/
├── pipeline_manifest.json
├── manifests/{01_miniprot,02_candidates,03_hints,04_prediction}.json
├── summaries/
├── final/
└── samples/<sample>/<locus>/<contig_key>/
    ├── contig_manifest.json
    ├── 01_miniprot/
    ├── 02_candidates/
    ├── 03_hints/
    └── 04_prediction/
```

Manifests use schema `2.0` and layout `sample_centric_v1`; incompatible prior
results are rejected during resume. There is one manifest per contig and no
stage-level `records/` or `status/` tree. Detailed evidence stays beside its
contig while final cross-sample reports live under `summaries/` and `final/`.
Candidate/neighborhood windows are never extracted: AUGUSTUS receives the
complete original record. Stage 03 publishes candidate metadata independently
of optional evidence hints. Stage 04 reads that metadata, generates AUGUSTUS
alternatives, applies strand/overlap/ORF eligibility, ranks evidence metrics
within each candidate, and selects at most one transcript per candidate:

```text
miniprot -> candidate metadata -> optional hints -> AUGUSTUS alternatives
         -> candidate eligibility -> evidence-aware ranking -> one protein/candidate
```

## Preliminary mating-type FASTA renaming

`src/preprocessing/renaming/mating_type_fasta_renamer.py` combines predicted mating-type
proteins and writes them separately by A-alpha and A-beta locus. The tab-separated
lookup must contain `Strain_name` and `sample_accession` columns. Every non-empty
mapping participates in lookup, including `SAMN...`, `SAMD...`, `GCA_...`, and
other accession formats present in the table.
Mappings not referenced by the supplied FASTA files are retained as reference
data and do not produce errors or warnings.

The header's `sample=` value may be an accession or, in older inputs, a strain
name. Values are classified by exact lookup-table membership, not by prefix.
Accessions are mapped to strains. Strain names are mapped back only when they
have one accession; ambiguous mappings are errors (or skipped with
`--skip-invalid`). Output identifiers are
`Aax_HDx_pred_<source>_<gene>_<strain>_<sample>` or the corresponding `Abx...`
form. `Aax`/`Abx` identify the A-alpha/A-beta locus with an unassigned allele,
`HDx` is an unassigned HD1/HD2 type, and `pred` identifies a predicted protein.

```bash
python3 src/preprocessing/renaming/mating_type_fasta_renamer.py \
  --lookup-table data/preprocessing/strain_sample_lookup.tsv \
  --input-fasta data/raw/run1.faa \
  --input-fasta data/raw/run2.faa.gz \
  --output-dir data/preprocessing/renamed_mating_types \
  --write-report
```

Alternatively, edit the variables in
`src/preprocessing/renaming/run_mating_type_fasta_renamer.sh`
and run it with `bash` or submit it with `sbatch`. It accepts either its FASTA
list file (one path per line) or the `INPUT_FASTAS` array.

The outputs are `mat_Aa.renamed.faa`, `mat_Ab.renamed.faa`, and, when requested,
`rename_report.tsv`. Report status `renamed` means the record was written,
`duplicate_identical_skipped` means an identical later copy was omitted, and
`invalid_skipped` records the reason a record was omitted under `--skip-invalid`.
Every input record is validated before FASTA output files are opened. By default,
all unknown or ambiguous sample values are grouped in one terminal error and no
FASTA outputs are replaced. With `--write-report`, these failures are also
written to `rename_validation_errors.tsv`. `--skip-invalid` instead writes valid
records and includes every skipped record in `rename_report.tsv`.

## Augustus mating-type HD extraction from GenBank

`src/preprocessing/genbank/extract_augustus_mating_hd_proteins.py` extracts the
selected Augustus-predicted A-alpha (`mat_Aa`) and A-beta (`mat_Ab`) mating-type
HD proteins from Bart's GenBank annotations. The pipeline uses the GenBank
`source` feature as the source of truth for `/strain` and `locus=mat_Aa` or
`locus=mat_Ab`; filenames are diagnostic only.

A CDS is written only when both filters pass: a CDS `/note` contains a
case-insensitive `source=Augustus` field, and `/product` begins with `mating type
protein HD1` or `mating type protein HD2`. This deliberately excludes miniprot
CDS features, even if their product says HD1 or HD2, because this output is meant
to represent Bart's selected Augustus calls.

CDS coordinates are handled by Biopython, including `join(...)`,
`complement(...)`, and `complement(join(...))`; the script calls
`feature.extract(record.seq)` and never manually converts GenBank's 1-based
inclusive coordinates. `/codon_start` and CDS-specific `/transl_table` are
respected, otherwise genetic code 1 is used. If one or two nucleotides remain
after `/codon_start` processing, those incomplete terminal nucleotides are
removed from the 3-prime end of the strand-correct CDS before translation; this
is the default dataset-specific correction for Bart's inspected gene models.
Terminal stop codons are stripped from translated proteins, while internal stops
are reported as validation errors unless `--skip-invalid-features` is supplied.

Output FASTA headers are:

```text
><gene> source=augustus sample=<strain> locus=<locus> hd_type=<HD1_or_HD2> strand=<+_or_->
```

The output FASTA files are `mat_Aa.faa` and `mat_Ab.faa`. With `--write-report`,
the pipeline also writes `genbank_hd_extraction_report.tsv`,
`genbank_file_summary.tsv`, and `strain_locus_recovery.tsv`. The recovery matrix
uses `true`/`false` booleans and records strains where only A-alpha, only A-beta,
both, or neither locus yielded qualifying proteins.

```bash
python3 src/preprocessing/genbank/extract_augustus_mating_hd_proteins.py \
  --input-dir data/raw/bart_mat_Aa_windows \
  --input-dir data/raw/bart_mat_Ab_windows \
  --recursive \
  --output-dir data/preprocessing/augustus_mating_hd_proteins \
  --write-report
```

For Slurm, edit `INPUT_DIRS`, `OUTPUT_DIR`, `OVERWRITE`, and `RECURSIVE` in
`scripts/run_extract_augustus_mating_hd_proteins.sh`, then run:

```bash
bash scripts/run_extract_augustus_mating_hd_proteins.sh
sbatch scripts/run_extract_augustus_mating_hd_proteins.sh
```

Biopython is required for GenBank parsing and CDS extraction.

## MMseqs2 mating-type clustering annotation

The new clustering pipeline in `src/preprocessing/clustering/mmseqs_mating_type_cluster_annotator.py` is annotation-only: it reads one or more FASTA files, validates headers and sequences, parses both prediction-style and curated/reference-style mating-type headers, clusters A-alpha and A-beta proteins independently with MMseqs2, and writes deterministic cluster-assignment and gene-consistency TSVs. It never renames FASTA headers, assigns allele names, edits sequences, or writes final clustered FASTA files.

It accepts repeated `--input-fasta` arguments and a one-path-per-line `--fasta-list` file. The parser supports the two required header families: new Augustus-style `Aax_`/`Abx_` predictions and curated `Aa<number>`/`Ab<number>` reference or candidate headers. The only required metadata for clustering are `locus` and `strain`; the pipeline preserves the full original header in the assignment TSV and uses the parsed strain to build per-strain gene-consistency summaries. A-alpha and A-beta are clustered independently; if one locus is absent from the combined inputs, only the present locus outputs are created and the log explicitly reports the skipped locus. The shell wrapper at `scripts/run_mmseqs_mating_type_clustering.sh` exposes the recommended MMseqs2 parameters and cluster-ID prefixes for easy tuning on Slurm or local runs.

```bash
python3 src/preprocessing/clustering/mmseqs_mating_type_cluster_annotator.py \
  --input-fasta data/raw/first.faa \
  --input-fasta data/raw/second.faa \
  --output-dir data/processed/mmseqs_mating_type_clusters \
  --write-report
```
