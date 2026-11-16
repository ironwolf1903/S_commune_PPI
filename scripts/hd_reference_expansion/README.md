# S. commune MAT reference expansion

This is an optional, one-time reference-library construction workflow. It does
not replace the five-stage HD gene-prediction pipeline and it does not write to
NCBI, the PI's repeat directory, or the curated input FASTAs.

## Scientific workflow

The Aa and Ab curated proteins are searched separately against NCBI `nr`,
restricted to *Schizophyllum commune* taxid 5334. The two remote BLASTP calls
run sequentially, as requested by NCBI. Every raw query–subject match is kept.
NCBI proteins are retrieved once per accession and stored as compact FASTA plus
metadata; GenPept transfer batches are not retained.

Stage 01 performs the non-biological cleanup immediately after retrieval:

1. reference/self-hit marking by query-header accession, exact sequence, and
   100% identity plus 100% bidirectional coverage;
2. exact-sequence deduplication while retaining every accession and the number
   of distinct reference queries that found it; and
3. cleaned initial plotting, using circles for hits found by one query and
   diamonds for exact-sequence groups shared by multiple queries.

Stage 02 then performs only the biological selection and validation:

1. independent identity, query coverage, subject coverage, and bit-score or
   E-value filtering;
2. full-protein HD1 and HD2 HMM assignment; and
3. class-specific component-HMM QC.

Stage 03 performs:

1. separate Aa/Ab MMseqs clustering and direct candidate-to-curated-anchor
   searches;
2. conservative Y/Z/Q/R/S/T/U/V transfer only when the direct anchor, a
   single-label cluster, and the full-protein HMM type agree;
3. a final cross-locus exact-sequence review and library export.

Component HMMs validate an inferred label; they never create or rank that
label. The defaults use PF12731 plus the degenerate HD1 model for Z proteins,
PF04611 plus the general non-KN/non-degenerate homeodomain models for Y
proteins, and all non-degenerate homeodomain models for Ab proteins.

## Configuration layout

Shared paths and run behavior live once in `pipeline.yaml`. Each rerunnable
stage then owns a strict YAML containing only its stage-specific settings:

```text
configs/hd_reference_expansion/
├── pipeline.yaml
├── 01_blast.yaml
├── 02_filter_validate.yaml
└── 03_cluster_export.yaml
```

Each stage YAML declares `pipeline_config: pipeline.yaml`. The loader merges
the shared file first and rejects unknown keys in either file. Change the
reference FASTAs, output root, plot formats, resume behavior, or logging level
in `pipeline.yaml`; change BLAST, filtering/HMM, or MMseqs parameters in the
corresponding stage file.

Aa and Ab have independent filtering and MMseqs blocks. Scientifically useful
settings include:

- `filter.<locus>`: identity and bidirectional coverage percentages, plus a
  `bit_score` minimum or `evalue` maximum;
- `hmmer.ranking_metric`: `bit_score` or `evalue` for resolving cases where
  both full-protein HMMs pass;
- `hmmer.full_hd1`, `hmmer.full_hd2`, and the configured Aa auxiliary models:
  set exactly one of `minimum_score` or `maximum_evalue`; full-length E-value
  thresholds use the full-sequence E-value and auxiliary E-value thresholds use
  the independent-domain E-value;
- `mmseqs.<locus>`: identity, coverage, coverage mode, cluster mode, E-value,
  and sensitivity;
- `library.include_hd_only_without_gene_label`: disabled by default so the
  Miniprot additions have conservative gene-level anchors.

The configured MMseqs gate is 0.75 identity and 0.90 bidirectional
full-protein coverage (`cov-mode 0`). Lower it only as an explicit exploratory
comparison; the final tables make every decision auditable.

## Script layout

The three numbered folders are the only runnable parts of this workflow.
Shared implementation and Slurm helpers are under `common/`:

```text
scripts/hd_reference_expansion/
├── common/
├── 01_blast/
├── 02_filter_validate/
└── 03_cluster_export/
```

There is no monolithic runner, submit helper, dependency chain, or setup job.
The Conda environment name comes from `scripts/configuration/env.sh`; ensure
that environment already contains BLAST+, HMMER, MMseqs2, Biopython,
Matplotlib, NumPy, and PyYAML before submitting a stage.

## Submit on CoolMUC/BioHPC

There is no automatic dependency chain. Submit each script directly with
`sbatch`, wait for it to finish, inspect its outputs, and then submit the next
stage. Every script already targets the `lrz-cpu` partition with the `cpu`
QoS. The QoS permits jobs up to two days, matching the Stage-01 time request.

Export the contact address required by NCBI and run Stage 01:

```bash
export NCBI_EMAIL='your.real.address@example.org'
sbatch scripts/hd_reference_expansion/01_blast/run_blast.sh
```

Stage 01 immediately cleans and deduplicates the retrieved hits and creates the
requested row-based Aa and Ab plots. To rebuild these artifacts from a verified
completed retrieval without repeating remote BLAST, set
`blast.reuse_existing_retrieval: true`. The runner verifies the previous
manifest hashes, query identifiers and lengths, and downloaded accessions before
reuse. Set it to `false` when the reference sequences or BLAST search settings
change and a genuinely new search is required.
After inspecting its manifest, tables, downloaded sequences, and plots, run:

```bash
sbatch scripts/hd_reference_expansion/02_filter_validate/run_filter_validate.sh
```

After inspecting the filtering and HMM validation outputs, run:

```bash
sbatch scripts/hd_reference_expansion/03_cluster_export/run_cluster_export.sh
```

Stages 02 and 03 refuse to run unless the previous manifest is complete and
all recorded hashes still match. `execution.resume: true` reuses an identical
completed stage. If a stage's YAML or upstream manifest changes, that stage
fails with an explicit instruction to set its own `execution.overwrite: true`.
Thus Stage 03 can be rerun without repeating NCBI BLAST or HMM validation.

## Output layout and storage

With the production YAML, all durable results are under
`data/reference_expansion/`:

```text
data/reference_expansion/
├── 01_blast/
│   ├── manifest.json
│   ├── raw/{mat_Aa,mat_Ab}/
│   ├── cleaned/{mat_Aa,mat_Ab}/cleaned_unique.faa
│   ├── tables/{mat_Aa,mat_Ab}/initial_cleanup.tsv
│   ├── cleanup_contract.json
│   ├── plots/{mat_Aa,mat_Ab}/blast_hits_overview.png
│   └── logs/
├── 02_filter_validate/
│   ├── manifest.json
│   ├── candidate_contract.json
│   ├── filtered/{mat_Aa,mat_Ab}/filtered_unique.faa
│   ├── tables/{mat_Aa,mat_Ab}/biological_filtering.tsv
│   ├── plots/
│   └── logs/
└── 03_cluster_export/
    ├── manifest.json
    ├── tables/
    ├── plots/mmseqs_cluster_diagnostics.png
    ├── library/{mat_Aa,mat_Ab}/
    └── logs/
```

Raw BLAST tables and compact downloaded proteins are retained because they are
the irreducible evidence and enable resume. Large MMseqs databases, temporary
FASTA files, HMMER domain tables/stdout, and in-memory GenPept retrieval batches
are never placed in the output tree. Compute intermediates use
`$SLURM_TMPDIR` when available and are deleted automatically on success or
failure.

Slurm stdout/stderr are separate under
`SLURM/hd_reference_expansion/<job-name>_<job-id>.{out,err}`.

## Using the result with Miniprot

There are two safe ways to use the result:

- keep the original two Stage-01 query FASTAs and add the two
  `homology_inferred_additions.faa` files; or
- replace the original query FASTAs with the two
  `extended_miniprot_library.faa` files.

Do not use an extended FASTA together with its original curated FASTA because
the extended file already contains those records and query IDs must be unique.
The production Miniprot YAML contains commented additions paths for the first
approach.

Inferred identifiers start with `ExtAa_` or `ExtAb_` and carry
`nonvoting_extended_reference=true`. This is deliberate: they can improve
Miniprot structural evidence but cannot match the current curated `^Aa`/`^Ab`
sublocus-vote patterns. Thus the original Aa/Ab reassignment behavior remains
anchored to curated references.
