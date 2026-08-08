# Homeodomain, DeepLoc, MobiDB-lite, and cNLS Mapper Pipeline

`hd_pipeline` detects fungal homeodomains in protein FASTA files with HMMER, optionally merges DeepLoc 2.0 localization predictions, optionally parses per-residue DeepLoc attention CSVs, optionally adds MobiDB-lite disorder predictions, optionally runs the cNLS Mapper web server for classical NLS prediction, and writes one unified result set for downstream Schizophyllum commune mating-type protein analysis.

## Install Runtime Dependencies

Python 3.10 or newer is expected.

```bash
pip install -r config_files/hd_pipeline/requirements-hd-pipeline.txt
```

The pipeline also requires HMMER if you are running homeodomain detection:

```bash
hmmsearch -h
```

DeepLoc 2.0, MobiDB-lite, and cNLS Mapper are optional. If `deeploc.enabled: false` or `mobidb_lite.enabled: false`, the pipeline still runs HMMER, writes the HD summaries, FASTA extracts, QC tables, and plots. If `cnls_mapper.enabled: false`, no cNLS Mapper web requests are made.

## Run

From the repository root, run:

```bash
PYTHONPATH=src/pipelines python -m hd_pipeline run --config config_files/hd_pipeline/hd_pipeline_config.yml
```

All relative input, HMM, output, and optional attention paths resolve against `paths.content_root` when it is set. If `paths.content_root` is omitted, paths resolve relative to the config file.

## Configuration Highlights

```yaml
paths:
  content_root: /home/demir/S_Commune_PPI

inputs:
  - name: A_alpha
    fasta: data/pre_processing_data/A_alpha/4_hd_assign/A_alpha_curated.fasta

  - name: A_beta
    fasta: data/pre_processing_data/A_beta/4_hd_assign/A_beta_curated.fasta

domains:
  - id: homeodomain
    hmm: utilities/hmmer/pfam/PF00046.hmm
    source: Pfam
    color: "#4C78A8"

hmmer:
  executable: hmmsearch
  filter_mode: evalue   # allowed: evalue, bitscore, none
  seq_evalue: 1e-5
  domain_ievalue: 1e-5
  domain_cevalue: null
  seq_bitscore: null
  dom_bitscore: null
  report_seq_evalue: null
  report_dom_evalue: null
  include_seq_evalue: null
  include_dom_evalue: null
  report_seq_bitscore: null
  report_dom_bitscore: null
  include_seq_bitscore: null
  include_dom_bitscore: null
  database_size: null
  domain_database_size: null
  cpu: null
  use_cut_ga: false
  use_cut_tc: false
  use_cut_nc: false
  use_envelope_coordinates: true
  extra_args: []

deeploc:
  enabled: true
  executable: deeploc2
  model: Fast
  reuse_existing: true
  plot_attention: true
  delete_attention_plots_after_parsing: false
  keep_attention_csvs: true
  nucleus_probability_threshold: 0.5
  attention_csv_dir: optional/path/to/precomputed_attention_files
  attention_score_column: Alpha
  attention_threshold: 0.01
  attention_threshold_direction: below
  attention_min_region_length: 2

mobidb_lite:
  enabled: false
  executable: mobidb_lite
  # executable: /home/demir/miniconda3/envs/modidb-lite-env/bin/mobidb_lite
  reuse_existing: true
  output_file:
  threads: 4
  force: true
  format: mobidb
  terminal_idr_tolerance: 5
  extra_args: []

cnls_mapper:
  enabled: false
  base_url: "https://nls-mapper.iab.keio.ac.jp/cgi-bin"
  endpoint: "NLS_Mapper_y.cgi"
  cut_off: "5.0"
  linker: "Entire region"
  request_delay_seconds: 8
  timeout_seconds: 60
  reuse_existing: true
  max_retries: 3

plots:
  enabled: true
  dpi: 300
  batch_size: 35
  formats: ["png"]
  label_mode: compact
  max_label_length: 45
  split_by_hd_type: true
  colors:
    protein_line: "#444444"
    structured_region: "#444444"
    disorder_region: "#E15759"
    low_complexity_region: "#59A14F"
    deeploc_attention_region: "#F2CF5B"
    classical_nls: "#D62728"
  show:
    disorder_regions: true
    low_complexity_regions: true
```


## HMMER Behavior

For every configured input FASTA and HMM, the pipeline runs `hmmsearch` and parses HMMER3 `--domtblout` output. The command is built from structured config fields, then written into each `.hmmsearch.log` before the HMMER output.

```bash
hmmsearch --domtblout output.domtblout [thresholds] [resources] PF00046.hmm proteins.fasta
```

`filter_mode` controls the final Python-side validation after `domtblout` parsing:

```yaml
hmmer:
  filter_mode: evalue   # evalue, bitscore, or none
  seq_evalue: 1e-5
  domain_ievalue: 1e-5
  domain_cevalue: null
  seq_bitscore: null
  dom_bitscore: null
```

`filter_mode: evalue` validates configured full-sequence and domain E-value thresholds. Existing configs that use `evalue_threshold` and `domain_ievalue_threshold` still work as aliases for `seq_evalue` and `domain_ievalue`. `filter_mode: bitscore` validates configured full-sequence and domain bit-score thresholds. `filter_mode: none` keeps all parsed HMMER domain hits.

The structured local `hmmsearch` options are separate from the final Python filters ([More Info here]([Link text Here](https://hmmer-web-docs.readthedocs.io/en/latest/searches.html))):

- `report_seq_evalue` maps to `-E`.
- `report_dom_evalue` maps to `--domE`.
- `include_seq_evalue` maps to `--incE`.
- `include_dom_evalue` maps to `--incdomE`.
- `report_seq_bitscore` maps to `-T`.
- `report_dom_bitscore` maps to `--domT`.
- `include_seq_bitscore` maps to `--incT`.
- `include_dom_bitscore` maps to `--incdomT`.
- `database_size` maps to `-Z`.
- `domain_database_size` maps to `--domZ`.
- `cpu` maps to `--cpu`.
- `use_cut_ga`, `use_cut_tc`, and `use_cut_nc` map to `--cut_ga`, `--cut_tc`, and `--cut_nc`; enable at most one.

If no explicit report/include threshold is set, the pipeline forwards the relevant final filter thresholds to `hmmsearch` too. In `filter_mode: evalue`, `seq_evalue` becomes `-E`, `domain_cevalue` becomes `--domE`, and `domain_ievalue` becomes `--incdomE`. In `filter_mode: bitscore`, `seq_bitscore` becomes `-T` and `dom_bitscore` becomes `--domT`. This keeps HMMER output generation aligned with the Python-side validation layer.

`extra_args` is still available for uncommon HMMER options, but each YAML item must be one command-line token. Use `extra_args: ["-Z", "90746521", "-E", "1000"]`, not `extra_args: ["-Z 90746521", "-E 1000"]`. Prefer structured fields for thresholds, database size, CPU, and cutoffs.

Pfam-like permissive reporting with Python bitscore validation:

```yaml
hmmer:
  executable: hmmsearch
  filter_mode: bitscore
  seq_bitscore: 22.9
  dom_bitscore: 22.9
  report_seq_evalue: 1000
  database_size: 90746521
  cpu: 8
  use_envelope_coordinates: false
```

Pure Pfam GA cutoffs, when the HMM contains GA lines:

```yaml
hmmer:
  executable: hmmsearch
  filter_mode: none
  use_cut_ga: true
  database_size: 90746521
  cpu: 8
```

Manual bitscore reporting thresholds:

```yaml
hmmer:
  executable: hmmsearch
  filter_mode: bitscore
  seq_bitscore: 22.9
  dom_bitscore: 22.9
  report_seq_bitscore: 22.9
  report_dom_bitscore: 22.9
  cpu: 8
```

HMMER metrics in the domain hit table mean:

- `full_sequence_evalue`: significance of the whole protein sequence against the HMM.
- `domain_ievalue`: independent domain E-value for a specific domain hit; recommended over full-sequence E-value for deciding whether a particular homeodomain hit is real.
- `domain_cevalue`: conditional domain E-value for a specific domain hit, conditioned on the sequence being a hit.
- `full_sequence_bitscore`: full-sequence bit score.
- `domain_bitscore`: domain-level bit score. The legacy `bitscore` column is kept as an explicit alias of `domain_bitscore`.

The parser also stores `ali_from`, `ali_to`, `env_from`, `env_to`, `ali_length`, `env_length`, and `env_minus_ali`. It does not collapse domain i-Evalue and c-Evalue into a generic domain E-value column.

For homeodomain assignment, prefer `dom_bitscore` or `domain_ievalue` thresholds. Use full-sequence E-value mainly as supporting information. For custom HD1/HD2 HMMs, run `hmmsearch` permissively first, inspect `hmmer_evalue_statistics.png` and `hd_domain_statistics.png`, then choose empirical domain bit-score or domain i-Evalue thresholds.

If `hmmer.use_envelope_coordinates: true`, `env_from/env_to` become `selected_hd_start/selected_hd_end`; otherwise `ali_from/ali_to` are used. The final summary table remains one row per input protein, and `summary/hmmer_domain_hits.tsv` stores all filtered domain-level hits.

## DeepLoc 2.0 Behavior

DeepLoc is run once on one combined FASTA containing all proteins from all configured inputs. It is not run separately for HD1, HD2, A-alpha, or A-beta subsets. The prediction table is parsed once and merged back into the unified summary table by protein ID.

The command intentionally uses the local DeepLoc2 short-option format and does not pass an organism argument:

```bash
deeploc2 -f combined_deeploc_input.fasta -o results/hd_pipeline/intermediate/deeploc -m Fast
```

When `deeploc.plot_attention: true`, the pipeline adds `-p` so DeepLoc2 writes attention outputs:

```bash
deeploc2 -f combined_deeploc_input.fasta -o results/hd_pipeline/intermediate/deeploc -m Fast -p
```

Set `deeploc.reuse_existing: true` to reuse a previous DeepLoc result table in the DeepLoc intermediate directory. Set `deeploc.output_file` if you want to point directly at an existing DeepLoc TSV/CSV/TXT prediction table.

## DeepLoc Attention CSVs

DeepLoc 2.0 does not always output explicit NLS coordinates. When `deeploc.plot_attention: true`, the pipeline runs DeepLoc2 with `-p`, then recursively searches the same DeepLoc output directory for per-protein attention CSV/TSV/TXT files. DeepLoc2 `-p` may also generate attention plot images in addition to attention values.

`deeploc.attention_csv_dir` is optional. Use it only to override auto-discovery with a directory of precomputed attention files.

The parser supports per-protein attention files with columns such as:

```text
AA,Alpha
```

Each CSV is interpreted as one protein. Residue coordinate is `row number + 1`. The configured score column, usually `Alpha`, is thresholded:

- `attention_threshold_direction: below` keeps residues with score `< attention_threshold`.
- `attention_threshold_direction: above` keeps residues with score `> attention_threshold`.

Consecutive passing residues are merged into regions, and regions shorter than `attention_min_region_length` are discarded. Regions are stored in `deeploc_attention_regions_json` and plotted as yellow boxes using `plots.colors.deeploc_attention_region`.

DeepLoc predicts nuclear localization probability. Its yellow boxes are DeepLoc attention regions, or exploratory localization-relevant regions. They are not NLS predictions and are not experimentally confirmed NLS regions.

Attention cleanup is optional and conservative. If `deeploc.delete_attention_plots_after_parsing: true`, the pipeline deletes only image files (`.png`, `.pdf`, `.svg`) under the DeepLoc output directory after attention values are parsed, and logs every deleted file. It never deletes the main prediction table. With `deeploc.keep_attention_csvs: true`, parsed attention CSV/TSV/TXT files are kept. The default for plot cleanup is `false` for safety.

## MobiDB-lite Behavior

MobiDB-lite is optional and external. It is not vendored into this repository. Install it separately, for example under `~/tools/MobiDB-lite` or in a dedicated conda environment. Because it may be installed outside the Python environment used for this pipeline, always configure `mobidb_lite.executable` explicitly when enabling it. That value may be a command name or an absolute path such as:

```yaml
mobidb_lite:
  enabled: true
  executable: /home/demir/miniconda3/envs/modidb-lite-env/bin/mobidb_lite
```

A quick external-tool check is:

```bash
mobidb_lite --force --format mobidb input.fasta output.mjson
```

The pipeline runs MobiDB-lite once on one combined FASTA, not separately per protein. The default output is `intermediate/mobidb_lite/mobidb_lite_predictions.mjson`, and the command log is `intermediate/mobidb_lite/mobidb_lite.log`. Set `mobidb_lite.output_file` to parse a precomputed MobiDB-lite output file instead of running the executable. With `mobidb_lite.reuse_existing: true`, the default output file is reused when present.

The parser uses these exact MobiDB-lite mobidb JSON keys:

- `prediction-disorder-mobidb_lite` for consensus disorder regions and disorder fractions.
- `prediction-low_complexity-seg` for low-complexity regions.
- `prediction-positive_polyelectrolyte-mobidb_lite_sub` for positive polyelectrolyte regions.
- `prediction-extended-mobidb_lite_sub` for extended-region annotations.

Other method-specific `prediction-disorder-*` entries are ignored for summary columns, backbone coloring, and disorder statistics. Region coordinates are interpreted directly as 1-based inclusive residue coordinates and clamped to the protein length. Raw MobiDB-lite scores are not used for architecture plotting.

For terminal IDR classification, `mobidb_lite.terminal_idr_tolerance` is a residue count. An N-terminal IDR is a disorder region whose start is within that tolerance of residue 1. A C-terminal IDR is a disorder region whose end is within that tolerance of the protein end. HD-overlapping IDR residues are counted where disorder overlaps `selected_hd_start..selected_hd_end`. Remaining disorder residues are classified as internal/linker IDR. These classes are residue-count composition buckets and are distinct from the compartment-wise pre-HD, HD, and post-HD disorder fractions in the summary table.

When MobiDB-lite is disabled, `mobidb_status` is `disabled`, JSON region columns are `[]`, and numeric disorder columns are empty. When it is enabled but a protein is absent from the output, `mobidb_status` is `missing`.

## cNLS Mapper Behavior

cNLS Mapper is optional and web-server based. Enable it only when you intentionally want to submit sequences to the public cNLS Mapper service, and use it slowly and respectfully. The default config waits 8 seconds between requests and submits one sequence per request to avoid ambiguous server-side parsing.

The client uses the file-upload form (`multipart/form-data`) for `NLS_Mapper_y.cgi`; it does not paste sequences into the typed sequence field. Original long protein headers are not submitted to the server. Each sequence is sent with a temporary safe ID such as `CNLS_000001`, and `summary/cnls_id_mapping.tsv` maps that ID back to `original_protein_id`, `input_name`, and `sequence_length`.

Raw HTML responses are cached under `raw/cnls_mapper_html/`. With `cnls_mapper.reuse_existing: true`, reruns parse cached HTML instead of re-contacting the server.

cNLS Mapper detects classical importin-alpha-dependent NLSs. Raw overlapping predictions are preserved in `summary/cnls_raw_predictions.tsv`; overlapping or touching intervals are also merged by protein and NLS type in `summary/cnls_merged_predictions.tsv` for plotting and statistics.

## Plot Behavior

Architecture plots use shortened display labels only on the y-axis. Full protein IDs are preserved in all TSV/CSV outputs and all FASTA headers.

The compact label helper recognizes IDs such as:

- `Aa3HD1_Var10_C006`
- `Ab14HD1.2_Var1_C004`
- `Ab9HD1.2_Var1_C007`

For a long ID like `Ab14HD1.2_Var1_C004_ScBN23_spades_...`, the displayed label becomes `Ab14HD1.2_Var1_C004`. If no compact pattern matches, labels are truncated to `plots.max_label_length` with an ellipsis.

Architecture plots draw the protein backbone as structured and disordered line segments. Structured backbone uses `plots.colors.structured_region`; disordered backbone segments come only from `prediction-disorder-mobidb_lite.regions` via `disorder_regions_json` and use `plots.colors.disorder_region`. Disorder is represented by recoloring the backbone line itself, not by drawing boxes, and MobiDB-lite scores are not used for backbone coloring. Low-complexity regions from `prediction-low_complexity-seg.regions` can be drawn as a thin secondary annotation controlled by `plots.show.low_complexity_regions` and colored with `plots.colors.low_complexity_region`. HD boxes, DeepLoc attention boxes, and cNLS Mapper NLS boxes remain box annotations. Domain i-Evalues are drawn inside the HD rectangle when there is enough space; otherwise they are placed just above the rectangle.

Statistics are written as multi-panel figures instead of many separate standalone distribution plots:

- `plots/hmmer_evalue_statistics.*`: full-sequence E-value, domain i-Evalue, and domain c-Evalue distributions shown as `-log10(E-value)`. HMMER zero E-values are plotted with the smallest positive Python float as a pseudocount.
- `plots/hd_domain_statistics.*`: homeodomain length, N-terminal length before HD, alignment length, envelope length, envelope minus alignment length, domain bit-score distribution, full-sequence bit-score distribution, and domain-hit counts by HD type.
- `plots/hd_statistics_summary.*`: backward-compatible copy of `hd_domain_statistics.*`; prefer the new filename in downstream workflows.
- `plots/nls_statistics_summary.*`: DeepLoc nucleus probability, HD1/HD2 DeepLoc split, DeepLoc nuclear fraction by HD type, classical cNLS fraction by HD type, and monopartite/bipartite cNLS summaries.
- `plots/disorder_statistics_summary.*`: MobiDB-lite consensus disorder fraction distribution, protein length versus disorder fraction scatter plot, longest disorder region, 100% stacked IDR residue composition by N-terminal/HD-overlapping/internal-linker/C-terminal class, low-complexity fraction, and HD1/HD2 donut charts for mean disorder versus structure. If MobiDB-lite is disabled or no disorder data are present, the figure reports `No MobiDB-lite data`.

HD1, HD2, and Unknown/other colors are consistent across homeodomain/HMMER/domain plots. NLS plots keep their own NLS-specific semantic colors for monopartite NLS, bipartite NLS, nuclear prediction, and DeepLoc probability unless a panel is explicitly grouped by HD type.

By default only PNG plots are written. Use this to write both PNG and PDF:

```yaml
plots:
  formats: ["png", "pdf"]
```

## Output Files

The configured output directory contains:

- `summary/homeodomain_predictions.tsv` and `.csv`: unified per-protein summary with full IDs, full original FASTA headers, HMMER metrics, selected HD coordinates, optional MobiDB-lite disorder columns, DeepLoc prediction columns, DeepLoc attention JSON, and optional cNLS Mapper columns when available.
- `summary/hmmer_domain_hits.tsv` and `.csv`: all filtered HMMER/domain hits with full-sequence E-value, full-sequence bit score, domain i-Evalue, domain c-Evalue, domain bit score, alignment/envelope coordinates and lengths, `env_minus_ali`, and `hd_type`.
- `summary/proteins_without_hd.tsv`: proteins with no passing homeodomain hit.
- `summary/proteins_without_nls.tsv`: compatibility table for proteins without a DeepLoc nuclear or putative localization signal.
- `summary/proteins_without_deeploc_attention.tsv`: proteins without a parsed DeepLoc attention region.
- `summary/proteins_without_hd_and_nls.tsv`: proteins with no HD and no DeepLoc nuclear/putative localization signal.
- `summary/proteins_with_multiple_hd_hits.tsv`: proteins with more than one passing HD hit.
- `summary/cnls_id_mapping.tsv`: temporary cNLS IDs mapped back to original proteins.
- `summary/cnls_raw_predictions.tsv`: all parsed cNLS Mapper hits, including overlapping hits.
- `summary/cnls_merged_predictions.tsv`: overlapping or touching cNLS Mapper hits merged by protein and NLS type.
- `summary/cnls_no_hits.tsv`: valid cNLS Mapper no-hit pages.
- `summary/cnls_errors.tsv`: request, validation, and parsing errors.
- `raw/cnls_mapper_html/CNLS_*.html`: cached cNLS Mapper HTML responses.
- `summary/qc_warnings.tsv`: QC categories and messages.
- `fasta/nterm_plus_homeodomain.fasta`: amino acids 1 through `selected_hd_end` for proteins with a selected HD.
- `fasta/proteins_without_hd.fasta`
- `fasta/proteins_without_nls.fasta`
- `fasta/proteins_without_deeploc_attention.fasta`
- `fasta/proteins_without_hd_and_nls.fasta`
- `plots/architecture_*.png` or other configured formats.
- `plots/hmmer_evalue_statistics.*`, `plots/hd_domain_statistics.*`, backward-compatible `plots/hd_statistics_summary.*`, `plots/nls_statistics_summary.*`, and `plots/disorder_statistics_summary.*`.
- `intermediate/hmmer/*.domtblout` and HMMER logs.
- `intermediate/deeploc/combined_deeploc_input.fasta`, DeepLoc logs, and reused or generated prediction files.
- `intermediate/mobidb_lite/combined_mobidb_input.fasta`, `mobidb_lite_predictions.mjson`, and `mobidb_lite.log` when MobiDB-lite is enabled or reused.

## FASTA Header Policy

FASTA headers are preserved exactly. The pipeline does not append coordinates, HMM metadata, DeepLoc predictions, or QC information to FASTA headers. All metadata is stored in TSV/CSV outputs.

## QC Categories

`summary/qc_warnings.tsv` can report:

- `no_hd_detected`
- `multiple_hd_hits`
- `no_putative_localization_signal`
- `no_deeploc_attention_region`
- `no_hd_and_no_nls`
- `unusually_short_hd`
- `unusually_long_hd`
- `unusually_short_n_terminal_region`
- `hd_extends_outside_protein_length`

Length thresholds are configurable under `qc:`.
