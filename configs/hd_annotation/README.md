# HD annotation and AF3 construct pipeline

`scripts.hd_annotation` preprocesses predicted *Schizophyllum commune*
mating-type homeodomain proteins for AlphaFold 3 and later structure-aware
embeddings. It preserves original FASTA headers exactly, routes named HMMs by
the header-derived `AaHD1`, `AaHD2`, `AbHD1`, or `AbHD2` group, uses
MobiDB-lite consensus disorder for HD-anchored clipping, and keeps DeepLoc2 and
cNLS Mapper predictions scientifically independent.

## Running the pipeline

From the repository root, run without plots:

```bash
python -m scripts.hd_annotation run \
  --config configs/hd_annotation/hd_pipeline_config.yml \
  --no-plots
```

Enable grouped sequence and aggregate QC plots:

```bash
python -m scripts.hd_annotation run \
  --config configs/hd_annotation/hd_pipeline_config.yml \
  --plots
```

For Slurm, edit the path block near the top of
`run_hd_annotation.sh` once and submit it without
arguments:

```bash
sbatch run_hd_annotation.sh
```

The launcher sources `scripts/configuration/env.sh`, activates the existing
environment at `$ScPPIenv`, validates inputs, and runs
`configs/hd_annotation/hd_annotation_hpc.yaml`. When `hmmer.cpus` or
`mobidb_lite.threads` is null/omitted, `SLURM_CPUS_PER_TASK` is used when
available. HMM searches execute serially and therefore do not multiply the
Slurm allocation.

## Configuration

HMM definitions and routing are separate. Each profile has one authoritative
path and one threshold policy; routing contains only profile IDs:

```yaml
hmms:
  pfam_homeodomain:
    path: /path/to/PF00046.hmm
    source: PFAM
    internal_threshold:
      mode: cut_ga
    post_filter:
      mode: none

  kn_homeodomain:
    path: /path/to/kn_homeodomain.hmm
    source: KN
    internal_threshold:
      mode: default
    post_filter:
      mode: domain_evalue
      value: 1.0e-5

hmm_routing:
  AaHD1: [pfam_homeodomain]
  AaHD2: [kn_homeodomain]
  AbHD1: [pfam_homeodomain]
  AbHD2: [pfam_homeodomain]

hmmer:
  executable: hmmsearch
  cpus: 8
  reuse_existing: true

hd_candidates:
  overlap_fraction: 0.5
```

Any group may route to multiple profiles. Undefined profile IDs, duplicate IDs,
unknown fields, and invalid threshold modes fail during configuration loading.
The fully annotated schema is
`configs/hd_annotation/hd_annotation_hpc.yaml`.

### HMM thresholding

There are two independent threshold layers.

1. **HMMER internal threshold** controls arguments passed directly to
   `hmmsearch` and therefore which hits HMMER reports. `default` adds no curated
   model cutoff flag. `cut_ga`, `cut_tc`, and `cut_nc` pass `--cut_ga`,
   `--cut_tc`, and `--cut_nc`, respectively.
2. **Pipeline post-filter** runs after Python parses HMMER `domtblout`. It
   decides which reported domain records are accepted for biological HD
   candidate construction.

The curated cutoff meanings are:

- `cut_ga`: the model curator's gathering threshold, normally chosen for
  family membership.
- `cut_tc`: the trusted cutoff, associated with high-confidence matches.
- `cut_nc`: the noise cutoff, marking the upper boundary of expected noise.

These modes require matching `GA`, `TC`, or `NC` metadata in every model in the
configured HMM file. The pipeline checks the metadata before executing
`hmmsearch` and gives the profile ID, file, and missing cutoff in its error.

Post-filter modes are `none`, `domain_evalue`, `domain_bitscore`,
`sequence_evalue`, and `sequence_bitscore`. `domain_evalue` means the
independent domain E-value from `domtblout` (`i-Evalue`), not the conditional
domain E-value and not an ambiguously named generic E-value. E-values accept
records at or below `value`; bit scores accept records at or above `value`.
Custom HMMs often lack a meaningful curated cutoff, so an explicit domain
E-value or bit-score post-filter can make their acceptance rule reproducible.
Different HMMs can and often should use different strategies.

#### Example 1: PFAM with GA cutoff

```yaml
internal_threshold:
  mode: cut_ga

post_filter:
  mode: none
```

HMMER performs model-specific curated thresholding. The Python pipeline accepts
the domains HMMER reported without imposing a second significance threshold:

```text
hmmsearch --cut_ga
        |
        v
HMMER domtblout
        |
        v
Python parser
        |
        v
post_filter: none
        |
        v
accepted HD hits
```

#### Example 2: custom/KN HMM with post-filtered E-value

```yaml
internal_threshold:
  mode: default

post_filter:
  mode: domain_evalue
  value: 1.0e-5
```

HMMER runs with its normal reporting behavior. The pipeline then accepts only
domains whose independent domain E-value is at most `1e-5`:

```text
hmmsearch with default reporting
        |
        v
HMMER domtblout
        |
        v
Python parser
        |
        v
post_filter: domain_evalue <= 1e-5
        |
        v
accepted HD hits
```

#### Example 3: intentional two-stage filtering

```yaml
internal_threshold:
  mode: cut_ga

post_filter:
  mode: domain_bitscore
  value: 25
```

This is valid and intentionally stricter: HMMER first applies the GA cutoff,
then the pipeline applies an additional domain bit-score requirement. The two
filters are not merged. Startup logging explicitly reports both and emits a
two-stage-filter warning so a very restrictive second threshold cannot be
overlooked.

For every configured HMM, runtime logging records its profile path, routed
groups, internal threshold, and post-filter. The same information is persisted
in `summary/resolved_hmm_configuration.tsv`, including the exact HMMER cutoff
flag and post-filter value.

### Biological HD candidate construction

Every domain record that passes its own profile's post-filter is retained in
`summary/hmmer_raw_hits.tsv`. Substantially overlapping `ali_from..ali_to`
intervals are clustered using `hd_candidates.overlap_fraction` relative to the
shorter interval, so several HMM profiles recognizing the same domain count as
one biological candidate.

Within a candidate, the representative is selected by lowest independent
domain E-value, then highest domain bit score, higher HMM model coverage, and
deterministic coordinate/ID tie-breaking. Its `ali_from..ali_to` interval
defines the selected HD boundaries. HMMER envelope coordinates remain QC data
only. Candidate support intersection/union intervals and supporting HMM IDs are
also QC data; they never expand or clip the representative interval.

### Removed configuration aliases and invariants

Obsolete global threshold keys such as `hmmer.filter_mode`,
`hmmer.domain_ievalue`, `hmmer.use_cut_ga`, and HMMER `report_*`/`include_*`
keys now fail with a migration message. Use the profile's
`internal_threshold` and `post_filter` blocks. `hmmer.cpu` became
`hmmer.cpus`, and candidate overlap moved to
`hd_candidates.overlap_fraction`.

Scientific invariants are intentionally not configurable: selected HDs always
use alignment coordinates, MobiDB-lite disorder always uses its consensus in
`mobidb` output, FASTA headers are always preserved, DeepLoc is always invoked
in table-only mode, and sequence plots are always grouped by the four analysis
groups. The old `domains` list is also removed; use named `hmms` plus
`hmm_routing`.

## Optional annotation stages

- MobiDB-lite uses only `prediction-disorder-mobidb_lite` as the consensus
  disorder anchor. Component annotations requested by `--extra` may be retained
  as descriptive fields but are not combined into disorder.
- DeepLoc2 runs once on the combined FASTA without attention plotting. Only
  sequence-level localization, sorting signal, `Nucleus` localization status,
  `Nuclear localization signal` status, and nucleus probability are retained.
- cNLS Mapper keeps monopartite and bipartite hits, coordinates, and scores
  separately. Cached or precomputed HTML supports offline compute nodes; a
  network-stage failure is logged without invalidating completed core stages.

DeepLoc and cNLS Mapper are never collapsed into a consensus.

## AF3 clipping semantics

For a protein with a selected HD, the first downstream MobiDB-lite consensus
disorder region clips the construct immediately before that region. If disorder
overlaps and extends past the HD, the construct is conservatively retained
through the HD end and flagged. With no downstream disorder the full protein is
retained. Proteins without a selected HD are excluded from the primary AF3
FASTA and written unchanged to `proteins_without_hd.fasta`.

## Output layout

```text
results/hd_annotation/
├── summary/
│   ├── protein_annotations.tsv
│   ├── hmmer_raw_hits.tsv
│   ├── hd_candidates.tsv
│   ├── resolved_hmm_configuration.tsv
│   ├── n_terminal_before_hd_summary.tsv
│   ├── short_n_terminal_candidates.tsv
│   ├── group_statistics.tsv
│   ├── nls_group_counts.tsv
│   ├── clipping_summary.tsv
│   └── qc_warnings.tsv
├── fasta/
│   ├── af3_structured_regions.fasta
│   ├── proteins_without_hd.fasta
│   └── clipping_qc.fasta
├── plots/                         # absent when plotting is disabled
│   ├── sequences/{AaHD1,AaHD2,AbHD1,AbHD2}/
│   └── aggregate/
└── intermediate/
    ├── hmmer/
    ├── mobidb_lite/
    ├── deeploc/
    └── cnls_mapper/
```

## Dependencies

The existing `$ScPPIenv` must provide Python 3.10+, PyYAML, pandas, Biopython,
and (only when plotting) matplotlib/seaborn. HMMER, MobiDB-lite, and DeepLoc2
are external executables selected by YAML. This threshold refactor adds no new
dependency. The core HMMER/MobiDB-lite/DeepLoc path does not require internet
access.
