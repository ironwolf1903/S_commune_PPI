# Allele-tree configuration

`pipeline.yaml` is the scientific configuration for the staged tree pipeline.
Paths are resolved relative to this folder. The active run selects A-alpha
only and full-length amino-acid sequences aligned with MAFFT `--auto` on CPUs.
It does not reuse the pre-homeodomain clustering slices. Cached contextual
residue embeddings are used only when selecting the vcMSA alternative.

## Submit

From the project root, using the dedicated `hd-tree` environment:

```bash
conda activate hd-tree
python scripts/tree/00_pipeline/submit_pipeline.py --config configs/tree/pipeline.yaml --dry-run
python scripts/tree/00_pipeline/submit_pipeline.py --config configs/tree/pipeline.yaml
```

For the independent **A-beta-only** run:

```bash
python scripts/tree/00_pipeline/submit_pipeline.py --config configs/tree/pipeline_mat_Ab.yaml
```

`pipeline.yaml` retains the A-alpha run at `data/tree/full_length/`.
`pipeline_mat_Ab.yaml` selects only AbHD1/AbHD2 and writes to
`data/tree/full_length_mat_Ab/`, including its own facing-tree PNG under
`04_visualization/mat_Ab/`. Do not simply change the sublocus selection while
keeping the A-alpha output root: initialization archives the **entire** named
run, not only the selected HD classes. Archiving the independent A-beta root
cannot move or overwrite the A-alpha results. Both runs share read-only input
FASTA/cache/assignment files and the documented outgroup assets.
The A-beta configuration uses **5,000 UFBoot** and **1,000 SH-aLRT** replicates;
the A-alpha configuration remains unchanged. More bootstrap replicates improve
the precision/stability of support estimates, not necessarily their values,
and cannot compensate for unreliable alignment or model assumptions.

If the new external-homologue embeddings are not ready, add
`--dependency JOB_ID`. Preparation will wait for that Slurm job to succeed.
The submitter then chains preparation, a per-HD alignment array, a per-HD
inference array, and visualization, all with successful-completion dependencies.
No alignment or model inference is performed by the submission command.

The submitter freezes a resolved configuration and records commands/job IDs
under `data/tree/submissions/<timestamp>_<config-hash>/`. This directory is
outside `output.directory`, so archiving the previous run cannot remove the
submission manifest or Slurm logs. Output stages have stable names under
`data/tree/full_length/`; `existing_output: archive` moves any previous named
run into `data/tree/archive/` before preparation.

## Scientific choices

- `inputs.embedding_config`: generation YAML describing the full-length
  source FASTAs and residue H5 caches. Existing contextual states are reused.
- `inputs.allele_assignments`: final protein-to-allele assignment audit. Noise
  or explicitly excluded proteins without an assigned allele are not ingroup
  tree tips. Reference records can be included independently.
- `inputs.outgroups`: TSV with `protein_id`, `hd_class`, `sequence_file`,
  `residue_h5`, and `residue_dataset`; optional `source`. Entries are selected
  by class. In vcMSA mode their residue vectors must exist and match the full
  sequence. In MAFFT mode residue columns are not needed for outgroups.
- `selection.subloci`: `[mat_Aa]`, `[mat_Ab]`, or both. There is one master
  alignment and tree per HD class, never a combined HD1/HD2 alignment.
- `preparation.region`: `full_length` (current scientific request) or
  `pre_homeodomain` for a deliberately different analysis; outgroups must be
  prepared for the same region. `deduplicate: true` collapses 100% identical
  sequences only within a class and preserves every original allele/member
  in a deduplication audit. Counts are protein records, not unique strains.
- `alignment.engine`: `vcmsa` uses the cached residue representations;
  `mafft` uses amino-acid sequences and requires no GPU. MAFFT strategy can be
  `auto`, `localpair`, or `globalpair`. vcMSA `cpu_only` switches its FAISS
  search between CPU/GPU; much of vcMSA graph refinement remains CPU work.
  `alignment.seed` fixes Python/NumPy/Torch/igraph random generators and the
  child's Python hash seed. This improves reproducibility, not guaranteed
  bitwise identity across GPU hardware, numeric tie-breaking, or library versions.
- `inference.model`: `MFP` performs model selection rather than silently
  assuming a fixed substitution model. The seed, bootstrap/alrt counts, and
  site filters are explicit. The unfiltered master alignment and retained
  column audit remain available.
- `inference.rooting.enabled`: optional explicit outgroup rooting. An
  exclusive outgroup edge is required; an MRCA containing ingroup sequences
  is not an acceptable root. No midpoint-root fallback is invented. Unrooted
  trees are always retained for comparison. Each outgroup must also share at
  least `minimum_shared_ingroup_sites: 30` canonical occupied sites and
  `minimum_shared_fraction: 0.1` with ingroup sequences in the retained MSA;
  failure preserves an explicitly unrooted result. This is a minimal overlap
  check, not proof of positional homology or root support.
- `visualization`: rendering-only options documented in the script README.
- `execution.existing_output`: `archive`, `error`, or `resume`. Resume requires
  matching resolved scientific configuration; it is not permission to mix runs.

## Queue and CPU/GPU settings

Compute allocation is deliberately separate from biological settings. Defaults
are 4 CPUs/16 GB for preparation and plotting; 16 CPUs/64 GB/24 h for alignment;
16 CPUs/32 GB/8 h for inference. Alignment/inference CPU counts are the two
scientific `threads` values and are checked against the Slurm allocation.
Set `inference.auto_threads: true` to let IQ-TREE benchmark the efficient thread
count for each alignment (`-T AUTO --threads-max <inference.threads>`). The
integer `inference.threads` still sets the Slurm CPU request and the maximum
IQ-TREE may use. This can avoid thread overhead for short alignments while
retaining the configured model search, seed, and support calculations. The
default `false` preserves fixed-thread execution for existing configurations.

CPU defaults: `--cpu-cluster lrz --cpu-partition lrz-cpu --cpu-qos cpu`.
GPU defaults: `--gpu-cluster lrz --gpu-partition lrz-dgx-1-v100x8`; only vcMSA
with `cpu_only: false` receives one GPU. The installed FAISS wheel supports
Volta/V100 and later, **not P100**. Use `--gpu-partition lrz-v100x2` as another
V100 queue. `--array-concurrency 2` permits the two A-alpha classes to run
independently. `--align-mem`, `--align-time`, and analogous stage options
override other resource limits; `--help` lists all options.

For a CoolHPC CPU-only MAFFT run, set `alignment.engine: mafft` and submit with:

```bash
python scripts/tree/00_pipeline/submit_pipeline.py \
  --cpu-cluster biohpc_gen --cpu-partition biohpc_gen_normal --cpu-qos ''
```

## Outgroup interpretation

The Coprinopsis candidates are matching HD1/HD2 mating-type homologues, not
generic homeobox proteins. Their full verified sequences, UniProt/NCBI
accessions, checksums, and primary-paper rationale are recorded under
`data/tree/reference/`. Corresponding a/b locus names do **not** establish
one-to-one orthology across species; rooted allele relationships remain
conditional gene-tree hypotheses.

Full-length input retains conserved HD and mating-protein domains, but does
not make divergent N termini or disordered tails reliable alignment evidence.
Inspect master-alignment column QC and retained-site coverage for every
outgroup; occupancy filtering alone is not a test of homology. A single
outgroup cannot test its own monophyly, exclude long-branch attraction, or
provide independent confidence in the root. Do not interpret the optional
root as the ancestral mating specificity or a species-tree reconstruction.
