# ColabDock A-alpha pilot configuration

This configuration runs a four-stage descriptive pilot over the 11 reference
A-alpha HD1/HD2 proteins. A-beta proteins and candidate/manual proteins are not
included. The triangular matrix contains 66 unordered pairs including the
diagonal. The pilot interaction table contains the nine explicit interactions
whose two endpoints remain in this subset.

All pilot results are isolated under `data/docking/colabdock`; the HADDOCK3
pipeline writes separately to `data/docking/hdockking`.

No classification model is trained. Stage 04 displays explicit labels,
rule-inferred labels and unknown pairs without creating predicted labels.

## Files

`pipeline.yaml` connects the stage YAMLs and defines inputs, output location,
the AF2 parameter directory and scheduler-wide settings. Relative paths are
resolved from `pipeline.yaml`.

`input_tables/pilot_proteins.tsv` is the reference-only A-alpha subset.
`input_tables/pilot_known_interactions.tsv` is the corresponding explicit
interaction subset. Update these deliberately; array manifests contain a hash
of the protein table and reject changed inputs.

## Stage 01: input preparation

`stage_yamls/01_input_preparation.yaml` controls residue selection and MvN
restraint construction.

| Setting | Meaning |
| --- | --- |
| `active_probability` | Minimum PeSTo protein-binding probability for an active residue. |
| `active_plddt` | Minimum AF3 pLDDT for an active residue. |
| `min_active_residues` | Minimum strict active residues needed for a protein to be dockable. |
| `max_active_residues` | Deterministic cap, taking the highest PeSTo scores first. This limits active-count bias. |
| `passive_mode` | `all_pre_hd` uses all pre-homeodomain residues passing passive thresholds; `threshold_neighbor` also requires proximity to a strict active residue. |
| `passive_probability` | Minimum PeSTo probability for a passive/candidate residue. Set to zero to make pLDDT the only confidence filter in `all_pre_hd` mode. |
| `passive_plddt` | Minimum AF3 pLDDT for passive/candidate residues. |
| `passive_radius_angstrom` | Neighbor radius used only by `threshold_neighbor`. |
| `mvn_target_mode` | `all_pre_hd` lets each active anchor target every pre-HD residue of its partner; `selected_candidates` limits targets to the partner's active and selected passive residues. |
| `mvn_required_fraction` | Fraction of bidirectional active-to-candidate statements that the MvN restraint requires. |
| `restraint_distance_angstrom` | ColabDock attractive-restraint cutoff. |

Only residues N-terminal to the annotated homeodomain can be active or passive.
The pilot uses `mvn_target_mode: all_pre_hd`, so passive thresholds and the
optional 6.5 Å neighbor rule do not narrow the MvN partner pool. They retain a
separate auditable passive selection. The stage writes consolidated audit and
restraint tables rather than a folder of small files for every pair.

## Stage 02: prediction

`stage_yamls/02_prediction.yaml` controls ColabDock inference and the GPU array.

| Setting | Meaning |
| --- | --- |
| `seed` | Deterministic JAX seed. |
| `seeds_per_pair` | Fixed to one for this pilot. |
| `rounds` | ColabDock optimization rounds. These are candidate-generation rounds, not replicate seeds. |
| `steps` | Backpropagation steps in each round. |
| `save_every_n_step` | Generation checkpoint interval inside per-job scratch. |
| `crop_length` | `null` disables segment cropping; an integer enables it for larger complexes. |
| `bfloat` | Use bfloat16 where supported. |
| `use_multimer` | Use AF2-Multimer parameters. |
| `cleanup.scratch` | Delete temporary `gen/` and `pred/` output after copying verified ranked results. |
| `array.pairs_per_task` | Pairs processed sequentially by each one-GPU array task. Current pilot value: ten. |
| `array.max_concurrent_tasks` | Maximum simultaneously running array elements. Default: four. |
| `array.requeue_limit` | Wall-time requeues allowed for an array element. |

The default partition is `lrz-hgx-a100-80x4`, with one 80 GB A100, four CPU
cores and 32 GB host memory per task. ColabDock/JAX is one-GPU-per-process.
Pairs within a task are processed sequentially, while different array tasks run
concurrently without putting competing predictors on one GPU. With 66 pairs
and ten pairs per task, the array contains seven elements; at most four run at
once. Completed pair receipts survive a task requeue or later resubmission. A
failed pair writes a compressed engine log under `logs/02_prediction/pairs/`,
and the task continues through the rest of its batch before reporting failure.
Every GPU task first verifies that JAX sees exactly one GPU and performs a small
matrix operation; its device and driver details are written to the Slurm log.

GPU jobs place ColabDock, JAX/XLA, and Matplotlib temporary files under
`data/docking/colabdock/02_prediction/scratch` and remove their job-specific
directory on exit. This avoids exhausting a compute node's shared `/tmp`.
Set `COLABDOCK_SCRATCH_ROOT` before submission to use another high-capacity
filesystem. The collector refuses to publish an incomplete prediction stage,
so scoring cannot start while any dockable pair is missing or has failed
verification.

Each successful pair initially retains the five models in `docked/summary.txt`.
Large generation and prediction ensembles never enter the shared data tree.

## Stage 03: scoring

`stage_yamls/03_scoring.yaml` runs PRODIGY on all five ranked models and derives
interface geometry.

This stage and `04_analysis` use the existing `hdockking` Conda environment,
which already contains the validated PRODIGY and plotting installations.
Stages 01 and 02 use `scommune-colabdock`. The `slurm.environment` field in
each stage YAML makes that choice explicit and configurable.

| Setting | Meaning |
| --- | --- |
| `top_models` | Ranked ColabDock models to score. Default: five. |
| `workers` | Concurrent CPU scoring workers. |
| `temperature_c` | Temperature used for ΔG-to-pKd conversion. |
| `prodigy_distance_cutoff_angstrom` | PRODIGY interfacial-contact cutoff. |
| `prodigy_accessibility_cutoff` | PRODIGY accessibility threshold. |
| `contact_cutoff_angstrom` | Pipeline residue-contact cutoff. |
| `cleanup.enabled` | Remove nonrepresentative PDBs only after all model metrics are written. |
| `cleanup.retain_models_per_pair` | One representative model is retained in the pilot. |

The representative is the model with the most favorable PRODIGY ΔG. Compact
model-level and pair-level TSVs retain the complete five-model measurements.
Changing scoring settings after cleanup requires rerunning affected predictions
because the other four structures have deliberately been removed. Preview that
regeneration with `python -m scripts.docking.colabdock slurm --force`, then add
`--submit` when the replacement GPU run is intended. Without `--force`, the
planner skips every pair with a verified completion receipt.

## Stage 04: analysis

`stage_yamls/04_analysis.yaml` attaches labels and creates descriptive plots.
Every plot has an independent boolean under `plots`. Figures are separated into
`heatmaps`, `distributions`, `metric_relationships`, `restraint_diagnostics`,
`model_variability`, and `pca` directories. Tables and reports have separate
directories.

The singleton rule means an allele represented by only one HD family can pair
positively with the opposite HD family from other alleles in the same
sublocus. It does not mean that only one protein instance may exist. Explicit
TSV labels override inferred rules. `nonself_opposite_hd_positive` remains
disabled.

Positive truth labels are green, negative truth labels red and unknowns gray.
Circles mark explicit evidence, x markers mark rule-inferred evidence, and
diamonds mark explicit evidence independently supported by the same enabled
rule. PCA is unsupervised and uses these truth labels only for display.

## Environment and model parameters

Create the environment as a normal named Conda environment:

```bash
bash scripts/docking/colabdock/environment/setup_environment.sh
```

The environment name is `scommune-colabdock`; it is installed beside the other
Conda environments, never under `data`. Its CUDA 11.3 runtime includes the
matching `ptxas` compiler required by the pinned JAX/XLA version; the GPU
preflight verifies compilation before any pair begins.

AF2 parameters are stored separately under `data/af2/model`:

```bash
bash scripts/docking/colabdock/environment/setup_af2_models.sh
```

Only the AF2 parameter bundle is required. Full sequence databases are not
needed by this template-based ColabDock run.

## Running and Slurm submission

Validation and a dry-run Slurm plan are safe on the login node:

```bash
python -m scripts.docking.colabdock validate
python -m scripts.docking.colabdock slurm
```

The dry run writes an immutable batch manifest but performs no inference. To
submit the dependency-linked workflow later:

```bash
python -m scripts.docking.colabdock slurm --submit
```

Prediction refuses ordinary local execution unless `--allow-local-gpu` is
supplied explicitly. All Slurm jobs use `--mail-type=NONE`.
