# ESMFold2 allele-aware monomer prediction and SAE annotation

## Optimized GPU installation

The production config selects `model.kernel_backend: fused`; the 20 trunk loops
and 200 diffusion steps are unchanged. Fresh optimized runs use an empty
`execution.reuse_from`, rather than importing older fallback-kernel results.

`install_optimizations.sh` installs FlashAttention 2.7.4.post1 from the official
ESM Python-3.12/Torch-2.11/CUDA-13 wheel release and xFormers 0.0.35 from the
PyTorch CUDA-13 index, without changing PyTorch. Conda-hosted libstdc++ >=14
is required; prediction/SAE wrappers put that environment's `lib` first.

```bash
sbatch scripts/esmfold2/validate_and_resubmit.sh
```

This job exercises xFormers, FlashAttention, rotary
and fused Triton kernels on a real GPU. Only a passing check triggers fresh
preparation and submission of prediction, QC and SAE jobs. Validation
failures do not silently launch unoptimized predictions. Package versions and
checksums are recorded in `model/installation.json` and the requirements lock;
the GPU check is saved as `model/optimization_gpu_check.json`.

Separate from AF3. The full native ESMFold2 checkpoint is used in single-sequence
mode. This first implementation does not search databases, supply MSAs, run
docking, or make biological acceptance decisions.

The current YAML runs **11 labelled full-length A-alpha reference proteins**,
one seed per protein (`seeds: [1]`). Three `_cand_` records co-located in the reference FASTA
are excluded and reported, not silently counted as reference controls.

## Installation

```bash
bash scripts/esmfold2/install.sh
conda run -n esmfold2 python scripts/esmfold2/pipeline.py preflight
```

Code lives in `scripts/esmfold2/`, configuration in `configs/esmfold2/`, and
all outputs and model assets under `data/esmfold2/`. Python packages live in the
named Conda environment `esmfold2`; `data/esmfold2/model/` contains only the
checkpoint, Hugging Face cache, lock file and installation audit. Existing
AF3/embedding environments are untouched.
The ESM source and model revisions are pinned. The downloaded checkpoint bundles
ESMC-6B. Its local CCD asset is used explicitly; prediction runs offline.
`data/esmfold2/model/installation.json` records versions and complete checkpoint
SHA256 hashes; `requirements.lock.txt` beside it records resolved package versions.
Workers check installed source identity, checkpoint metadata and shard sizes.
For a full checkpoint integrity audit rerun `installation.py` without `--record`.
The native package uses PyTorch 2.11 / CUDA 13. An A100-or-newer GPU **and a
compatible NVIDIA driver** are required; installation/import success is not a
GPU inference test. Do not substitute the older P100/V100 queues.

`install.sh` also installs the pinned SAE and its Parquet annotation dictionary.
To add only those assets to an existing environment:

```bash
conda run -n esmfold2 python -m pip install 'pyarrow==22.0.0'
conda run -n esmfold2 python scripts/esmfold2/pipeline.py install-sae
```

SAE weights and annotations live in `data/esmfold2/model/sae/`; their exact
Hugging Face revisions and SHA256 inventory are checked before submission and
annotation. Workers run offline. No new Conda environment is created.

## Inputs and single configuration

Edit `configs/esmfold2/config.yaml`. Paths resolve relative to that YAML, not the working directory.
Unknown/missing configuration keys fail validation.

FASTA IDs must begin `Aa<allele>_HD1_`, `Aa<allele>_HD2_`, or the corresponding
`Ab` prefixes. Numeric alleles and `NOVEL<number>` labels are accepted;
unassigned/ambiguous labels (`Aax`, `Abx`, mixed labels) are excluded and reported.
The remainder of each ID, including true/artificial strain-instance suffixes,
is preserved verbatim. Internal hashes provide safe filenames, not new biological
names. Identical sequences with different IDs remain separate protein records.

The current reference-only pilot sets `require_assigned_predictions: false`.
For production predictions, add allele-labelled prediction FASTAs and turn that
guard back on; preparation then refuses a reference-only run when no assigned
predictions are found.
Reference FASTA inputs are explicit; reference status is not inferred by sequence
similarity. Predicted proteins may never become AF3 reference controls.

`inputs.subloci: [Aa]` selects alpha. For beta, add its predicted and reference
FASTA paths and select `[Ab]` or `[Aa, Ab]`. Use a new output directory for an
independent experiment. Full-length sequences are retained. Invalid amino acids
are rejected, not silently replaced; X is accepted, one terminal `*` is removed.
The length cap is explicit and excluded records are reported.

## Stages and submission

1. **Preparation** (`preparation/`) validates FASTAs and writes a content-addressed immutable
   manifest, TSV target map, exclusion report and summary.
2. **Prediction** (`prediction/`) runs a real Slurm array, four similar-length proteins per
   task by default, loading the model once per task. Eight CPUs, 64 GB host RAM,
   one A100 and at most four concurrent tasks are initial resource choices.
   With `sae.enabled: true`, a read-only hook also saves ESMC **layer-60 hidden
   states** once per unique sequence. The hook does not change tensors, random
   seeds, dropout or folding settings. It strips verified BOS/EOS/padding tokens
   and checks the exact sequence. Stored shape is `[protein_length, 2560]`,
   float32 (the captured model computation itself uses bf16).
3. **QC** (`quality_control/`) runs after **any** array completion, so failures are still counted.
   It returns a nonzero status if any protein lacks its requested models.
4. **SAE annotation** (`sae_annotation/`) runs on CPU after QC, including when QC
   reports partial failures. It applies the fixed ESMC-6B layer-60 hidden-state
   SAE (TopK=64, 16384 features), joins descriptions, and writes tables/PNG plots.
   Missing embeddings are reported and produce a nonzero exit; existing
   captures can still be annotated even when no selected structure is available.

```text
preparation -> prediction array + layer-60 capture -> QC -> SAE annotation/plots
```

Only `pipeline.py`, shared `common.py`/`structures.py`, installation utilities and
documentation remain at the script root. Each stage owns its Python code and
shell entry point. Former smoke-test scripts/configuration have been removed;
their old data outputs are retained as provenance and possible reuse sources.

GPU and QC partitions and their optional QoS values are explicit in the YAML.
`slurm.partition` accepts a comma-separated Slurm partition list. The current
reference pilot lists the full-GPU DGX A100 80 GB, HGX A100 80 GB and HGX H100
94 GB queues. This remains **one array**: each task runs once on whichever
eligible partition Slurm schedules it on, with one GPU and unchanged folding
settings. MIG, P100/V100 and restricted MCML queues are not included. A broader
partition list improves eligibility but does not guarantee immediate dispatch.
The LRZ CPU QC job uses `qc_qos: cpu`; `qos: null` leaves the GPU QoS at the
account default.

```bash
bash scripts/esmfold2/preparation/run.sh
# Substitute the manifest path printed by preparation:
conda run -n esmfold2 python scripts/esmfold2/pipeline.py submit \
  --manifest /absolute/path/to/manifest.json
# The command above is a dry run. Add --execute to actually submit.
```

The submission command creates an array, an afterany-dependent CPU QC job and,
when enabled, a CPU SAE job depending on QC with afterany. The SAE stage uses
4 CPUs / 16 GB / 4 hours; no extra GPU is needed for its CPU inference/plots.
No jobs are submitted by installation or preparation. A second submission of the
same run requires `--resubmit`; check the first job is finished before doing so.
Per-task locks prevent concurrent writes. Successful samples are resumed only
when their fingerprints and output checksums match. Failed/interrupted samples
are retried; successful ones are retained. Input/config/code changes create a
different run fingerprint. Editing code invalidates old manifests: prepare again.
The saved manifest, not a later edited YAML, controls already submitted tasks.

Run stages individually:

```bash
bash scripts/esmfold2/prediction/run.sh /absolute/path/to/manifest.json
bash scripts/esmfold2/quality_control/run.sh /absolute/path/to/manifest.json
bash scripts/esmfold2/sae_annotation/run.sh /absolute/path/to/manifest.json
```

Prediction requires a GPU allocation; the task index comes from
`SLURM_ARRAY_TASK_ID` (default zero). The Python `predict` command also accepts
`--task-index`.

## Reuse and existing predictions

The current output root and roots in `execution.reuse_from` are searched for
prior immutable manifests and successful, checksum-verified monomer samples.
Reuse requires identical sequence, seed, model/source revisions, loop count,
sampling steps, LM dropout/masking and kernel backend. Protein names, QC options
and SAE plotting options do not affect the folding identity. Reused samples are
copied into the new run with source provenance and a new manifest fingerprint;
their structure sequence and copied checksums are checked. Partial/failed samples
and multimer smoke-test outputs without normal pipeline manifests are not reused.
Matching captures are reused too; otherwise only ESMC extraction is run for an
already folded protein. This requires a GPU allocation but **does not refold it**.

For legacy manifests, explicit extraction and annotation commands are available:

```bash
# In a GPU allocation; repeat per original array task index as needed:
conda run -n esmfold2 python scripts/esmfold2/pipeline.py extract-sae \
  --manifest /absolute/path/to/old/manifest.json --config configs/esmfold2/config.yaml --task-index 0
# CPU; no structure prediction and no embedding recomputation:
conda run -n esmfold2 python scripts/esmfold2/pipeline.py sae \
  --manifest /absolute/path/to/old/manifest.json --config configs/esmfold2/config.yaml
```

These postprocessing commands verify the manifest digest but permit an older
code snapshot. The optional config supplies **only SAE settings**; the original
folding model and run directory remain unchanged. Normal prediction still
rejects manifests whose code has changed. Reprepare after changing pipeline code.

## Seeded models and selection

The current reference run uses `seeds: [1]`: **one model per protein**.
A longer list (for example `[1, 2, 3, 4, 5]`) requests independent seeded folds,
each generating one diffusion sample, not independent biological replicates.
Running multiple seeds sequentially reduces peak memory and varies upstream
stochastic masking as well as diffusion. Explicit settings: 20 trunk loops,
200 requested sampler schedule steps, LM dropout 0.3, LM mask fraction 0.
The upstream sampler may truncate its noise schedule; the requested step count
is not a claim about the exact number of denoising evaluations.

All requested mmCIFs and confidence archives are kept. The monomer representative is
highest pTM, with mean residue pLDDT and then lowest seed as deterministic ties.
ipTM is not used for monomer ranking. A representative is published only after
all requested models succeed. Native raw pLDDT is 0–1, whereas its mmCIF writer
scales atom pLDDT to 0–100. We average those mmCIF atom values per residue;
there is no second multiplication.

## Outputs and QC interpretation

```text
data/esmfold2/reference_Aa/
  manifests/<fingerprint>/manifest.json, targets.tsv, excluded.tsv, summary.json
  runs/<fingerprint>/
    predictions/<target_key>/seed_<seed>/model.cif, confidence.npz, metrics.json, status.json
    predictions/<target_key>/selection.json
    selected/<target_key>.cif
    tasks/, logs/, submission.json
    qc/
      summary.json
      tables/
        sample_status.tsv, samples.tsv, proteins.tsv, residue_confidence.tsv
        regions.tsv, allele_summary.tsv, af3_shared_references.tsv
      plots/alleles/*.png
      plots/af3/shared_reference_confidence.png
    sae/
      embeddings/<sequence_sha256>/layer60.npz, metadata.json
      proteins/<target_key>/activations.npz, provenance.json, top_feature_residues.tsv
      tables/features.tsv, protein_status.tsv, category_overlap.tsv
      plots/proteins/<target_key>.png
      plots/feature_activation_distributions.png
      plots/protein_peak_activation_distribution.png
      plots/overlapping_category_counts.png, category_overlap.png
      summary.json, annotation_complete.json
```

Allele plots are paginated (12 alleles/page) with separate HD1/HD2 panels. Each
point represents one selected model per protein. Predicted proteins are circles;
references are diamonds. Boxes summarize predictions only, with protein counts
shown separately from reference counts. Plots include pLDDT, pTM, low-confidence
fraction, mean PAE, across-model confidence SD and model-to-model CA RMSD.
Seeds are never counted as separate strains. With one seed there is no
between-model variability estimate; a model-to-model RMSD is not estimable.

Per-residue confidence and complete PAE matrices remain available for detailed
inspection. Optional `qc.regions_tsv` columns are `protein_id`, `region`, `start`,
`end` (1-based inclusive); these enable homeodomain/N-terminal region summaries
without guessing domain boundaries. When absent, region QC is explicitly marked
not configured. CA continuity and nonadjacent CA proximity are simple geometric
alerts, **not** comprehensive stereochemical/all-atom clash validation.

AF3 comparison requires an explicit reference input, `_ref_` in the protein ID,
the exact same ID in the successful AF3 submission manifest, and a corresponding
AF3 model. The AF3 sequence/hash and predicted chain are verified. Cropped AF3
models must map to a unique exact contiguous segment of the ESMFold2 input.
Only that shared region is used for CA RMSD and confidence comparison; whole-model
pTM values are not compared across different lengths. All skips have reasons.
Manually nominated `_cand_` records are not silently treated as references.
AF3 agreement and high confidence are supporting evidence, not proof of correct
structure or a reliable docking interface.

## SAE interpretation and plot denominators

The SAE interprets sequence-model hidden states, **not folding-trunk states or
3D coordinates**. Its exact layer/codebook is fixed because descriptions are
specific to that model. The native SAE performs per-residue z-score preprocessing
internally; we do not apply a second z-score. Raw sparse outputs and normalized
scores (`raw / UniRef90 maximum * UniRef90 IDF`) are both retained, along with
per-residue reconstruction MSE. Values outside the reference normalization range
are not clipped. Each residue stores 64 feature IDs/magnitudes rather than a
dense 16384-column matrix; zero-valued TopK slots are not counted as active.

The dictionary's descriptions are agent-generated hypotheses, not experimental
annotation. Its thresholds are exported as reference-only values because their
score-scale semantics have not been independently verified. No feature-based
biological acceptance/rejection or docking decision is made.

Plots include:

- Per-protein feature tracks: strongest features ranked by normalized peak,
  full-length residue numbering, pLDDT when a selected model exists and optional
  `qc.regions_tsv` overlays. TSVs map top features to chain A sequence positions;
  original structure/confidence files are not modified.
- Activation/coverage distributions: one point per protein per displayed feature,
  including zero activation for absence; HD classes have distinct colours.
- Per-protein maximum activation distributions: filled histograms, not outlines.
- Category overlap counts and Jaccard heatmaps: **only the top displayed features
  per protein**, with raw activation > 0, and categories deduplicated at each
  residue. They show overlapping model interpretations, not multiple verified
  functions. Changing `sae.top_features` changes this exploratory overlap scope.

Every plot shows `n` with explicit protein/residue units; legends and heatmap
tiles supply the applicable subgroup/shared-residue counts. Identical sequences
with different protein IDs remain separate catalogue records, but summary JSON
also reports unique-sequence counts. Folded seeds are never treated as
independent SAE observations. Postprocessing can be rerun from saved
activations without downloading assets or repeating inference.

Official resources: [SAE model](https://huggingface.co/biohub/ESMC-6B-sae-layer60-k64-codebook16384),
[feature dictionary](https://huggingface.co/datasets/biohub/ESMC-SAE-Features).

## Tests

```bash
conda run -n esmfold2 python -m pytest -q tests/test_esmfold2_pipeline.py
```
