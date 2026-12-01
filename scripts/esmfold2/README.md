# ESMFold2: allele-aware monomers, explicit multimers and SAE annotation

## Configuration and runs

All settings live in `configs/esmfold2/config.yaml`. Select one named run:

- `Aa_monomer`: assigned full-length A-alpha predictions plus curated references.
- `Ab_monomer`: assigned full-length A-beta predictions plus curated references.
- `multimer`: explicit HD1/HD2 pairs from a TSV; never automatically submitted
  alongside the monomers.

Code lives here, packages in the named Conda environment `esmfold2`, and all
outputs and model assets in `data/esmfold2/`. The installed checkpoint and ESM
source commit are pinned in the YAML and checked before prediction. Source
FASTA files and allele-definition outputs are read-only inputs.

`inputs.allele_directory` points to the completed allele-definition run. Its
assignment, reference-membership and gene-numbering TSVs provide the cluster and
slot identity. Both reference `HD1.2` and prediction `HD1-2` suffixes are
accepted; inconsistent or missing catalogue joins fail preparation. Reference
status comes from the YAML FASTA `source: reference`, not a required `_ref_`
header token. Thus `_cand_manual_` entries in those FASTAs are included too.
If an entry is absent from the sources-derived reference-membership table,
preparation follows `cluster_id_mapping.tsv` back to its original clustering
TSV, joins the exact protein ID and maps its non-noise cluster to the allele's
gene slot. Missing, noisy or ambiguous evidence fails preparation rather than
guessing a cluster. The additional evidence files are checksummed in the manifest.
Unassigned proteins, unselected subloci and proteins above the configured length
cap are explicitly recorded in `excluded.tsv`.
Only the assigned prediction FASTAs are included: noise-excluded proteins and
the earlier manual exclusion do not enter production folding.

## Deduplication

Preparation collapses records only when their **entire amino-acid sequences,
assigned allele, HD family and cluster are identical**. No similarity cutoff or
fragment matching is involved. A different allele or cluster always keeps a
separate target. Conflicting gene slots within an otherwise identical group
are an error.

The representative is a reference when present, then the lexicographically
smallest protein ID. Every member survives in `deduplication.tsv` and in the
target's `identity.json`, including source FASTA, predicted/reference status,
original ID, representative ID, cluster, gene slot, sequence checksum and group
size. The stable target key hashes the biological deduplication key and sequence,
so changing FASTA order cannot rename target folders. Hashes identify folders;
exact sequence comparison determines equality.

QC counts folded variants rather than inflating sample size with identical
records. TSV columns `member_count`, `reference_count` and `predicted_count`
retain multiplicity. Reference-containing groups use reference markers; their
predicted aliases remain available in the mapping. AF3 comparison checks every
reference alias independently, even if it is not the chosen representative.
Manual references are eligible for AF3 comparison only if the same exact ID was
successfully submitted there and the sequence/structure checks also pass.

## Stages and execution

`pipeline.py` is the command-line entry point. Installation lives in `setup/`.
The stage implementations and their Slurm launchers live in `preparation/`,
`prediction/`, `quality_control/`, `sae_annotation/`, `visualization/` and
`af3_comparison/`. Both monomers use this same set of scripts.

1. Preparation validates inputs, deduplicates them, and writes an immutable
   content-addressed manifest and input checksums.
2. Prediction runs a Slurm GPU array. Each task loads the model once, then folds
   its configured targets. Automatic sizing batches proteins into at most 20
   array tasks per run, with 8 CPUs, 64 GB host memory, one A100 80 GB or H100
   94 GB, and at most four concurrent tasks **per run**. Wall time is estimated
   from successful longest-protein smoke tests, not fixed per protein.
3. QC runs on CPU after any array completion, recording failures as well as
   successes and producing per-target and allele-level confidence plots.
4. SAE annotation runs on CPU after QC for monomers. It reads saved ESMC
   layer-60 states, writes feature tables and combines feature tracks with
   pLDDT in a per-protein plot.
5. Optional allele structure visualization runs on CPU after successful SAE
   (`afterok`). It uses the existing models and activation caches; it does not
   refold proteins or rerun SAE. Smoke and multimer runs do not schedule it.
6. The paired monomer submission queues one shared CPU comparison with AF3.
   It starts after both production QC jobs succeed and can run alongside SAE
   and visualization. Files for this stage live in `af3_comparison/`.

```bash
bash scripts/esmfold2/preparation/run.sh --run Aa_monomer
bash scripts/esmfold2/preparation/run.sh --run Ab_monomer
# Use the exact manifest path printed by preparation:
conda run -n esmfold2 python scripts/esmfold2/pipeline.py submit \
  --manifest /absolute/path/to/manifest.json
# Add --execute to submit; without it the commands are only displayed.
```

`prepare --run Aa_monomer --smoke` (likewise Ab) makes a separate smoke run with
the longest eligible deduplicated target, one target per task, and reuse
disabled. Its output is under `<run>/smoke/`. Submit it through the same command
to exercise real inference, QC and SAE. Passing synthetic tests alone does not
establish GPU compatibility or realistic runtime.

Repeated submission needs explicit `--resubmit`. Check the existing job first.
Per-task locks prevent concurrent writes. Changing code or configuration requires
preparation again; submitted tasks read immutable manifests. Already validated
samples resume only when fingerprints and file checksums agree. QC and SAE use
afterany dependencies so incomplete predictions are reported; both exit nonzero
when required outputs are missing.

### Automatic batching and time estimates

`execution.auto_resources` is either `null` (manual `targets_per_task` and
`slurm.time`) or a strict mapping with `smoke_manifests`, `max_array_tasks`,
`safety_factor`, and `overhead_minutes`. Smoke preparation itself always bypasses
automatic sizing and folds one target.

For N deduplicated proteins and a cap C, the batch size is `ceil(N / C)`.
The time budget is `safety_factor * (model_load_seconds + batch_size * seed_count
* longest_smoke_fold_seconds) + overhead_minutes * 60`, rounded up to 15 minutes,
with `slurm.time` retained as a minimum. All targets conservatively use the
longest-protein runtime; no runtime savings from cache reuse are assumed.
The chosen settings and smoke provenance are saved in `resource_plan.json`
beside the manifest. The model stays loaded across proteins in the same task.

Preparation checks sample checksums, complete QC/SAE, matching folding settings,
and that the smoke covers the longest target. It permits scheduling-only changes
since the smoke, but changes to prediction code or structure parsing require a
new smoke. Estimates are safety margins, not a guarantee across GPU models.

The GPU QoS currently allows 50 submitted tasks per user. `%4` only limits
concurrency, not submitted tasks. A cap of 20 per run leaves room for both
monomer arrays, but unrelated queued jobs still count: check `squeue -r -u "$USER"`
before submission. Aalpha can be submitted first; preparing Ab does not submit it.

Production resources should be reviewed against the longest-protein smoke timings.
The CPU wrapper `preparation/submit_after_smoke.sh` takes pairs of smoke and
production manifests and is scheduled after successful smoke SAE jobs. It checks
both runs completely before submitting either production array: model settings,
longest-length coverage, sample checksums, capture and annotation completeness.
The production wall time must exceed four times measured load/fold time plus
ten minutes; otherwise the gate stops for resource adjustment. Its audit is
saved as `smoke_gate.json` in each production run. A failed upstream job cancels
the gate through Slurm dependencies; it never triggers full GPU submission.
`targets_per_task` controls task batching, not concurrency;
`slurm.max_concurrent` controls simultaneously eligible array elements. A comma
separated partition list makes each task eligible on any listed partition;
it does not create duplicate submissions.

## Allele structural overlays (optional stage 05)

`visualization` in the shared YAML selects subloci, the HD-annotation TSV, SAE
feature ID (default F11986), the minimum fitting pLDDT/number of positions and PNG
resolution. Aalpha currently produces separate HD1 and HD2 figures with one
panel per observed allele (8 HD1, 9 HD2); Aa1 has no HD1. All unique full-length
variants contribute once. Titles distinguish model counts from represented
sequence records. No model coordinates or monomer outputs are changed.

Displayed residues are 1 through the selected homeodomain **envelope end**,
inclusive. Annotation joins use exact reference IDs or the original predicted
IDs retained through allele renaming/deduplication; conflicting boundaries fail.
Within each allele, an available reference with the highest mean fitting-region
pLDDT is the anchor; otherwise the highest-confidence predicted model is used.
`fit_region` selects `pre_hd` (residues before the envelope), `hd` (the envelope),
or `pre_hd_plus_hd` (residue 1 through the envelope end; current selection).
The displayed fragment remains identical for every fitting choice. No C-terminal
tail participates. Global BLOSUM62 alignment of the selected regions establishes residue pairs.
A proper rigid-body C-alpha fit uses only paired positions meeting `min_plddt`
in both models. At least `min_fit_positions` are required; insufficient evidence
fails rather than silently dropping a model or fitting uncertain residues.
Per-model fitted RMSDs and exact fitted position pairs are saved as TSVs. The
additional `hd_rmsd_after_fit_A` reports HD displacement under that same transform,
without a second HD refit. A failing pre-HD fit never silently falls back to HD.

`representation: cartoon` draws secondary-structure cartoons: helix ribbons,
strand arrows and coil tubes. Secondary structure is assigned from full-model
C-alpha geometry using [Biotite P-SEA](https://www.biotite-python.org/latest/apidoc/biotite.structure.annotate_sse.html),
then cropped to the displayed region. This is geometric annotation of a predicted
model, not experimentally determined secondary structure. Cubic interpolation
is only for rendering; fits use original coordinates. No PyMOL, GPU, or new
folding/SAE inference is needed. `representation: ca_trace` retains the simpler
backbone view. Both use orthographic projection along the reference-derived
principal axes; cartoon surfaces are depth-sorted and shaded.
Colour is the saved SAE score `raw / UniRef90 maximum * IDF`, using the same scale
across both figures; missing F11986 in a residue's sparse TopK cache means zero
activation. Reference-containing models have thicker outlined traces in
`ca_trace` mode; cartoon mode reports reference counts in the panel title.
Low-pLDDT traces are faint, while low-pLDDT cartoons are lightened to avoid
transparency artifacts. Large C-alpha discontinuities are not drawn as bonds.
`panel_fill` (0.3–0.98, currently 0.94) controls occupancy of the existing panels:
higher values give larger structures, not larger figures. Each panel auto-fits
all its structures, including ribbon thickness, without cropping. Consequently,
spatial scales differ between panels (stated on the figure). Within a panel,
all models always share one scale and camera. A rigid fit cannot remove
conformational differences; HD-only fitting deliberately leaves N-terminal
orientation differences visible. Fitting both regions distributes these residuals.
Feature descriptions are exploratory associations, not confirmed functions or
probabilities. RMSD reports agreement on the fitted core, not whole-protein
accuracy, and repeated predictions for an identical sequence are not counted.

For an existing completed run, submit only this CPU stage:

```bash
sbatch --partition=lrz-cpu --qos=cpu --cpus-per-task=2 --mem=8G --time=01:00:00 \
  --output=SLURM/esmfold2_overlays_%j.out scripts/esmfold2/visualization/run.sh \
  /absolute/path/to/manifest.json /absolute/path/to/configs/esmfold2/config.yaml
```

Outputs: `runs/<run>/visualization/<report_hash>/overlays/`, `rmsd_shifts/`, `tables/`, and
`summary.json`; `visualization/latest.json` points to the successful report.
The report records model/activation checksums, annotation checksum, feature
description, parameters and fit positions. Changing display settings creates
a separate report folder. Future prepared runs schedule this stage automatically
when enabled for their sublocus. Aα produces an HD1 and an HD2 overlay sheet.
Aβ produces one sheet per allele with an independent fit and panel per numbered gene slot.
RMSD sheets group panels by HD type. Each model is compared with its panel anchor
in 20-residue windows stepped by five anchor residues. A window needs at least
16 aligned residue pairs. Blue curves use the selected fragment transform,
orange curves refit the window itself. Both curves include low-confidence positions.
The TSV gives coverage and mean model pLDDT for interpreting the curves.

## Shared AF3 comparison

From the project root, use the same entry point for both production monomers:

```bash
python scripts/esmfold2/pipeline.py submit-monomers --aa "$AA_MANIFEST" --ab "$AB_MANIFEST" --execute
```

Supply the two production manifest paths in the esmfold2 Conda environment.
Omit `--execute` for a preview. Each run gets its own prediction, QC, SAE and
visualization jobs. The paired command (and the gate when given both runs)
queues one 2-CPU, 4 GB, 20-minute AF3 job dependent on both successful QCs.
For monomers already submitted individually, use `submit-af3 --aa "$AA_MANIFEST" --ab "$AB_MANIFEST"`
with the same entry point. Repeating the scheduling command for the same QC job IDs
uses the submission receipt. Each stage invocation saves its results under
`data/esmfold2/comparisons/af3/<Aa fingerprint>_<Ab fingerprint>/`.
To regenerate from completed runs, including historical runs whose Slurm job IDs
have expired, use `PYTHONPATH=scripts python -m esmfold2.af3_comparison.report AA_MANIFEST AB_MANIFEST OUTPUT_DIR`.
The table retains skipped controls and reasons.
The figure includes only reference records compared over the exact matched sequence.

## Folding settings and model reuse

`seeds: [1]` means one model per target, using the same seed for all targets.
The installed native API defaults of **20 trunk loops and 200 denoising steps**
are retained, with one diffusion sample, LM dropout 0.3 and LM masking 0.
Denoising steps are internal refinement steps, not 200 separately saved models.
One seed does not estimate uncertainty across model samples.

Monomers are selected by pTM, then mean pLDDT, then lowest seed. Multimers use
ipTM first, then the same tie-breakers. pLDDT is read from mmCIF on the 0–100
scale; pTM/ipTM are 0–1, PAE is in angstroms. More refinement is not a guarantee
of a correct interface.

`execution.reuse_from` lists previous pipeline roots. Verified exact-sequence,
seed, model, kernel and folding-parameter matches can be copied with provenance.
This computational reuse does not merge biological targets from different
alleles/clusters. Chain-aware checksums distinguish a complex from a concatenated
monomer, and chain IDs/sequences must match before reuse. Successful original
reference models are eligible. Smoke runs deliberately refold.

## Deterministic outputs

```text
data/esmfold2/
  model/                         # shared weights, SAE, installation audits
  Aa_monomer/                    # Ab_monomer and multimer are independent
    manifests/<fingerprint>/
      manifest.json
      targets.tsv
      deduplication.tsv
      excluded.tsv
      summary.json
    runs/<fingerprint>/
      proteins/<allele>/<HD1_1 or HD2_1>/<target_key>/
        identity.json            # representative and every member/alias
        seed_1/model.cif, confidence.npz, metrics.json, status.json
        selected.cif, selection.json
        plots/quality.png
        plots/quality_and_sae.png
        sae/activations.npz, provenance.json, top_feature_residues.tsv
      qc/tables/, qc/plots/alleles/, qc/summary.json
      sae/embeddings/<sequence_sha256>/layer60.npz, metadata.json
      sae/tables/, sae/plots/, sae/summary.json
      tasks/, logs/, submission.json
```

Multiple full-length variants for the same allele/gene have distinct target-key
subfolders. The model, residue confidence, functional-feature plot and feature
tables are colocated. Aggregate tables/plots stay in QC/SAE folders.
Legacy manifests retain their old layout for checked reuse.

## Multimer preparation (available, not part of monomer submission)

Set `runs.multimer.pairs_tsv` to an explicit tab-delimited table:

```text
pair_id  protein_a  protein_b
pair001  <HD1 original/representative ID>  <HD2 original/representative ID>
```

Use actual TAB characters. IDs may be any retained member alias or a target key.
Pairs require one HD1 and one HD2 of the same sublocus. Both within-allele and
between-allele pairs are supported. Duplicate or reversed deduplicated pairs
are rejected. The length limit applies to the combined complex.

Set `expected_label` (`positive`, `negative` or `unknown`) and `evidence_basis`
for reporting in the `pairs.tsv` beside the prepared `manifest.json`. Optional
label columns in the input table seed this reporting file on first preparation.
Pair selection, chain sequences and model settings determine prediction identity.
QC can reload corrected labels from the reporting table using stored structures.

```bash
bash scripts/esmfold2/preparation/run.sh --run multimer
# Inspect the manifest, then submit explicitly using pipeline.py submit.
```

The native API receives separate protein chains A=HD1 and B=HD2. Chain identity
and complete sequences are verified on the returned mmCIF. Complex outputs are
under `complexes/<alleleA>__<alleleB>/<HD1_slot>__<HD2_slot>/<key>/`.
Complex QC includes ipTM, pTM, mean interchain PAE, pLDDT and confidence plots.
CA continuity is evaluated separately per chain. SAE is performed on monomer
components; a complex is not passed to the single-chain SAE hook.

## SAE and structural interpretation

The fixed annotated codebook is ESMC-6B layer 60, TopK=64, 16384 features. It
interprets sequence-model hidden states, not 3D coordinates or folding-trunk
states. A read-only hook captures verified unmasked residues without changing
folding tensors or random state. Native SAE preprocessing is used once; raw
sparse activations and published maximum/IDF normalization are retained.
Feature descriptions are exploratory hypotheses, not confirmed functional
annotations. Published thresholds are reported but are not used to call function.

Plots show explicit protein/residue denominators. Overlap plots concern only
the top displayed features with positive activation, with categories deduplicated
per residue. Their appearance depends on `sae.top_features`.

Optional `qc.regions_tsv` columns are `protein_id, region, start, end`, with
1-based inclusive full-length coordinates. AF3 comparison uses only exact
reference IDs in a successful AF3 submission, with sequence-verified shared
regions. Cropped AF3 inputs must be a unique exact substring. Whole-chain pTM
is not compared across different lengths. CA checks are diagnostic, not a
complete stereochemical validation.

Future interaction analysis should be a separately runnable downstream stage:
complex QC, interface quality, PRODIGY affinity and comparison against independent
positive/negative controls. PRODIGY scores a supplied complex; its affinity
estimate alone does not demonstrate that the proteins interact.

## Installation and validation

Batch entry points invoke the named ESMFold2 Conda interpreter by absolute
path and use the environment's shared libraries. A copied workflow can set
SCPPI_PROJECT_ROOT to its project root. Submit GPU jobs from the Slurm
cluster that owns the partitions listed in the run configuration.

```bash
bash scripts/esmfold2/setup/install.sh
conda run -n esmfold2 python scripts/esmfold2/pipeline.py preflight --run Aa_monomer
# Optional real-GPU kernel validation followed by submission of ONE named run:
sbatch scripts/esmfold2/preparation/validate_and_resubmit.sh Aa_monomer
conda run -n esmfold2 python -m pytest -q \
  tests/test_esmfold2_pipeline.py tests/test_esmfold2_catalogue.py \
  tests/test_esmfold2_optimization_check.py
```

The installed CUDA-13/Torch-2.11 stack and fused kernels require A100-or-newer
hardware with a compatible driver; P100/V100 queues are unsuitable for this
environment. FlashAttention/xFormers/fused-kernel installation is described by
`setup/install_optimizations.sh` and checked by `setup/check_optimizations.py`.
Set `model.esmc_transformer_engine` to `"2.15.0"` to use Transformer Engine
for the bundled ESMC BF16 LayerNorm projections and SwiGLU layers. Set it to
`null` to use the original PyTorch layers. The folding trunk's
`kernel_backend` remains a separate setting.

Install this add-on with
`bash scripts/esmfold2/setup/install_optimizations.sh --transformer-engine`.
The add-on contains Biohub's PyTorch extension and its matching NVIDIA core
with a private, pinned cuBLAS. It lives under
`data/esmfold2/model/transformer_engine_runtime/` and loads only for
prediction or GPU SAE extraction with this setting. The base Conda
environment retains its Torch and CUDA versions.

Prepare fresh manifests to switch backends. The run records the version and
number of ESMC blocks using fused layers. Structure and SAE activation caches
include the backend in their compatibility checks. For automatic monomer
batch sizing, generate smoke timings with the same backend as the full run.
Installation records and pinned package/model identities are in
`data/esmfold2/model/`. No environment is created under the data tree.

Official SAE resources: [model](https://huggingface.co/biohub/ESMC-6B-sae-layer60-k64-codebook16384),
[feature dictionary](https://huggingface.co/datasets/biohub/ESMC-SAE-Features).

## Aα and Aβ literature tests

Prepare and submit each named run independently with `prepare --run Aa_literature_test`
or `prepare --run Ab_literature_test`, then `submit --manifest PATH --execute`.
The two class tables in `configs/esmfold2/literature/` specify the named pairs and
the basis for each expectation. Preparation expands each class over reference and
predicted full-length variants in the reference-anchored allele and gene slot.
Its immutable manifest folder contains the exact `pairs.tsv` and deduplication TSV.
Expectations transfer to variants at the named-pair level. They do not certify
that an individual variant was assayed. Same-family Aα pairs have an unknown
regulatory label. Same-family pairing is enabled only for these curated panels.

After the prediction array, CPU QC generates `contacts/plots/contact_matrix.png`
in each run. Each completed variant pair contributes the mean of the two
fractions of pre-HD residues contacting the opposite pre-HD region. A contact
requires a cross-chain heavy-atom distance of at most 5.5 Å. The matrix is symmetric.
Counts give completed/submitted sequence pairs. A dash marks an unsubmitted class.
Per-pair coverage, residue contacts and nonzero aligned contact frequencies
are under `contacts/tables/`. The manifest records pre-HD bounds, named reference
anchors and position mappings. Frequency denominators count completed variants
with both aligned positions; for same-gene pairs the two orientations are equivalent.
QC uses the selected seed per pair. The current runs have one seed each.

To regenerate QC on a compute node, submit `scripts/esmfold2/quality_control/run.sh MANIFEST`
with the CPU resources from the run's submission receipt. For contacts alone,
run `python scripts/esmfold2/pipeline.py contacts --manifest MANIFEST` in the esmfold2
environment on a CPU allocation. Either operation reads the saved fold results.

To correct expectations after submission, edit only `expected_label` and
`evidence_basis` in the `pairs.tsv` beside that run's `manifest.json`. QC and contacts validate the complete pair list and load these columns at report
time. Newly prepared prediction manifests contain only the pair identities and
prediction inputs. Older manifests still work with their reporting tables.
For a contacts-only Slurm rerender, pass `--contacts-only MANIFEST` to
`quality_control/run.sh`. A matrix cell containing different expectations
is marked “mixed”; each variant's label and evidence remain in the TSV.
Run ordinary QC as well to refresh the labels in `qc/tables/complexes.tsv`.

### Arpeggio interface analysis

For literature-test multimers, run the Arpeggio report after prediction. It
reads the same saved models and confidence arrays as QC. Select a CPU
allocation and invoke the module from the repository root:

```bash
PYTHONPATH=scripts python -m esmfold2.quality_control.arpeggio_contacts \
  --manifest <manifest.json> --arpeggio <path-to-pdbe-arpeggio> --workers 8
```

The executable can come from a separate environment. The Aβ analysis used
PDBe Arpeggio 1.4.4, Open Babel 3.1.1.23 (openbabel-wheel), Gemmi 0.7.3,
Biopython 1.85, and NumPy 1.26.4. The analysis supplies the component metadata
required by Arpeggio in a temporary copy of the mmCIF. Arpeggio uses its
default settings, including adding hydrogens when the input has none.

Reports live under `contacts/arpeggio/`. The gene-pair matrix shows the
fraction of analyzed models with at least one reported typed contact. The
residue-pair plots show contact recurrence among models where both reference
positions are aligned. Both endpoints must lie before their chain's HD
envelope and meet the pLDDT cutoff. Both directions of PAE must meet the PAE
cutoff. The defaults (`--min-plddt 70 --max-pae 10`) are analysis settings.
The residue table retains unfiltered Arpeggio classifications and clashes.
The plotted categories include hydrogen bonds, ionic, aromatic, hydrophobic,
and van der Waals contacts. The "Any" panel counts their union. Atom-pair
records flagged as clashing or covalent are excluded from these categories.
