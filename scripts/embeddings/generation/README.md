# YAML-driven embedding stage

See the [workflow overview](../README.md) for the relationship between the GPU
generation job and the CPU [analysis job](../analysis/README.md). Generation
alone does not submit clustering or plotting. Analysis defaults to clustering
followed by plotting within one job once these caches are complete.

`embed.py` supports two explicit sequence-encoder backends:

- `prott5`: `Rostlab/prot_t5_xl_uniref50`, with 1,024-dimensional states.
- `esmc`: ESM-C 6B, with 2,560-dimensional states from a configured layer.

The tokenizer and selected encoder are loaded once per invocation and reused
for every named input. Different models must use different output directories;
the HDF5 files record the backend, layer, width, and model signature and refuse
an incompatible resume.

## Full-length context and pre-homeodomain views

Slicing belongs to generation because it defines the vectors consumed by every
downstream analysis. Pass full-length proteins to the selected encoder once, retain the full
residue states and their mean, then extract and pool the pre-HD states from that
same inference. Self-attention sees the complete protein, including its HD and
C-terminal tail. These pre-HD vectors therefore differ from embeddings generated
by passing only an isolated N-terminal construct. This change does not
guarantee a particular cluster or allele count; compare the resulting groups
and reconsider distance thresholds with the new vectors.

Enable annotation-driven slicing with:

```yaml
embedding:
  outputs:
    per_residue: true
  slicing:
    hd_annotation_dir: ../../data/hd_annotation
```

`hd_annotation_dir` must contain `summary/protein_annotations.tsv` and
`intermediate/combined_proteins.fasta`. Generation checks each annotated full
sequence and length against its input FASTA before loading the model or changing
outputs. IDs must be unique. It uses the earliest selected HD envelope start
(`selected_env_from`, bounded by `selected_hd_start`), falling back to the
alignment start when the envelope field is empty. With 1-based coordinates, a
boundary of 110 retains residues 1–109: `full_residue_vectors[:109]`. The selected
boundary reflects the annotation pipeline's chosen HMM and joined fragments.
It is independent of that pipeline's current construct-clipping mode.

Proteins without an HD or with a boundary at residue 1 retain full-length
embeddings but are listed in `slice_exclusions.tsv` and omitted from the pre-HD
view. Missing/stale annotations or malformed coordinates stop the run. If a
dataset has no usable pre-HD proteins, validation stops before inference.

The current YAML includes curated Aα/Aβ predictions and the main Aα/Aβ
S. commune reference FASTAs, excluding singleton, flanking-context and archive
files. Four new `full_context_matAa`/`full_context_matAb` cache directories use
resume; earlier embeddings of isolated constructs stay separate.

```text
output_dir/
  per_protein_embeddings.h5       # mean over full-length residues
  per_residue_embeddings.h5       # full-length contextual states
  metadata.tsv
  run_config.json
  embedding.log
  slices/pre_homeodomain/
    per_protein_embeddings.h5     # mean over selected contextual states
    per_residue_embeddings.h5     # exact prefix of the full-length residue array
    metadata.tsv                 # lengths and sequence describe the slice
    sequences.faa                # slice sequences, unchanged IDs and headers
    slice_manifest.tsv           # inclusive coordinates and source lengths
    slice_exclusions.tsv
    slicing_provenance.json      # source/annotation hashes, context, boundaries
    run_config.json
```

HDF5 attributes record the full-length embedding context, view, source bounds,
source length and sequence hash. Full and sliced caches use the standard analysis
dataset format. Sliced means exclude HD, tail, EOS and padding states, although
the complete protein supplied context during inference.

When full-length residue caches exist, extract views on CPU without loading the
sequence encoder or requesting CUDA:

```bash
python scripts/embeddings/generation/embed.py \
  --config configs/embeddings/embeddings.yaml --slices-only
```

This leaves full-length caches untouched, even with `execution.overwrite: true`.
Resume verifies source and boundary provenance. To revise boundaries, set
`resume: false`, `overwrite: true` and use `--slices-only`; only derived files
are replaced. Omitting `embedding.slicing` retains standard generation.
Slicing requires saved residue states. Old clipped-input caches cannot provide
full-protein context and require one new full-length inference.

Analysis selects `defaults.embedding_view: pre_homeodomain` or `full_length` in
`analysis.yaml`; individual runs may override it. Both pooled and residue
analysis use the same selected view and record the slicing provenance.

## Configuration and invocation

Paths may be absolute or relative to the YAML file. Dataset names are arbitrary
provenance identifiers; they have no biological interpretation.

```yaml
embedding:
  model:
    backend: prott5
    name: Rostlab/prot_t5_xl_uniref50
    cache: ../../cache
  batching:
    batch_size: 4
    max_batch_residues: 4000
  outputs:
    per_residue: true
  inputs:
    schizophyllum_matAa:
      reference: false
      fasta: ../../data/mat_Aa.renamed.faa
      output_dir: ../../data/embeddings/schizophyllum_matAa
    coprinopsis_outgroups:
      reference: false
      fasta: ../../data/coprinopsis.faa
      output_dir: ../../data/embeddings/coprinopsis_outgroups
execution:
  resume: false
  overwrite: false
logging:
  level: INFO
```

```bash
python scripts/embeddings/generation/embed.py \
  --config configs/embeddings/embeddings.yaml
# or submit the GPU wrapper (it forwards CLI arguments):
sbatch scripts/embeddings/generation/submit_embeddings.sh

# The same wrapper handles either backend selected in embeddings.yaml.

# Recompute only one configured dataset (repeat --dataset for several):
sbatch scripts/embeddings/generation/submit_embeddings.sh \
  --dataset schizophyllum_matAa_pred
```

`embedding.inputs` must be a nonempty mapping. Every entry requires a unique
`output_dir` and an existing `fasta`. Configuration and every FASTA are
validated before CUDA selection or model loading. Pooled vectors are always saved;
set `per_residue: false` to avoid creating or retaining residue arrays when
annotation-driven slicing is disabled.

Each input may set `reference: true` for curated references (default false).
This designation is consumed by the unified `configs/embeddings/analysis.yaml`
for labels and markers; it does not change embedding generation or require
regenerating existing vectors. Both pooled and residue analyses obtain all
dataset paths and reference flags from this generation YAML.

## ProtT5 semantics

Sequences are uppercased, U/Z/O/B become X, and spaces are inserted between
residues. Tokenization adds special tokens, pads to the longest sequence in the
batch, and never truncates. The active token count must equal `L + 1`. EOS and
padding are excluded, giving an `L × 1024` float32 residue array; the pooled
float32 vector is the mean of exactly those L rows. The encoder is
`T5EncoderModel` in its default precision.

## ESM-C 6B semantics and checkpoint reuse

`configs/embeddings/embeddings.yaml` selects `backend: esmc`, bfloat16
inference and final transformer layer 80. ESM-C tokenization adds `<cls>` and `<eos>`; both special
tokens and all padding are excluded. Each stored residue matrix is therefore
exactly `L × 2560`, and each pooled vector is the float32 mean of those L rows.
The full protein supplies context before any pre-HD slice is extracted.

Switch `embedding.model.backend` to `prott5` to use the other model. Each
backend's options are stored once under `embedding.model.options`; the datasets
and pipeline stay shared. `{cache_name}` in each output directory is expanded by
both generation and analysis, keeping model caches distinct. Flat model blocks
remain accepted for existing external callers. The common submitter chooses
the installed environment automatically and accepts `--conda-env` overrides.

The supplied config points to `data/esmfold2/model/weights`. ESMFold2 uses a
frozen ESM-C 6B backbone, so the loader reads only checkpoint keys beginning
with `esmc.` and never constructs or runs the folding trunk, diffusion model,
or confidence heads. This avoids a second 6B-weight download. A standalone
ESM-C checkpoint or Hub model is also supported by changing or omitting
`model.options.esmc.checkpoint`.

Layer 60 was initially chosen because the ESM-C study centered its SAE analysis
there and reported strong intermediate-layer biological structure. It is not a
universal optimum for allele clustering: later layers are more directly shaped
by the model's residue-token objective and can retain different sequence-level
information. Production now saves layer 80, the final transformer layer. The
layer remains configurable so a layer-60 comparison can be generated later as
a separately named cache. The shared analysis config uses cosine distance;
ProtT5 HDBSCAN epsilon values are not transferable.

ESM-C 6B has a 2,048-token context. The generator reserves CLS/EOS and rejects
proteins longer than 2,046 residues instead of truncating them. P100 and V100
accelerators do not provide native BF16; a 16-GB P100 is also too small, while
a 32-GB V100 would require a different FP32/FP16 runtime and be marginal or
slow. The production wrapper therefore targets A100 80-GB and H100 94-GB
partitions. Batch size 4 is conservative for the current 958-residue maximum on
those devices.

## Independent outputs and resume

Each input is an independent embedding dataset and writes only to its own
directory:

```text
output_dir/
├── per_protein_embeddings.h5
├── per_residue_embeddings.h5  # omitted when disabled
├── metadata.tsv
├── run_config.json
└── embedding.log
```

The pooled HDF5 file contains `embeddings` (`N × D`, float32; D is 1,024 for
ProtT5 and 2,560 for ESM-C 6B) and matching
UTF-8 `protein_ids`. Metadata rows use the columns `dataset_name`, `protein_id`,
`original_header`, `sequence_length`, `input_fasta`, `residue_dataset`, and
`protein_index`; row order agrees with both pooled HDF5 datasets.

Residue arrays are stored below `proteins/<safe_id>__<hash>` with the original
ID, header, sequence, length, and model name as attributes. The complete FASTA
header is preserved, while `protein_id` is its first whitespace-delimited
token.

`metadata.tsv` is the per-dataset commit log. With `resume: true`, trailing
uncommitted HDF5 rows/datasets are repaired independently in each output and
only missing proteins continue. With `overwrite: true`, only stage-owned files
are removed (including derived slice manifests/FASTA); unrelated files and input FASTAs are
untouched. Resume and overwrite are mutually exclusive.
