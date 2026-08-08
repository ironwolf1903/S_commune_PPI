# ProtT5 embedding pipeline

This directory contains a GPU pipeline for extracting encoder embeddings from
the exact Hugging Face checkpoint
[`Rostlab/prot_t5_xl_uniref50`](https://huggingface.co/Rostlab/prot_t5_xl_uniref50).
It follows the model card preprocessing: sequences are uppercased, `U`, `Z`,
`O`, and `B` are mapped to `X`, and residues are separated by spaces before
tokenization. Sequences are never truncated. The model is loaded once in its
default precision using `T5EncoderModel`; `.half()` and `torch_dtype` are not
used.

## Files

```text
src/embeddings/
├── scripts/
│   └── embed_prott5.py
├── slurm/
│   └── submit_prott5_embeddings.sh
├── environment.yml
├── requirements.txt
└── README_prott5.md
```

## Installation

The recommended installation uses Conda:

```bash
cd src/embeddings
conda env create -f environment.yml
conda activate prott5-embeddings
```

Alternatively, install into an existing CUDA-compatible Python environment:

```bash
python -m pip install -r requirements.txt
```

The Conda specification includes the CUDA-enabled PyTorch build. For pip
installations, select the PyTorch wheel compatible with the cluster driver if
the default wheel is unsuitable.

## First model download

The checkpoint is large. The first run downloads it into the selected cache,
while later runs reuse it:

```bash
mkdir -p cache
cat > smoke.faa <<'EOF'
>smoke_protein_1
MKTAYIAKQRQISFVKSHFSRQ
>smoke_protein_2 rare-residue preprocessing check
ACDUZOBGHIKLMNPQRSTVWY
EOF
python scripts/embed_prott5.py \
    --input-fasta smoke.faa \
    --output-dir smoke_embeddings \
    --model-cache cache
```

Before continuing through the complete input, the pipeline processes up to two
pending proteins as a smoke test. It verifies CUDA detection, tokenizer and
model loading, `L × 1024` per-residue arrays, `1024`-element pooled vectors,
and HDF5 readability. A one-protein FASTA runs the same checks on that one
record.

## Running locally on a GPU

```bash
conda activate prott5-embeddings
python scripts/embed_prott5.py \
    --input-fasta proteins.faa \
    --output-dir embeddings \
    --model-cache cache \
    --batch-size 4 \
    --max-batch-residues 4000
```

`--batch-size` limits proteins per batch and `--max-batch-residues` limits
their summed lengths. A protein longer than the residue budget is processed
alone and is not truncated. Reduce either limit if GPU memory is exhausted.
The program intentionally requires a visible CUDA GPU.

Protein IDs must be unique within the FASTA. The full header and original
sequence are retained; uppercasing and rare-residue replacement happen only
in the tokenizer input.

## Running on the LRZ AI GPU cluster

Create the log directory before submitting because Slurm opens its output
files before the script starts:

```bash
cd src/embeddings
mkdir -p logs
sbatch slurm/submit_prott5_embeddings.sh \
    /absolute/path/proteins.faa \
    /absolute/path/embeddings \
    /absolute/path/cache
```

The third argument is optional and defaults to `src/embeddings/cache` when
submitted from this directory. The wrapper activates `prott5-embeddings`, sets
`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, and `TRANSFORMERS_CACHE`, prints the host,
visible CUDA devices, and `nvidia-smi`, then starts the Python pipeline.
The editable `#SBATCH` directives request one V100 GPU, four CPUs, all
available GPU-associated memory, and 18 hours.

## Resuming or replacing a run

Resume an interrupted run with the same FASTA and output directory:

```bash
python scripts/embed_prott5.py \
    --input-fasta proteins.faa \
    --output-dir embeddings \
    --model-cache cache \
    --resume
```

`metadata.tsv` is the commit log. On resume, uncommitted trailing HDF5 rows or
datasets from an interrupted write are removed, committed shapes and IDs are
validated, and only missing proteins are processed. A committed protein's ID,
header, sequence length, input path, and output datasets must still match.

To intentionally replace the five generated output files, use `--overwrite`.
`--resume` and `--overwrite` are mutually exclusive. No unrelated files in the
output directory are deleted.

## Output format

```text
embeddings/
├── per_residue_embeddings.h5
├── per_protein_embeddings.h5
├── metadata.tsv
├── run_config.json
└── embedding.log
```

- `per_residue_embeddings.h5` contains one dataset per protein below
  `/proteins`. Every dataset is float32 with shape `sequence_length × 1024` and
  has `protein_id`, `original_header`, `original_sequence`,
  `sequence_length`, and `model_name` attributes. `metadata.tsv` provides the
  exact dataset path.
- `per_protein_embeddings.h5` contains a resizable float32 `embeddings` matrix
  with shape `N × 1024` and a matching UTF-8 `protein_ids` vector.
- `metadata.tsv` records `protein_id`, `original_header`, `sequence_length`,
  resolved `input_fasta`, `residue_dataset`, and zero-based `protein_index`.
- `run_config.json` captures resolved arguments, package versions, GPU, model,
  dimensions, counts, timestamps, and elapsed time.
- `embedding.log` records model/tokenizer loading, GPU detection, progress,
  smoke-test shapes, elapsed time, and output paths.

Mean pooling is calculated over the `L` residue states only. EOS and padding
states are excluded.
