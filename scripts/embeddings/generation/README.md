# YAML-driven embedding stage

`embed.py` is the general embedding entrypoint. It currently supports only the
ProtT5 backend (`Rostlab/prot_t5_xl_uniref50`); any other backend is rejected.
The tokenizer and encoder are loaded once per invocation and reused for every
named input.

## Configuration and invocation

Paths may be absolute or relative to the YAML file. Dataset names are arbitrary
provenance identifiers; they have no biological interpretation.

```yaml
embedding:
  backend: prott5
  model:
    name: Rostlab/prot_t5_xl_uniref50
    cache: ../../cache
  batching:
    batch_size: 4
    max_batch_residues: 4000
  outputs:
    per_protein: true
    per_residue: true
  inputs:
    schizophyllum_matAa:
      fasta: ../../data/mat_Aa.renamed.faa
      output_dir: ../../data/embeddings/schizophyllum_matAa
    coprinopsis_outgroups:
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
# or submit the fixed GPU wrapper (it accepts no arguments):
sbatch scripts/embeddings/generation/submit_embeddings.sh
```

`embedding.inputs` must be a nonempty mapping. Every entry requires a unique
`output_dir` and an existing `fasta`. Configuration and every FASTA are
validated before CUDA selection or model loading. `per_protein` is required;
set `per_residue: false` to avoid creating or retaining residue arrays.

## ProtT5 semantics

Sequences are uppercased, U/Z/O/B become X, and spaces are inserted between
residues. Tokenization adds special tokens, pads to the longest sequence in the
batch, and never truncates. The active token count must equal `L + 1`. EOS and
padding are excluded, giving an `L × 1024` float32 residue array; the pooled
float32 vector is the mean of exactly those L rows. The encoder is
`T5EncoderModel` in its default precision.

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

The pooled HDF5 file contains `embeddings` (`N × 1024`, float32) and matching
UTF-8 `protein_ids`. Metadata rows use the columns `dataset_name`, `protein_id`,
`original_header`, `sequence_length`, `input_fasta`, `residue_dataset`, and
`protein_index`; row order agrees with both pooled HDF5 datasets.

Residue arrays are stored below `proteins/<safe_id>__<hash>` with the original
ID, header, sequence, length, and model name as attributes. The complete FASTA
header is preserved, while `protein_id` is its first whitespace-delimited
token.

`metadata.tsv` is the per-dataset commit log. With `resume: true`, trailing
uncommitted HDF5 rows/datasets are repaired independently in each output and
only missing proteins continue. With `overwrite: true`, only the five
stage-owned filenames above are removed; unrelated files and input FASTAs are
untouched. Resume and overwrite are mutually exclusive.
