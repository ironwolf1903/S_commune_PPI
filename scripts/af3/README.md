# AlphaFold 3 monomer workflow

This is a three-stage, manifest-chained workflow for independent AF3 monomers:

```text
FASTA file(s)
  -> build_inputs_manifest.tsv
  -> data_pipeline_manifest.tsv
  -> inference_manifest.tsv
```

One biological protein always remains one AF3 JSON containing one protein
entity with chain `A`. Data-pipeline and inference batching combines JSON files
in one AF3 **process**; it never combines proteins into a multichain JSON.

## Normal use

Each no-argument wrapper has one fixed stage-local configuration:

```bash
sbatch scripts/af3/run_build_monomer_inputs.sh
sbatch scripts/af3/run_data_pipeline.sh
sbatch scripts/af3/run_inference.sh
```

The corresponding configs are:

```text
configs/af3_build_inputs.yaml
configs/af3_data_pipeline.yaml
configs/af3_inference.yaml
```

The jobs may optionally be chained:

```bash
BUILD=$(sbatch --parsable scripts/af3/run_build_monomer_inputs.sh)
DATA=$(sbatch --parsable --dependency=afterok:${BUILD} \
  scripts/af3/run_data_pipeline.sh)
sbatch --dependency=afterok:${DATA} scripts/af3/run_inference.sh
```

The wrappers themselves still accept no arguments.

## Stage 1: build monomer inputs

`build_monomer_inputs.py` supports multiple FASTA files and writes one raw
JSON per record beneath `data/af3/input/json`. It rejects duplicate sequence
IDs across all configured FASTAs and sanitized job-name collisions.

`data/af3/manifests/build_inputs_manifest.tsv` is the authoritative target
list for stage 2. It includes the source FASTA, sequence length, raw JSON path,
validation state, and `SHA256(sequence)`. On a normal resumed run a target is
skipped only when all of these are true:

- its prior manifest row is `success` and `valid`;
- the raw path and sequence metadata still match;
- the sequence SHA256 is unchanged;
- the existing JSON validates as the expected one-chain monomer.

That row, JSON, build timestamp, and file mtime are preserved. A missing or
malformed JSON, changed sequence hash, or previous failure rebuilds only that
target. `overwrite_existing: true` explicitly forces rebuilding valid targets.
The summary is `data/af3/manifests/build_inputs_summary.json`.

## Stage 2: batched AF3 data pipeline

`run_data_pipeline.py` reads targets only from successful, valid rows in the
build manifest. It revalidates each raw JSON and checksum before considering it
eligible. It validates every canonical processed output before creating work.
By default, a target is excluded when its data-pipeline manifest row is
`success` + `valid`, all upstream provenance matches, and its processed JSON
still validates.

Only unfinished targets are divided, in upstream manifest order, by
`batching.batch_size`. Each batch gets a unique run-scoped directory:

```text
data/af3/tmp/data_pipeline/<run-id>_batch_0001/input/
data/af3/tmp/data_pipeline/<run-id>_batch_0001/output/
```

The input directory contains only symlinks to selected raw JSONs. Their source
directories are mounted at the same absolute paths so the links resolve inside
the container. One batch produces exactly one command of this form:

```text
srun --container-image=<image> --container-mounts=<batch/model/db mounts> \
  python3 /app/alphafold/run_alphafold.py \
  --input_dir=/workspace/batch_input \
  --output_dir=/workspace/batch_output \
  --model_dir=/workspace/models \
  --db_dir=/workspace/public_databases \
  --run_data_pipeline=true \
  --run_inference=false
```

There is no per-protein `srun` loop. After the process exits, every expected
`<job>/<job>_data.json` is validated independently. Valid target directories
are promoted to `data/af3/pipeline_output/<job>`; missing or invalid targets are
marked failed even when the process returned zero. Conversely, valid outputs
are accepted when other targets failed or the batch returned nonzero.

Per-target state is in `data_pipeline_manifest.tsv`; batch-level audit data is
in `data_pipeline_batches.tsv`. AF3's combined stream is retained as one batch
log under `data/af3/logs/data_pipeline`. A partial batch retry stages only the
failed targets because successful valid targets are excluded during the next
classification pass.

## Stage 3: batched inference

`run_inference.py` reads only `success` + `valid` data-pipeline manifest rows
and uses their processed JSON paths. It never falls back to raw JSON or target
directory discovery. The stage has its own independent batch size and stages
symlinks under `data/af3/tmp/inference`.

One inference batch produces exactly one command:

```text
srun --container-image=<image> --container-mounts=<batch/model mounts> \
  python3 /app/alphafold/run_alphafold.py \
  --input_dir=/workspace/batch_input \
  --output_dir=/workspace/batch_output \
  --model_dir=/workspace/models \
  --run_data_pipeline=false \
  --run_inference=true \
  --force_output_dir=false
```

Keeping multiple inputs in one process amortizes container and AF3 startup and
allows JAX compilation reuse where compatible input buckets permit it.

Each result is independently required to contain a non-empty, mmCIF-like
`<job>_model.cif`. The current image's stable ranking CSV and summary
confidences JSON are also required by the default config and validated.
Validated directories are then promoted to `data/af3/output/<job>`. Partial
directories never become successful canonical predictions.

Per-target state is in `inference_manifest.tsv`, batch audit data is in
`inference_batches.tsv`, and combined batch logs are under
`data/af3/logs/inference`.

## Resume, atomicity, and cleanup

For both expensive stages, the default decision table is:

| Previous state and current output | Action |
|---|---|
| manifest `success` + `valid`, matching provenance, valid output | skip unchanged |
| previous `failed` | retry when `rerun_failed: true` |
| no manifest row | run |
| success row but missing/invalid output | rerun as corrupt/incomplete |

`overwrite_successful: false` makes valid successful outputs immutable. Attempt
counts increment once when a target is actually placed in a launched batch;
skips do not increment them. Batch and target manifests are written via a
same-directory temporary file, file and directory `fsync`, and atomic rename.
Updates occur before and after each batch, so interruption cannot leave a
half-written TSV.

Candidate output is validated in the batch directory before promotion. If a
canonical corrupt, untracked, or explicitly overwritten directory already
exists, it is archived under `.invalid`, `.untracked`, or `.replaced` only when
a replacement is ready. Unrelated targets and all upstream JSONs are never
removed.

After a fully successful batch, only that batch's private symlink input
directory is removed. Failed and partial batch staging is retained for
debugging. Canonical upstream inputs are never cleanup targets.

## Determinism, summaries, and resources

Target ordering is the upstream manifest order. For a fixed upstream manifest,
configuration, and set of completed targets, batch membership is reproducible.
Batch IDs combine one run timestamp with sequential `batch_0001` numbering;
they are audit identifiers, not biological identities.

Stage summaries are written beside the manifests and report upstream,
eligible, existing-valid, corrupt, failed, missing, work, batch, skip, retry,
and final success/failure counts.

The build wrapper is CPU-only on `biohpc_gen`, activates `ScPPIenv`, and
requests 1 CPU and 4 GiB. The data-pipeline wrapper requests 32 CPUs and 128
GiB explicitly; inference remains disabled in that stage. The inference
wrapper requests one H100 GPU, 20 CPUs, and 90 GiB. No wrapper uses `--mem=0`.
