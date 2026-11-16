# Modular HADDOCK3 HD-interaction pipeline

This package implements the HADDOCK backend under `data/docking/hdockking`.
Its dedicated named Conda environment is `hdockking`, normally stored in the
user's configured Conda environment directory rather than under project data.
Scientific settings and a complete option reference are in
[`configs/docking/hdockking/README.md`](../../../configs/docking/hdockking/README.md).

## Stages

| Stage | Work | Main outputs |
| --- | --- | --- |
| `01_preprocessing` | Validate the complete A-alpha pilot, join PeSTo/pLDDT/DSSP, select capped actives and accessible passives, write AIRs, and generate all unordered pairs | Per-protein residue audits and restraints, normalized A/B PDBs, AIR files, `pairs.tsv`, matrix summary |
| `02_docking` | Run each pair as HADDOCK → scoring → PRODIGY → transactional cleanup, then collect the array | Per-pair compact metrics/models/clusters/contacts, retained top PDBs, compressed logs; stage-wide tables and failure manifest |
| `03_analysis` | Apply explicit and biological-rule labels and create descriptive plots without classification | `tables/`, categorized `plots/`, and `reports/` |

Successful pair cleanup occurs only after HADDOCK scores, detailed geometry,
PRODIGY results, retained models, provenance, and compact tables have been
written. Failed attempts remain resumable.

## Environment

```bash
sbatch scripts/docking/hdockking/environment/setup_environment.sh
```

The installer creates or updates the named Conda environment and validates
HADDOCK3 and PRODIGY. All numbered stage wrappers activate the same environment.

## Local validation and targeted work

```bash
source scripts/configuration/env.sh
conda activate hdockking
python -m scripts.docking.hdockking validate
python -m scripts.docking.hdockking 01_preprocessing
python -m scripts.docking.hdockking 02_docking --pair-index 12
python -m scripts.docking.hdockking 02_docking --collect-only
python -m scripts.docking.hdockking 03_analysis
```

Run real pair docking only inside an allocation. `--prepare-only` renders a
workflow without starting HADDOCK. A normal rerun verifies receipts and skips
completed results; `--force` creates new work.

## Slurm submission

Preview:

```bash
python -m scripts.docking.hdockking slurm
```

Submit the same plan:

```bash
python -m scripts.docking.hdockking slurm --submit
```

The dependency graph is:

```text
01_preprocessing
       |
02_docking array
       |
02_docking collector (afterany)
       |
03_analysis
```

The production settings request 40 CPUs and 64 GB per array element. Each
element runs one pair at a time with 40 HADDOCK workers. Up to five array
elements run concurrently. Every submission forces
`--mail-type=NONE`.

Array manifests are content-addressed, so preview followed by submission does
not create duplicate batch directories. Completed pair receipts are verified
before every plan; only unfinished or stale pairs are queued. Interrupted pairs
retain native checkpoints and restart at the first incomplete HADDOCK module.
The array wrapper catches the pre-time-limit Slurm signal and requeues up to the
configured limit.

Changing scheduler routing in `pipeline.yaml` is sufficient for another Slurm
cluster when the same filesystem and Conda environment are visible. Scheduler
names do not enter scientific parsing.

## Results

Stage 02 keeps compact per-model and per-cluster statistics, pair summaries,
contact frequencies, provenance, compressed logs, and two compressed final PDB
models per successful pair. It removes the larger successful attempt tree.

Stage 03 writes deterministic subdirectories:

- `tables/` for the joined labeled pair table and derived audit tables;
- `plots/heatmaps`, `distributions`, `relationships`, `convergence`,
  `contacts`, and `self_nonself`;
- `reports/` for the summary and layout guide.

No classifier or prediction labels are produced. Green/red/gray encode
positive/negative/unknown evidence. Marker shape separates explicit evidence,
inferred rules, and explicit evidence supported by a rule.

## Tests

```bash
python -m pytest -q tests/test_hdockking_pipeline.py tests/test_hdockking_launcher.py
```

The tests cover DSSP accessibility, the active cap and both passive routes,
pair identity, label rules, transactional cleanup, restart behavior, resource
guards, deterministic array manifests, and the three-stage output layout.
