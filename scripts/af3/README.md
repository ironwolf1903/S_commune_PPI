# AlphaFold 3 monomer pipeline
The AF3 workflow has three numbered stages. Configuration files live together
under `configs/af3/stage_yamls/`. The active inputs are both full-length
*Schizophyllum commune* reference FASTAs (Aα and Aβ). This run writes to
`data/af3/full_length_references/`. Earlier structured-fragment models are
available separately in `data/af3/n_term_plus_homedomain/output/inference/`.

| Stage | Scripts | YAML | Stable output |
|---|---|---|---|
| 01 data pipeline | `01_data_pipeline/` | `01_build_inputs.yaml`, `01_data_pipeline.yaml` | `data/af3/full_length_references/output/data_pipeline/` |
| 02 inference | `02_inference/` | `02_inference.yaml` | `data/af3/full_length_references/output/inference/` |
| 03 QC | `03_qc/` | `03_qc.yaml` | `data/af3/full_length_references/qc/` |

Stage 01 contains two explicit commands. The first converts FASTA records into
validated AF3 JSON inputs and a manifest. The second performs database searches
and produces processed JSON. Stage 02 consumes only successful rows from the
data-pipeline manifest. Stage 03 reviews the selected models and every ranked
sample before structure annotation.

Submit stages from the repository root:

```bash
sbatch scripts/af3/01_data_pipeline/run_build_monomer_inputs.sh
sbatch scripts/af3/01_data_pipeline/run_data_pipeline.sh
sbatch scripts/af3/02_inference/run_inference.sh
sbatch scripts/af3/03_qc/run_qc.sh
```

The stages are independent submissions. Manifests determine eligible inputs;
directory globbing is not used as workflow state. Existing valid outputs are
resumed according to each YAML's execution settings. AF3 data-pipeline and
inference batch workspaces are created below `data/af3/full_length_references/tmp/` and the complete
stage-owned temporary tree is deleted in `finally`, including after failures.
Per-batch diagnostics remain in `data/af3/full_length_references/logs/`.

Database-search outputs and model outputs are deliberately separated below one
root:

```text
data/af3/full_length_references/output/
├── data_pipeline/<protein>/<protein>_data.json
└── inference/<protein>/<protein>_model.cif
```

Do not edit processed JSON or model directories in place after a successful
run. Their paths and validation state are recorded in `data/af3/full_length_references/manifests/`.
