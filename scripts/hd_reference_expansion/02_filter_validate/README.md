# Stage 02 — Biological filtering and HMM validation

Config: `configs/hd_reference_expansion/02_filter_validate.yaml` plus shared
`configs/hd_reference_expansion/pipeline.yaml`

After Stage 01 succeeds:

```bash
sbatch scripts/hd_reference_expansion/02_filter_validate/run_filter_validate.sh
```

Outputs are under `data/reference_expansion/02_filter_validate/`. This stage
consumes Stage 01's cleaned, deduplicated contract; applies identity, query and
subject coverage, and score thresholds; runs HMM validation; and writes the
hashed `candidate_contract.json` consumed by Stage 03. It does not repeat the
initial redundancy cleanup.

Each configured HMM accepts exactly one threshold form: `minimum_score` for a
bit-score gate or `maximum_evalue` for an E-value gate. `ranking_metric` only
chooses how HD1 and HD2 are compared when both full-length models pass their
own gates.
