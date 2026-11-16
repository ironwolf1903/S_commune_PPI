# Stage 01 — BLAST retrieval

Config: `configs/hd_reference_expansion/01_blast.yaml` plus shared
`configs/hd_reference_expansion/pipeline.yaml`

```bash
export NCBI_EMAIL='your.real.address@example.org'
sbatch scripts/hd_reference_expansion/01_blast/run_blast.sh
```

Outputs are under `data/reference_expansion/01_blast/`. This stage preserves
the raw retrieval, removes reference/self hits, deduplicates exact sequences,
writes `cleanup_contract.json`, and produces the cleaned Aa and Ab row-based
plots. Circles denote hits from one query; diamonds denote exact-sequence groups
shared by multiple queries. Biological filtering and HMM validation are not run.

Set `blast.reuse_existing_retrieval: true` to rebuild cleanup outputs and plots
from a verified completed retrieval without another remote BLAST search. Use
`false` when the query sequences or BLAST search settings have changed.
