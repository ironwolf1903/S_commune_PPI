# Submission and initialization

`submit_pipeline.sh` activates the dedicated `hd-tree` environment and calls
`submit_pipeline.py`. The Python command validates scientific configuration,
freezes it outside the result root, and submits four successful-completion
dependencies: preparation, per-class alignment array, per-class inference array,
and visualization. `--dry-run` prints the exact commands and creates nothing.
`--dependency JOB_ID` makes preparation wait for an upstream cache-generation job.

`run_stage.sh` is the compute-node wrapper, invoked only by Slurm. Array task
indices map to the selected HD classes in a fixed AaHD1, AaHD2, AbHD1, AbHD2
order. Runtime resource flags belong to the submitter CLI, not scientific YAML.

`initialize_run.py` handles the named output directory's archive/error/resume
policy before preparation. Submission manifests and logs live in the sibling
`submissions/` directory, so archiving cannot erase their provenance. No source
FASTA, embedding cache, model asset or outgroup reference is deleted.
