# Merged PDB conversion and DSSP stage
`run_dssp.py` discovers canonical top-ranked AF3 mmCIF models, converts them to
PDB, runs `mkdssp`, maps annotations back to sequence positions and publishes a
complete output set. Configuration is in
`configs/structure_annotation/dssp.yaml`.

```bash
sbatch scripts/structure_annotation/dssp/run_dssp.sh
```

The stage requires Biopython, PyYAML and a working `mkdssp`. Conversion and DSSP
work happens below the configured `paths.temporary_dir`. The directory is always
deleted after the run. Stable standardized structures remain under
`paths.structure_dir` because PeSTo requires PDB input; no second conversion
output tree or residue-map artifact is retained.

Publication is transactional at directory level. New structures, raw DSSP,
normalized tables and manifests replace the previous set only after conversion
and annotation succeed for every configured target.
