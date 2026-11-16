# Docking implementations

`common.py`, `structure.py`, and `scoring.py` contain backend-independent pair,
PDB and affinity utilities.

- `hdockking/` is the existing HADDOCK3 implementation, moved into this
  namespace with its command now exposed as `python -m scripts.docking.hdockking`.
- `colabdock/` is the four-stage GPU pilot implementation exposed as
  `python -m scripts.docking.colabdock`.

Configuration lives under `configs/docking/<backend>/`. Each backend keeps its
own environment and Slurm wrappers because their software and compute needs
are different.
