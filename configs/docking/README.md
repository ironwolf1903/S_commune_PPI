# Docking configurations

Docking backends have separate configurations while sharing deterministic pair
identities and PDB utilities from `scripts/docking`.

- `hdockking/` contains the existing four-stage HADDOCK3 pipeline. Its results
  are isolated under `data/docking/hdockking`.
- `colabdock/` contains the A-alpha reference pilot. Its results are isolated
  under `data/docking/colabdock`.

The two pipelines use different named Conda environments and do not overwrite
one another. Run their launchers as Python modules:

```bash
python -m scripts.docking.hdockking validate
python -m scripts.docking.colabdock validate
```
