# 02 — One master MSA per HD class

The Slurm array calls `align_proteins.py --config CONFIG --hd-class AaHD1`
(and each other selected class). Never combine HD1 and HD2 into one MSA.

`alignment.engine` selects `vcmsa` or `mafft`:

- vcMSA reads existing residue H5 arrays only. Every representative must
  match its cached original ID, full amino-acid sequence, number of residue
  rows, embedding model, dimension, and finite-value checks. Outgroups need
  matching ProtT5 residue caches too; the tree pipeline never downloads or
  recomputes a language model.
- MAFFT reads amino-acid sequences. `alignment.mafft.strategy` supports
  `auto`, `localpair`, and `globalpair`; GPU allocation is unnecessary.

The vcMSA adapter creates stable short aliases and its documented pickle
mapping: `aa_embeddings` has shape `(N, max_sequence_length, d)` with right
storage padding, and `sequence_embeddings` has shape `(N, d)` with mean
vectors. True lengths are carried by the FASTA; zero padding is **not** a
fabricated amino-acid embedding. Special tokens are absent. Input order and
original cache locations are recorded in `vcmsa_embedding_manifest.tsv`.

`vcmsa_cached_runner.py` bounds FAISS/Torch/Python pool threads, respects
`alignment.vcmsa.cpu_only`, and verifies a real GPU FAISS search before
running GPU mode. CPU-only Torch is sufficient because all input states are
cached. The current FAISS wheel supports V100 and newer, not P100. Set
`PYTHONNOUSERSITE=1` to prevent home-directory packages replacing the pinned
Conda environment; the Slurm wrapper already does so.

`alignment.seed` seeds Python, NumPy, Torch, igraph, and the child Python
hash seed. Stable input ordering and explicit seeds aid reproducibility,
but do not guarantee bitwise equality across numerical libraries/GPU models.

Under `<output>/02_alignment/<HD>/`:

- `master.faa`: the unfiltered MSA, with all original stable tree tip IDs.
- `residue_indices.npy`: zero-based original residue index per MSA column;
  `-1` is an alignment gap, never an amino-acid vector.
- `site_quality.tsv`: occupancy, ambiguity, and normalized residue entropy.
- `manifest.json`: command, seed, input/master checksums and model metadata.
- Method-specific input, adapter and tool logs for reproducibility.

Every aligned row must recover exactly its original sequence after gaps
are removed. No missing, extra, truncated or silently excluded leaves are
accepted. QC occupancy/entropy are descriptive proxies, not calibrated
positional homology confidence; divergent full-length tails need inspection.
