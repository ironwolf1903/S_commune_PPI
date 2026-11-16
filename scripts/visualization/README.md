# Allele visualizations

These scripts consume allele-definition results; they do not change allele
assignments or regenerate embeddings. The existing directory is singular:
`scripts/visualization/`.

Run after successful allele definition:

```bash
sbatch scripts/visualization/run_aa_allele_visualizations.sh
```

The wrapper renders allele-balanced samples of assigned predicted Aα pre-HD
sequences, aligned jointly per HD type and grouped by allele
(`render_aa_pre_hd_all_grouped.py`). For each HD type independently, every
represented allele is downsampled to the smallest allele's protein count.
Selection uses seed 42 and SHA256-ranked IDs, independent of input row order;
`--seed` changes the reproducible sample. Only these sampled sequences enter
MAFFT and the displayed consensus, so common alleles cannot dominate by count.
Aa1 has no HD1; absent families do not lower the HD1 cap to zero. Gaps remain
visible, and the consensus retains the existing non-gap voting rule. Subsampling
can hide rare within-allele variants; full input FASTAs remain unchanged.
`balanced_selection.tsv` records every eligible protein, available and target
counts, selection rank, seed and inclusion flag. The PNGs are named
`AaHD1.pre_hd.balanced_grouped.png` and the HD2 counterpart. It uses
the exact cached embedding slice FASTA and writes MAFFT input/alignment/logs,
PNG and row-order/deviation audits under `data/visualizations/alleles/matAa/msa`.
MAFFT here is for sequence visualization only; it does not replace vcMSA in
embedding analysis. Both Aα HD classes are explicitly filtered out of the joint
Aa/Ab assignment table. Noise/unassigned and manual exclusions are omitted.

Use `sbatch scripts/visualization/run_aa_allele_visualizations.sh --msa-only`
to rerender just these MSAs without rerunning residue plots.

`plot_aa_residue_embeddings.py` is a lightweight standalone CPU visualization
of cached full-context pre-HD **residue** embeddings, labelled `K91`, `L31`, etc.
It reads the same assigned Aα proteins and defaults to seeded **UMAP**, fitted
separately per HD type directly on the residue vectors (no scaling or pre-PCA).
Defaults: cosine metric, 15 neighbours, min_dist 0.1, seed 42, single-worker
UMAP optimization for reproducibility. Tune `--n-neighbors`, `--min-dist`,
`--metric` and `--seed`. Each token is plotted as text, not a point marker.
Dataset sizes are shown; UMAP has no explained-variance percentage. UMAP mainly
preserves local neighbourhoods; visual gaps/global distances are not a direct
measure of allele divergence. `--method pca` retains the previous PCA option,
including explained-variance percentages. A low two-PC explained variance does
not by itself establish that UMAP is more biologically accurate.
These are token-space plots, not protein clustering or an aligned-site metric.

Thin allele-coloured lines join consecutive residue positions **within each
protein**, behind the labels. They indicate sequence order, not predicted
physical contacts; UMAP path lengths and crossings have no direct structural
interpretation. No edges connect different proteins or bridge missing positions.
Edges default on; disable with `--no-sequence-edges`, or tune `--edge-alpha`
(default 0.25) and `--edge-width` (default 0.5 points). Per-HD
`sequence_edges.tsv` files preserve the connected protein IDs and positions;
provenance records settings and edge counts. The lines do not affect the UMAP
fit or clustering.

To keep text legible, the default is one actual predicted protein per allele
and HD type, chosen closest to the mean pooled pre-HD embedding within that
allele/HD class (Euclidean distance, protein-ID tie break). It is not a consensus.
Use `--proteins-per-allele 0` for all assigned proteins, or a positive integer
for more representatives; large values create substantial label overlap.

```bash
python scripts/visualization/plot_aa_residue_embeddings.py --proteins-per-allele 1
```

Outputs under `data/visualizations/alleles/matAa/residue_embeddings`:

- One combined text-labelled PNG per HD type, plus one allele-panel PNG in the
  same shared projection space. Separate panels reduce cross-allele label overlap.
- Per-residue coordinates with protein ID, allele, amino acid and original
  full-protein (1-based) position; selected-protein audits; explained variance,
  input checksums and allele colours in `provenance.json`.

Colours are keyed to the allele numeric suffix, independent of sample order or
the presence of other alleles. The fixed 16-colour palette is intended for the
current nine Aα patterns; numbers separated by 16 would reuse a colour.
`--allele-dir`, `--slice-dir`, `--output-dir` and `--font-size` are tunable.
The other existing representative/consensus visualization scripts also read the
new organized assignment path.

To rerun only residue plots on compute nodes:

```bash
sbatch scripts/visualization/run_aa_allele_visualizations.sh --residues-only
```
