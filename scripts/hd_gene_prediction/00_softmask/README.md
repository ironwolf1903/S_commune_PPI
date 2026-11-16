# Stage 00: reuse PI repeat annotations

`prepare_softmask.py` reads the original
`data/Schizophyllum_commune_A_regions/mat_Aa` and `mat_Ab`
FASTAs plus PI RepeatMasker `.out` and `.masked` files. The PI directory is
strictly an input. Generated files live under `data/hd_gene_prediction/00_softmask`.

Record IDs, order, lengths, unmasked nucleotides and every repeat interval are
validated. `.out` coordinates are 1-based inclusive and local to the FASTA
record; a clipped coordinate range in a header never adds a second offset.
The original sequence is uppercased and accepted repeat intervals lowercased.
No nucleotides, record IDs, header metadata or original gap Ns are changed.

All supplied repeat intervals are transferred, including simple repeats and
low-complexity annotations; the preparation does not invent a new repeat-class
filter. All intervals, source paths, input/output SHA256 values and the policy
are stored in `manifest.json`.
Stage 04 verifies this provenance before consuming a masked sequence. Masks
are always matched using original source identity, before Aa/Ab correction.

```bash
python scripts/hd_gene_prediction/00_softmask/prepare_softmask.py \
  --config configs/hd_gene_prediction/stage_yamls/softmask.yaml --dry-run
sbatch scripts/hd_gene_prediction/00_softmask/run_softmask.sh
```

RepeatModeler/EDTA/RepeatMasker are not rerun. The existing custom EDTA library
and PI RepeatMasker annotations provide the repeat evidence.
