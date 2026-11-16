# 03 — Protein gene trees and cautious outgroup rooting

The CPU Slurm array calls `infer_trees.py --config CONFIG --hd-class AaHD1`
for each selected HD class after the alignment array succeeds.

`inference.site_filter` masks low-occupancy or highly ambiguous columns in
a **separate tree input**. It never edits the master MSA. If filtering leaves
any tip without informative residues, inference fails explicitly rather
than dropping that protein/outgroup. At least four unique sequences are
required for supported ML inference.

IQ-TREE uses `inference.model` (`MFP` for model selection by default),
`threads`, and `seed`. Bootstrap and SH-aLRT replicates are explicit; set
either count to zero to disable or use at least 1,000. `--keep-ident` retains
distinct full-sequence tips that happen to become identical after site
filtering. These are protein gene trees, not strain or whole-allele trees.

`inference.rooting.enabled` controls explicit outgroup rooting. The pipeline
always preserves `tree.unrooted.nwk`. A rooted result requires:

1. All requested outgroups remain present.
2. Each outgroup shares at least `minimum_shared_ingroup_sites` canonical
   retained positions and `minimum_shared_fraction` of the shorter occupied
   sequence with at least one ingroup protein.
3. The outgroup set is separated from the ingroup by a single edge in the
   unrooted tree. This is tested independently of IQ-TREE's arbitrary root.

Failing the overlap or edge test leaves an explicitly unrooted result with
an audit warning. There is no forced-MRCA or silent midpoint fallback.
A single outgroup trivially passes the edge test; neither that nor occupied
column overlap proves homology, excludes long-branch attraction, or supplies
independent confidence in the root. The Coprinopsis root remains conditional.

Under `<output>/03_inference/<HD>/`:

- `tree_input.faa` and `site_filter.tsv`: retained alignment and column map.
- `tree.unrooted.nwk`, `tree.rooted.nwk`: ML topology and optional orientation.
- `rooting.json`: success/warning, explicit outgroup IDs and overlap audit.
- `manifest.json`: commands, seed, source/tree checksums and interpretation.
- `iqtree.*`, `command.log`: complete native IQ-TREE outputs and logs.

Read `rooting.json` when interpreting `tree.rooted.nwk`: the stable filename
exists even when safe rooting is rejected, and its topology then remains
unrooted. HD1/HD2 discordance can reflect recombination, paralogy, prediction
error or inadequate phylogenetic signal, not necessarily a failed pipeline.
