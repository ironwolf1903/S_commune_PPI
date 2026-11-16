# 04 — Facing gene trees and allele composition

Consumes the preparation membership tables and both inferred HD trees for each
selected sublocus. Writes `04_visualization/mat_Aa/` and/or `mat_Ab/`:

- `facing_gene_trees.png`: HD1 on the left, HD2 on the right, allele composition
  cartoons between them; only selected subloci get a figure.
- `tip_labels.tsv`: full leaf IDs, compact displayed names, allele memberships,
  exact-sequence counts, reference/predicted counts, original reference IDs and
  names, rendered label bounds and positions.
- `allele_cartoons.tsv`: observed HD classes, cluster-component counts and exact
  sequence variants per allele/class. Missing HD1 is not fabricated.
- `connections.tsv`: true terminal coordinates, rendered-name connector starts
  and exact rectangle-edge endpoints for every allele connection.
- `support_labels.tsv`: support values, incoming-branch coordinates, rendered
  label positions/bounds and any displacement/leader lines.
- `manifest.json`: source tree checksums, rendering settings, view audit and counts.
- `full_scale/`: complete outgroup-rooted companion PNG and its corresponding
  audit TSVs/manifest when `branch_view: ingroup_zoom` is selected.

Tree edges and relative branch lengths are preserved. Rotating child order
only changes layout, not topology. Both panels use the same branch-length scale.
Names sit a small physical gap beside their actual terminal markers instead
of lining up in a fixed gutter. There is no added horizontal guide from a tip
to its name. A coloured link starts immediately after the rendered name's
outer edge and goes directly to the allele rectangle's outer edge, without
an intermediate horizontal rail or endpoint shrinkage. Transparent axes keep
cross-panel links visible; white label backgrounds keep text readable.
A shared sequence retains one true terminal marker, with a separate offset
name/connection for each allele membership.
Branch support labels use incoming-branch midpoints, physical point-unit spacing
and rendered collision checks rather than fixed data-coordinate offsets. Short
branches get rootward callouts with thin grey leaders to their exact branches.
Support values also avoid the rendered protein-name boxes, which now follow
the individual tip positions rather than a common gutter.
The synthetic root, which has no incoming branch, receives no support label.
Support values are recovered from `tree.unrooted.nwk` by their leaf
bipartitions before drawing the rooted layout. This prevents rerooting from
moving node-held support attributes onto different branches. Only the
in-memory drawing tree is annotated: neither source Newick nor IQ-TREE results
are rewritten. The manifest records both input-tree hashes and the mapping audit.
Every exact sequence retains a single branch, even when several alleles share
it. Each such allele has its own label/connection. The tree is not reduced to
one consensus sequence per allele.

`AaN2` means the provisional label `AaNOVEL002`, not confirmed reference Aa2.
`n` counts identical protein records within that allele, including references;
it does not count strains. A dagger explicitly names included references:
for example `†Y1`, `†Z4`, or `†Q4`. Names are recovered from original reference
headers, never inferred from the assigned allele number. All reference IDs are
retained in the tip audit even when several source records share a short name.
Blue/orange rectangles distinguish HD1/HD2, while labels and connectors use
deterministic allele colours, shared with the Aα residue visualization palette.
Cartoon multiplicity counts distinct upstream cluster components, not genomic
dosage. The cartoon does not claim physical gene order or strand orientation.
Central box heights and allele-label offsets shrink with row spacing for large
catalogues such as A-beta. This keeps adjacent cartoons separate without
changing their connector endpoints; the original nine-A-alpha layout is
unchanged.

The `visualization` YAML section controls PNG `dpi`, figure `width` in inches,
per-label `tip_height` in inches, `font_size` in points, `branch_lengths`,
`show_support`, `minimum_support` (0–100), `connector_alpha` (0–1),
`label_gap_points`, `connector_gap_points`, and `scale_tick_count` (target major
tick intervals; half-step minor ticks are also shown).

`branch_view: full` retains the complete outgroup/root-to-ingroup stem in the
primary view. `branch_view: ingroup_zoom` uses the exclusive ingroup crown as
the display origin; all retained edge lengths remain unchanged. It also writes
the complete tree under `full_scale/` so the outgroup and omitted common stem
remain inspectable. The manifest records displayed/omitted tip IDs and the
original stem length. If the ingroup does not form an exclusive crown, the
plot falls back to the full tree with an audited warning rather than forcing
a false subtree. This changes only the display, never Newick files, topology,
support values, or pairwise distances among retained tips. Both HD panels use
one shared scale for the selected view. Wider tree panels and ingroup zoom
make short branches longer on the page; changing tick spacing alone does not.
SH-aLRT/UFBoot compound labels display the UFBoot component; SH-aLRT-only runs
display SH-aLRT. Inspect long outgroup branches and alignment QC before
interpreting fine-scale ingroup relationships.

Plotting is the final dependent Slurm stage. To rerender an existing run alone:

```bash
sbatch --clusters=lrz --partition=lrz-cpu --qos=cpu --cpus-per-task=4 \
  --mem=16G --time=01:00:00 --job-name=tree_plot \
  --output=SLURM/tree_plot_%j.out \
  scripts/tree/00_pipeline/run_stage.sh visualization \
  "$PWD/configs/tree/pipeline.yaml"
```
