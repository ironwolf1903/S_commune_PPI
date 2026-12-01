# Allele definition

This utility assigns *Schizophyllum commune* mating-type `mat_Aa` and
`mat_Ab` allele identities from selected class-specific native HDBSCAN runs. It does
not contain an allele-to-cluster lookup: known signatures are reconstructed on
every run by exactly joining the curated reference proteins in `sources.tsv`
to their `cluster_assignments.tsv` files.

## Software layout

The folder exposes only two stable entry points: `define_alleles.py` for Python
execution/imports and `run_allele_definition.sh` for Slurm. Implementation is
split beneath `allele_definition/`:

- `pipeline.py`: input validation, allele assignment, tables, and orchestration;
- `pattern_plots.py`: Christofides ordering and circular/chord diagnostics;
- `distance_qc.py`: embedding-centroid distance summaries and plots;
- `common.py`: shared errors, natural sorting, and output routing.

This README is the single documentation source; internal modules intentionally
have no separate READMEs. Thin compatibility facades preserve the existing
commands and downstream imports.

## Biological model

`sources.tsv` is the authoritative reference mapping. Its `Protein_header` is
joined exactly (apart from leading/trailing whitespace) to the clustering
`protein_id`. `A-alpha`/`A-beta` are normalized to `mat_Aa`/`mat_Ab`, and
`HD_type` 1/2 to `HD1`/`HD2`. Unknown values, missing reference joins,
duplicate joins, biological-class conflicts, noise references, and signature
collisions are retained in the audits. Noise or ambiguous reference
signatures are never used for automatic known-allele assignment.

An allele is a genomic sublocus instance, not an individual protein. For the
renamed production FASTAs, the grouping key is:

```text
sample + inferred_sublocus + instance_label
```

`tiN` denotes a true paired genomic instance and `aiN` an artificial/unresolved
pair or singleton assigned by Stage 05. Simple samples have a blank instance
label. The suffix is removed only when deriving the base sample and is retained
in the grouping key, so `ai1` and `ai2` can never be merged. All configured
FASTAs form one logical
prediction dataset before grouping, joining, collision checking, and
assignment. The original FASTA path is retained for every protein.

An instance may contain several HD1 and/or HD2 genes. Its signature is the
sorted multiset of class-namespaced clusters for each type, for example:

```text
HD1:AbH1C03,AbH1C07|HD2:AbH2C04,AbH2C04x2
```

A non-noise signature is matched only against the same sublocus. One
exact consistent reference match yields that known allele. A reference
signature shared by multiple known alleles is ambiguous and remains
unassigned. Unmatched eligible signatures receive deterministic provisional
IDs by lexicographically sorting unique signatures separately within Aa and
Ab. Their numeric suffixes use the lowest available positive integers while
skipping all numbers already used by curated reference alleles. For example,
references `Aa1` and `Aa3` make the first two novel labels `AaNOVEL002` and
`AaNOVEL004`. Thus a novel and known reference label never share an allele
number, and the same novel signature in several strains receives the same ID.

Raw labels from independent fits cannot collide: they are rewritten as
`AaH1C*`, `AaH2C*`, `AbH1C*`, and `AbH2C*`, with the mapping audited in
`cluster_id_mapping.tsv`. If any protein is HDBSCAN noise, all instances of that
sample's affected sublocus are excluded; its other sublocus remains independently
eligible. Single-family patterns are allowed in production because Aa1 is
biologically HD2-only, but they are made explicit in the alerts table.

## Configuration

Normal execution is fully controlled by
[`configs/allele_definition.yaml`](../../configs/allele_definition.yaml). The
schema is strict: unknown keys are rejected.

```yaml
inputs:
  subloci: [mat_Aa, mat_Ab]
  cluster_assignments:
    - /path/to/aa_hd1/cluster_assignments.tsv
    - /path/to/aa_hd2/cluster_assignments.tsv
    - /path/to/ab_hd1/cluster_assignments.tsv
    - /path/to/ab_hd2/cluster_assignments.tsv
  sources: /path/to/sources.tsv
  fastas:
    - /path/to/mat_Aa.renamed.faa
    - /path/to/mat_Ab.renamed.faa

output:
  directory: /path/to/allele_definition
  write_combined_fasta: false
  write_sublocus_fastas: false
  plot_formats: [png, pdf]

pattern_plot:
  enabled: true
  subloci: [mat_Ab]
  show_cluster_ids: true
  edge_alpha: 1.0
  edge_linewidth: 1.35
  edge_midpoint_linewidth: 0.24
  edge_curve_segments: 48
  edge_inward_pull: 0.22
  edge_mode: all_pairs
  gene_track_inner_radius: 0.91
  gene_track_height: 0.095
  allele_sector_gap: 0.18
  connectivity_bar_max_height: 0.075

pattern_companion_plots:
  enabled: true
  subloci: [mat_Ab]
  ego_top_n: 6

cluster_naming:
  prefixes:
    Aa HD1: AaH1C
    Aa HD2: AaH2C
    Ab HD1: AbH1C
    Ab HD2: AbH2C
  number_width: 2

allele_assignment:
  require_complete_signature: false
  reject_noise_for_assignment: true
  novel_prefix:
    mat_Aa: AaNOVEL
    mat_Ab: AbNOVEL
  novel_number_width: 3

validation:
  fail_on_missing_prediction_cluster_assignment: true
  fail_on_missing_reference_cluster_assignment: true
  fail_on_reference_class_conflict: true
  fail_on_duplicate_protein_id: true
  fail_on_final_id_collision: true

execution:
  overwrite: false
  resume: false

logging:
  level: INFO
```

Fields:

- `inputs.subloci`: select `mat_Aa`, `mat_Ab`, or both. Unselected reference,
  clustering and prediction rows are omitted before assignment; unselected
  subloci get no sublocus table, FASTA or plot.
- `inputs.cluster_assignments`: one or more clustering TSVs with `protein_id`,
  `dataset_name`, `role`, `biological_class`, `cluster_label`, and `is_noise`.
- `inputs.sources`: the one curated `sources.tsv`; no second reference lookup
  is needed.
- `inputs.fastas`: a **list of one or more** allele-unassigned FASTAs. Separate
  Aa and Ab files are supported and are the production configuration.
- `output.directory`: destination for every new table, summary, and FASTA.
- `output.write_combined_fasta`: write `allele_assigned_all.faa`.
- `output.write_sublocus_fastas`: write one assigned-only FASTA per selected
  sublocus. This is enabled in the current Aa-only production YAML.
- `output.plot_formats`: plot formats (`png` and/or `pdf`).
- `pattern_plot`: controls the single-track chord catalogue. Each allele sector
  contains adjacent annular HD1/HD2 gene strips rather than stacked radial
  boxes, so inward links never traverse another gene-node row. The small outer
  bar is square-root-scaled unique-strain support. Christofides ordering always
  uses `1 - balanced Jaccard`, with HD1 and HD2 weighted equally; this is a
  visual ordering, not a phylogeny or allele reassignment. `all_pairs` draws
  every auditable row from `shared_cluster_edges.tsv`, whereas `bundled` draws
  one connected chain per shared cluster. Chords remain opaque and taper from
  `edge_linewidth` at both nodes to `edge_midpoint_linewidth` centrally.
  `edge_inward_pull` controls central curvature; the node track, sector gap and
  maximum support-bar height have explicit geometric settings.
- `pattern_companion_plots`: optionally render cluster prevalence, the complete
  balanced-Jaccard matrix, an allele–cluster incidence graph, and the most
  prevalent cluster-centred ego subgraphs. `ego_top_n` selects how many cluster
  ego panels are shown.
- `cluster_naming`: collision-proof friendly namespaces for independent fits.
- `allele_assignment.require_complete_signature`: when true, an instance
  lacking HD1 or HD2 stays unresolved; when false it may receive a provisional
  novel ID or match a valid single-family reference such as Aa1.
- `allele_assignment.reject_noise_for_assignment`: when true, any noise
  protein makes the instance `unresolved_noise`; reference noise is always
  excluded. Setting false permits an explicit exploratory provisional match.
- `allele_assignment.novel_prefix.mat_Aa` / `.mat_Ab`: visible provisional-ID
  namespaces. Each must begin with `Aa` or `Ab`, respectively.
- `allele_assignment.novel_number_width`: zero-padding width.
- `validation.fail_on_missing_prediction_cluster_assignment`: make missing
  prediction joins block FASTA output.
- `validation.fail_on_missing_reference_cluster_assignment`: make missing
  curated-reference joins blocking.
- `validation.fail_on_reference_class_conflict`: make source-versus-cluster
  class disagreements blocking.
- `validation.fail_on_duplicate_protein_id`: make duplicate primary IDs across
  (or within) FASTAs blocking.
- `validation.fail_on_final_id_collision`: make renamed-ID collisions blocking.
- `execution.overwrite`: replace only this utility's named output files.
- `execution.resume`: return successfully without recomputation only when a
  completed run with the identical result-affecting resolved configuration
  exists (the `execution` switches themselves are ignored for this check). It
  is mutually exclusive with `overwrite`.
- `logging.level`: Python logging level such as `INFO` or `DEBUG`.

Relative paths are resolved from the YAML directory and the resolved absolute
configuration is written to the output directory.

## Running

Direct Python execution:

```bash
python scripts/allele_definition/define_alleles.py \
  --config configs/allele_definition.yaml
```

CPU-only Slurm execution (no additional arguments):

```bash
sbatch scripts/allele_definition/run_allele_definition.sh
```

The input FASTAs are never overwritten. For legacy assigned records, only the
initial `Aax` or `Abx` token is replaced. Current accession-derived production
IDs are retained. Every later identifier component—including
HD type, predictor, gene/protein token, strain, `ti`/`ai`, strand `F`/`R`, and
accession—remains byte-for-byte identical. Unresolved record IDs remain
unchanged in audit tables, but unresolved proteins are omitted from the exported
FASTAs. FASTA header descriptions are preserved.

## Outputs

All names below are placed in a deterministic semantic layout (no flat copies):

```text
hdbscan_native/
  sequences/             # assigned-only Aa and Ab FASTAs
  tables/assignments/     # allele, strain-instance, membership and support TSVs
  tables/relationships/   # cross-allele shared-cluster links
  tables/references/      # reference signatures, reference membership, cluster IDs
  tables/audits/          # alerts, validation, explicit manual exclusions
  tables/distances/       # protein/centroid distance TSVs
  plots/support/          # one support figure per selected sublocus
  plots/patterns/         # circular allele gene-pattern sharing figures
  plots/distances/        # HD-specific allele distance figures
  provenance/            # run summary, resolved YAML, distance provenance
```

`inputs.exclude_protein_ids` is an exact-ID list, default `[]`. Every exclusion
must exist in the selected input FASTAs or the run fails. Excluded proteins are
removed before instance grouping, assignment, support and distance QC, and listed
in `tables/audits/excluded_proteins.tsv`; source FASTAs and embeddings are never
changed. The production list excludes only the incomplete Aa3-compatible
`SAMN10864785 / ai1` HD2 instance, not other legitimate single-family alleles.
The production YAML now selects both Aα and Aβ.

Downstream tools must read `tables/assignments/allele_assignment.tsv` and
`sequences/matAa_allele_assigned.faa` (or the Ab counterpart), rather than the
old flat paths. Legacy outputs are archived before the first production run
using this layout.

- `matAa_sublocus_assignments.tsv`, `matAb_sublocus_assignments.tsv`: separate
  strain-sublocus tables containing predicted genes, component clusters,
  pattern, consistency decision, assigned allele, and support.
- `allele_assignment_alerts.tsv`: sublocus-scoped noise exclusions and review
  cases with an explicit action.
- `allele_support.tsv`: unique-strain and genomic-instance counts for each pattern.
- `matAa_allele_support.png`, `matAb_allele_support.png` (optional PDFs): separate
  figures for selected subloci. Alleles on the y-axis, **unique strains** on the
  x-axis. Multiple instances of one strain supporting the same allele count once.
- `cluster_id_mapping.tsv`: raw HDBSCAN labels to friendly class-specific IDs.
- `reference_cluster_membership.tsv`: exact per-reference joins and normalized
  source fields.
- `reference_allele_signatures.tsv`: multi-gene known signatures and their
  consistency status.
- `gene_cluster_membership.tsv`: one row per prediction protein, including
  source-FASTA provenance.
- `gene_cluster_consistency.tsv`: one row per genomic sublocus instance and its
  assignment decision.
- `allele_catalog.tsv`: known and observed provisional alleles with instance
  and strain counts.
- `allele_assignment.tsv`: protein-level original-to-renamed ID map.
- `gene_numbering.tsv`: stable mapping from each HD-family cluster occurrence
  to a gene slot (`HD1-1`, `HD1-2`, `HD2-1`, ...), with strain support,
  reference-anchor provenance, and the reference gene/header supporting each
  anchored slot.
- `allele_gene_patterns.tsv`: one numbered gene box per allele pattern and
  cluster component.
- `shared_cluster_edges.tsv`: auditable pairs of allele gene boxes connected
  because they share the same HD-family embedding cluster.
- `matAb_cluster_sharing_circle.png`: single-track Aβ chord catalogue.
  Adjacent blue/orange strips encode the observed genes per allele, small outer
  bars encode each gene's incident shared-cluster chord count, and inward
  chords connect matching HD-family clusters. Plot labels compact novel names
  such as `AbNOVEL004` to `AbN4` without changing the stored allele assignment.
  The title reports true and displayed edge counts and their
  reduction; with production `all_pairs`, all 516 current relationships are
  shown. PDF is optional.
- `matAb_cluster_prevalence.png`: HD1/HD2 cluster breadth across allele patterns
  and prevalence across strains, with explicit denominators.
- `matAb_balanced_jaccard_heatmap.png`: complete pairwise allele-pattern
  similarity matrix in the same Christofides order used by the circle.
- `matAb_allele_cluster_bipartite.png`: full allele-pattern–cluster incidence
  graph, retaining every observed component membership.
- `matAb_cluster_ego_subgraphs.png`: cluster-centred views of the most widely
  reused HD components and the allele patterns containing each one.
- `validation_issues.tsv`: all reported join, class, noise, duplicate, and
  collision issues with their blocking status.
- `allele_assigned_all.faa`: optional combined assigned FASTA.
- `matAa_allele_assigned.faa`, `matAb_allele_assigned.faa`: optional separate
  sublocus FASTAs. Assigned identifiers use numbered family tokens such as
  `Ab12_HD1-2_...`; headers also record `assigned_allele`, `hd_gene`, and
  `embedding_cluster` explicitly.
- `run_summary.json`: reference, FASTA, instance, assignment, unresolved, and
  validation counts.
- `run_config.resolved.yaml`: exact absolute paths and settings used.

When strict validation fails, all audit TSVs, the resolved configuration, and
the failure summary are written, but assigned FASTAs are withheld.

### Stable HD gene numbering

Gene numbers are reference-aware and never depend on FASTA order or
strain-specific prediction order. A curated suffix such as `HD1.2` supplies
that reference cluster's preferred slot; an unsuffixed reference family with
one named gene supplies slot 1. Exact known-reference allele patterns retain
all published slots. Slots are otherwise assigned per allele pattern because
the same published position can occur twice in recombinant/composite A-beta
patterns (for example, Q-like clusters from different reference alleles can
co-occur). Novel patterns retain every non-conflicting reference preference;
only a colliding preference is deterministically moved to the smallest free
slot. This guarantees unique family numbering within an allele and identical
numbering in every strain carrying that pattern without falsely treating a
reference allele's local suffix as a universal orthology label. Repeated copies
of one cluster are separate occurrences and cannot receive one slot. The full
allele-pattern mapping, anchor provenance, and any displaced preferences are
saved for auditability.

## Allele-centroid distance QC

This optional analysis belongs to allele definition. It reads saved full-space
coordinates without changing embeddings, clustering or allele labels:

```yaml
distance_qc:
  enabled: true
  metric: cosine  # cosine | euclidean
  coordinates:
    Aa HD1: /path/to/pooled_native/shards/AaHD1/space/coordinates.tsv
    Aa HD2: /path/to/pooled_native/shards/AaHD2/space/coordinates.tsv
    Ab HD1: null  # Required only when Ab and distance QC are selected.
    Ab HD2: null
```

Rows are joined by protein ID, never row order. Missing assigned-protein vectors,
duplicate coordinate IDs, non-finite vectors and undefined cosine comparisons
are errors. Each centroid is the arithmetic mean of **assigned predicted
proteins** of one allele and HD type; references and excluded predictions do not
contribute. HD1 and HD2 are never mixed. Current production uses native pooled
full-context pre-homeodomain embeddings and Euclidean distance, matching its clustering metric—not display
PCA/UMAP/t-SNE coordinates.

For each selected sublocus and HD type:

- `matAa_HD1_allele_distances.png` (and HD2/Ab equivalents): paired horizontal
  box-and-dot plots of distance to the **own allele centroid excluding the focal
  protein**, versus distance to the **nearest other allele centroid**. Each dot
  is a protein. A singleton's own-allele comparison is undefined, not zero.
- `matAa_HD1_centroid_distances.png`: one row per allele with distances to all
  other same-HD allele centroids, highlighting and naming the nearest.
- `allele_distance_proteins.tsv`: own leave-one-out, all other-allele and
  nearest-other protein-to-centroid comparisons.
- `allele_centroid_distances.tsv`: each unordered allele-centroid pair once.
- `allele_distance_summary.tsv`: protein/strain counts, mean within-allele
  distinct-protein pair distance and median own/nearest-other centroid distances.
- `allele_centroids.tsv`: the calculated centroid vectors.
- `allele_distance_provenance.json`: source paths, SHA256 checksums, dimensions,
  metric and comparison definitions.

These are protein-weighted descriptive distributions, not independent strain
replicates or statistical tests. Alleles already come from this embedding space,
so separation is **not independent validation**. Different allele patterns may
share an HD component; a small or zero cross-allele HD distance is not necessarily
an error. These QC distances do not change allele assignments.
