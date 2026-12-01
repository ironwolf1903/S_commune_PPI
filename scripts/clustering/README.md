# Standalone clustering audits

This folder contains small exploratory utilities that are deliberately separate
from the production embeddings-analysis pipeline.

## A-beta MMseqs/HDBSCAN merge and expansion audit

`mmseqs_hdbscan_merge_audit.py` searches all proteins in the established
`pooled_native` pre-homeodomain run separately for `AbHD1` and `AbHD2`. Its
defaults require:

- at least 95% MMseqs sequence identity;
- an alignment spanning at least 95% of the shorter protein;
- at least two independently linked members in each HDBSCAN cluster;
- linked members representing at least 20% of each cluster.

The submitted audit uses MMseqs `--prefilter-mode 2`. This disables the k-mer
prefilter and aligns every protein pair, which is tractable for the small A-beta
datasets and avoids missing qualifying relationships between short sequences.
The downstream identity and coverage criteria remain unchanged.

The shorter-protein coverage is selected explicitly from MMseqs' reported query
or target coverage according to which sequence is shorter.  This avoids values
above 100% when the printed alignment length contains gaps. HDBSCAN noise is
included as candidate expansion material rather than silently omitted.

Passing links are interpreted by their original HDBSCAN roles:

- two different cluster cores: potential cluster merge;
- one cluster core and one noise protein: potential cluster expansion;
- two members of the same core: within-cluster sequence support;
- two noise proteins: recorded but not assigned to a cluster.

Optional subdivision QC is available with `--division-audit`. In that mode,
each HDBSCAN core is evaluated internally: proteins become nodes and passing
95%-identity/95%-shorter-coverage MMseqs pairs become edges. A core with
multiple disconnected components receives supported subdivisions (`Cxx.S1`,
`Cxx.S2`, and so on). This deliberately uses only pairs within the parent
cluster, so a route through another cluster or through noise cannot reconnect
its components. Component numbering is deterministic: largest first, then
lexical protein identifier. The production submitter leaves this option off;
merge/expansion groups remain the working exploratory assignments.

Core-to-core connected components are an exploratory single-linkage merge
overlay. A noise protein is a unique expansion only when all of its supported
core links resolve to one resulting merge group. Links to multiple groups are
reported as ambiguous, and unlinked noise remains unassigned. The original
`pooled_native` assignments are never edited.

Core-to-core edge support is normalized rather than drawn from raw pair counts.
For each edge the audit records the passing-pair density, the mean number of
passing partners per member on each side, and the linked-member fraction in
each cluster.  The plotted support score `S` is the harmonic mean of the two
linked-member fractions, so broad support is required on both sides.  `D` is
the fraction of all possible cross-cluster protein pairs that pass.  Edge width
uses `S`; raw passing-pair counts remain in labels and tables. Core-to-noise
edge support is the fraction of core members linked to that noise protein.

Submit both A-beta HD types with:

```bash
sbatch scripts/clustering/run_mmseqs_hdbscan_merge_audit.sh
```

To regenerate the optional division overlay, append `--division-audit`.

Outputs are deterministic and separated by HD type under:

```text
data/embeddings/analysis/prott5/mmseqs_hdbscan_merge_audit/
  AbHD1/{input,tables,plots}/
  AbHD2/{input,tables,plots}/
```

The main figure is `plots/hdbscan_mmseqs_merge_overview.png`. Orange core-to-core
edges satisfy the merge criteria; gray dotted edges retain weaker sequence
bridges without merging their clusters. Green dashed core-to-noise edges denote
unique expansions and magenta dotted edges denote ambiguous expansions. Its
final stacked bars separate original core proteins from newly supported noise
additions. To prevent label boxes from obscuring the network, only core-to-core
edges receive compact `S`/`D` labels; normalized expansion support and all raw
counts remain available in the TSV tables.
Supporting plots show all pair roles and the exact number of passing core pairs.
`noise_to_cluster_expansion_support.tsv` and `noise_expansion_outcomes.tsv`
retain the expansion evidence and decisions explicitly.
`allele_definition_cluster_assignments.tsv` is a drop-in allele-definition
input. Its `cluster_label` contains deterministic `Mxx` merge groups. Unique
noise expansions are promoted into their supported group; ambiguous and
unlinked noise stays noise. `hdbscan_cluster_label` and `hdbscan_is_noise`
preserve the original state for auditability.
When `--division-audit` is enabled, inward radial branches connect divided
HDBSCAN parents to their MMseqs components; child-node area scales with
component membership. The optional `protein_mmseqs_subcluster_assignments.tsv`,
`hdbscan_mmseqs_subcluster_summary.tsv`, and
`hdbscan_cluster_division_summary.tsv` retain the complete division evidence.
