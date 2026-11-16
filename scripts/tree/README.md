# Allele-aware HD gene-tree pipeline

This pipeline prepares allele-labelled full-length proteins, aligns each HD
class independently, infers its protein gene tree, and draws the paired HD1/HD2
trees around allele gene cartoons. It does not cluster embeddings or assign
alleles: those are upstream, separate analyses.

```text
00_pipeline/       Slurm submission, dependencies and run initialization
01_prepare/        Join allele names to existing sequence/vector caches; exact deduplication
02_alignment/      Cached-residue vcMSA or sequence-based MAFFT; master MSA and site QC
03_inference/      Filter audited MSA columns; IQ-TREE inference; optional outgroup rooting
04_visualization/  One paired-tree/allele-cartoon PNG per selected sublocus
shared/            Common configuration and file contracts
```

## Run

Use the scientific settings in [configs/tree/pipeline.yaml](../../configs/tree/pipeline.yaml).
The selected configuration currently runs **A-alpha only**, separately for
AaHD1 and AaHD2, on **full-length proteins**. Use the separate
`configs/tree/pipeline_mat_Ab.yaml` for an A-beta-only run that preserves the
existing A-alpha output; HD1 and HD2 are never mixed.
The active alignment engine is **MAFFT `--auto`**, running on CPUs. vcMSA
remains selectable, but it is not used or allocated a GPU in this run.

```bash
bash scripts/tree/00_pipeline/submit_pipeline.sh --dry-run
bash scripts/tree/00_pipeline/submit_pipeline.sh
```

For A-beta without moving or overwriting the A-alpha results:

```bash
bash scripts/tree/00_pipeline/submit_pipeline.sh --config configs/tree/pipeline_mat_Ab.yaml
```

The A-beta run writes to `data/tree/full_length_mat_Ab/`, not the existing
A-alpha `data/tree/full_length/` directory. Run initialization archives an
entire configured output root, so separate sublocus selections alone do not
protect existing outputs if the root is reused.

When external-homologue residue embeddings are queued upstream:

```bash
bash scripts/tree/00_pipeline/submit_pipeline.sh --dependency OUTGROUP_EMBEDDING_JOB_ID
```

The lightweight submitter may run on a login node. All preparation, alignment,
tree inference and visualization run in Slurm compute jobs. Job IDs, dependency
commands, frozen configuration and logs are recorded outside the scientific
output root under `data/tree/submissions/`. A failed stage prevents downstream
stages from running. Do not invoke the compute wrapper directly on a login node.

The default V100 alignment queue is `lrz-dgx-1-v100x8`. `--gpu-partition
lrz-v100x2` selects another V100 queue; the installed FAISS build does not support
P100. Only vcMSA with `alignment.vcmsa.cpu_only: false` requests a GPU. MAFFT,
preparation, IQ-TREE and visualization run on CPU nodes. More queue/resource
options and scientific configuration details are in
[configs/tree/README.md](../../configs/tree/README.md).

## Inputs and counts

Preparation joins final allele assignments to original cached protein IDs.
It preserves the source sequence, embedding key, assigned name, class and
provenance. Excluded/unassigned predicted proteins are not promoted into
tree leaves. Included reference proteins keep their reference allele names.

Exact deduplication is **within an HD class**, based on 100% amino-acid sequence
identity, not on allele label or an approximate similarity threshold. Every
original record and allele membership remains in `deduplication.tsv`.
Identical sequences shared by different alleles have one inferred tree leaf
and multiple audited allele memberships; rendering must not invent independent
branches for those copies. Variant suffixes distinguish non-identical proteins
within one allele/class.

Tip `n=X` counts the protein input records represented by that exact sequence
within the displayed allele. Counts include predicted proteins and reference
records when references are enabled; they are **not unique-strain support**.
Total inferred unique leaves and the original-record counts are separately
recorded. Short labels such as `Aa3hd1` are display names; stable content-derived
leaf IDs connect all alignment/tree/audit files.

## Alignment and cached embeddings

vcMSA uses the cached full-length contextual ProtT5 residue vectors. The adapter
checks original IDs, full sequence equality, residue-array shape, finite values,
model identity and embedding dimensionality. Its padded file is only a storage
adapter; padding is excluded using true sequence lengths and is never treated
as amino-acid evidence. Already cached ingroup embeddings are not recomputed.

MAFFT is the selectable alternative and uses amino-acid sequences, not vectors.
Both methods produce an identical downstream contract: one unfiltered
`master.faa`, a residue-to-column index map, per-column quality measurements
and a command/provenance manifest per selected HD class.

vcMSA GPU acceleration applies to FAISS similarity search. Most alignment
graph/refinement work is still CPU work, so a GPU does not remove all runtime
bottlenecks. Alignment thread counts are explicit and cannot exceed the Slurm
CPU allocation.

## Outgroups and interpretation

The selected A-alpha external homologues are full-length Coprinopsis cinerea
a1-1 / HD1 ([UniProt A8N2T2](https://www.uniprot.org/uniprotkb/A8N2T2/entry)) and
a2-1 / HD2 ([UniProt Q00352](https://www.uniprot.org/uniprotkb/Q00352/entry)).
The A-beta-only run uses b1-1 / HD1 P40333 and b2-1 / HD2 Q00354.
Their exact sequences, checksums, versions, source accession mappings and
primary-paper evidence are in
[data/tree/reference/README.md](../../data/tree/reference/README.md).

Do not confuse Q00352, the 520-aa historical a2-1 sequence CAA56131.1, with the
different 448-aa genome protein A8N2T1 merely because both are named a2-1.
Coprinopsis a/b names also do not establish one-to-one orthology with
Schizophyllum A-alpha/A-beta. These are matching-class external homologues
under an explicit outgroup-root assumption, not verified ancestral alleles.

Full-length sequences retain conserved domains, but divergent N termini and
disordered tails can still align poorly. Inspect site QC and the retained
column map. Occupancy/entropy filtering and minimum shared-site overlap are
necessary safeguards, **not tests proving positional homology**.

IQ-TREE's original unrooted tree is always retained. Optional rooting requires
an exclusive outgroup/ingroup edge and minimum canonical-site overlap; failure
leaves a documented unrooted result rather than choosing a hidden midpoint root.
A single external tip cannot establish outgroup monophyly, exclude long-branch
attraction, or provide independent confidence in root placement.

HD1/HD2 trees are gene trees, not a whole-allele or strain phylogeny. Recombination,
paralogy, duplication and missing genes can produce differing HD1/HD2 histories;
the paired plot displays those relationships without asserting they must match.
Branch support concerns inferred splits, not confidence in allele assignments
or functional mating/docking compatibility.

## Outputs

```text
data/tree/
  full_length/
    01_prepare/
      catalog.tsv
      leaves.tsv
      deduplication.tsv
      shards/<HD class>/sequences.faa, leaves.tsv
    02_alignment/<HD class>/
      master.faa
      residue_indices.npy
      site_quality.tsv
      manifest.json
      alignment-engine inputs/logs
    03_inference/<HD class>/
      tree_input.faa
      site_filter.tsv
      tree.unrooted.nwk
      tree.rooted.nwk
      rooting.json
      manifest.json
      IQ-TREE outputs/logs
    04_visualization/
      paired-tree/cartoon PNGs and rendering metadata
    provenance/
  archive/
    previous named scientific runs
  reference/
    documented outgroup FASTA, accession/sequence audits and residue caches
  submissions/
    frozen submission configs, job IDs, commands and Slurm logs
```

Named stage paths are deterministic. Existing results are archived, rejected
or resumed according to an explicit policy; unrelated reference/model assets
are never removed by tree-run initialization. Only PNG figures are generated.
