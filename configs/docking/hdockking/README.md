# HADDOCK3 A-alpha interaction pipeline configuration

This configuration runs a three-stage, resumable HADDOCK3 pilot under
`data/docking/hdockking`. The input set contains all 14 available A-alpha HD
proteins, giving 105 deterministic unordered pairs including 14 self-pairs.
The project spelling `hdockking` is retained for compatibility.

## Files

- `pipeline.yaml`: shared paths, stage index, and scheduler selection.
- `stage_yamls/01_preprocessing.yaml`: residue selection and AIR construction.
- `stage_yamls/02_docking.yaml`: HADDOCK, scoring, PRODIGY, cleanup, arrays, and resources.
- `stage_yamls/03_analysis.yaml`: label rules, plot switches, and analysis resources.
- `input_tables/proteins.tsv`: the complete A-alpha pilot metadata.
- `input_tables/known_interactions.tsv`: explicit A-alpha interaction evidence.

There is deliberately no classification stage. Stage 03 displays explicit,
rule-inferred, and unknown pairs but does not train a model or assign predicted
interaction labels.

## `pipeline.yaml`

| Option | Meaning |
| --- | --- |
| `output_root` | Backend-specific root; currently `data/docking/hdockking`. |
| `inputs.proteins` | Protein metadata and input PDB paths. |
| `inputs.known_interactions` | Explicit positive/negative/unknown evidence. |
| `inputs.pesto` | Residue-level PeSTo probabilities and AF3 pLDDT. |
| `inputs.dssp` | Residue-level DSSP relative solvent accessibility. |
| `stage_yamls` | Exactly the three numbered stage documents. |
| `slurm.cluster` | Optional Slurm cluster name; `null` uses the current login cluster. |
| `slurm.partition`, `qos`, `account` | Submission routing values. They do not affect YAML parsing or scientific results. |
| `slurm.mail_type` | Must remain `NONE`. |

## Stage 01: preprocessing

Only residues strictly N-terminal to the annotated homeodomain are eligible.
The pipeline checks PeSTo, DSSP, PDB sequence identity, residue numbering, and
AF3 pLDDT consistency before selecting restraints.

| Option | Meaning |
| --- | --- |
| `active_probability` | Minimum PeSTo protein-binding probability for a strict active candidate. |
| `active_plddt` | Minimum AF3 pLDDT for a strict active candidate. |
| `min_active` | Minimum selected active residues required for a protein to be dockable. |
| `max_active_residues` | Maximum actives retained after ranking by PeSTo probability, pLDDT, then residue number. Current: 15. |
| `passive_neighbor_enabled` | Enable accessible spatial neighbors around selected actives. |
| `passive_probability` | Minimum PeSTo probability for the neighbor route. `0.0` permits any probability. |
| `passive_plddt` | Minimum pLDDT for the neighbor route. |
| `passive_radius_angstrom` | Maximum heavy-atom distance to any selected active residue. Current: 6.5 Å. |
| `passive_min_relative_accessibility` | Minimum DSSP relative accessibility for the neighbor route. Current: 0.40. |
| `overflow_passive_enabled` | Let strict active candidates displaced by the active cap become passive. |
| `overflow_min_relative_accessibility` | Minimum DSSP relative accessibility for the active-cap overflow route. Current: 0.40. |
| `plddt_consistency_tolerance` | Maximum allowed difference between PeSTo-table pLDDT and PDB B-factor pLDDT. |
| `air_distance`, `air_lower`, `air_upper` | Native CNS ambiguous-restraint distance terms. |

Each active residue in chain A receives one ambiguous AIR to any active or
passive residue in chain B, and the reciprocal statements are generated from B
to A. These are ambiguous interface restraints, not one-to-one contacts.
Residue audit tables record accessibility, active rank, nearest-active distance,
selection, and reason.

## Stage 02: docking, scoring, affinity, and cleanup

The configured per-pair flow is:

```text
topoaa
  -> rigidbody (1,000 models)
  -> seletop (best 200)
  -> flexref (up to 200)
  -> emref (up to 200)
  -> clustfcc (all successful final models; minimum cluster population 10)
  -> caprieval
  -> detailed geometry/contact scoring (best 50)
  -> PRODIGY (best 30 by HADDOCK score)
  -> retain best 2 PDBs and remove the large attempt tree
```

`seletop.select` is the setting that controls how many structures enter
`flexref` and `emref`. `scoring.top_models`, `affinity.top_n`, and
`cleanup.retain_top_models` are later, independent limits.

### Execution and native HADDOCK modules

| Option | Meaning |
| --- | --- |
| `command` | HADDOCK3 command prefix. |
| `pair_workers` | Independent pairs run concurrently inside one array task. Current: 1. |
| `general.ncores` | HADDOCK workers per pair. Current: 40. |
| `general.mode` | Must remain `local`; the outer pipeline manages Slurm. |
| `general.clean`, `postprocess`, `max_cpus` | Native HADDOCK execution switches. |
| `restraint_modules` | Module names that receive the pair AIR file. |
| `modules` | Ordered native HADDOCK module definitions. Arbitrary supported module parameters can be added under `params`. |
| `rigidbody.sampling` | Number of rigid-body candidates. Current: 1,000. |
| `seletop.select` | Best rigid-body structures sent to flexible refinement. Current: 200. |
| `tolerance` | Percentage of requested structures allowed to fail before the native module aborts. It is not an AIR tolerance. |
| `randremoval` | Randomly omit one restraint partition per generated model. Enabled in rigidbody, flexref, and emref. |
| `npart` | Number of restraint partitions. With `npart: 2`, each model omits 1/2 of the AIR statements. |
| `clustfcc.min_population` | Minimum number of final models required to report a cluster. Current: 10. |

Random removal is deterministic for the configured seeds. It reduces the risk
that every model is forced by the identical full PeSTo-derived restraint set.
Detailed AIR diagnostics are still evaluated afterward against the complete
active/passive definition.

### Scoring, affinity, and cleanup

| Option | Meaning |
| --- | --- |
| `scoring.top_models` | Best final models used for contacts, AIR geometry, BSA summaries, and contact convergence. Current: 50. |
| `scoring.contact_cutoff_angstrom` | Heavy-atom inter-chain contact cutoff. |
| `scoring.air_violation_tolerance_angstrom` | Extra allowance used only by the post-docking AIR geometry audit. |
| `affinity.selection` | `top_models` or `top_clusters`; currently `top_models`. |
| `affinity.top_n` | Maximum models passed to PRODIGY. Current: 30. |
| `affinity.top_clusters` | Cluster-rank limit when `selection: top_clusters`. |
| `affinity.models_per_cluster` | Per-cluster model limit when `selection: top_clusters`. |
| `affinity.ncores` | PRODIGY workers per pair. |
| `affinity.params` | PRODIGY chains, contact/accessibility cutoffs, and temperature. |
| `cleanup.enabled` | Delete the full successful native run tree after all compact results are secured. |
| `cleanup.retain_top_models` | Best final PDBs retained as `pdb.gz`. Current: 2. |
| `cleanup.retain_compressed_logs` | Preserve compressed HADDOCK and PRODIGY logs. |
| `cleanup.cleanup_failed_attempts` | Delete failed attempts; false preserves restart data and diagnostics. |

### Slurm arrays and resources

| Option | Meaning |
| --- | --- |
| `array.pairs_per_task` | Pair assignments per array element. Current: 3, keeping the array below the LRZ QOS submission-count limit. |
| `array.max_concurrent_tasks` | Slurm `%N` array concurrency. Current: 5. |
| `array.requeue_limit` | Maximum signal-driven requeues per array element. |
| `slurm.cpus` | CPUs requested per array element. Current: 40. |
| `slurm.memory` | Memory requested per array element. Current: 64 GB. |
| `slurm.time` | Array-element time limit. Current: 2 days. |
| `slurm.collector` | Small resources for post-array aggregation. |

The launcher enforces:

```text
slurm.cpus >= pair_workers × maximum per-pair worker count
```

The current plan runs one pair with 40 HADDOCK workers per 40-core task. The
three pairs assigned to an array element run sequentially. Five concurrent
array elements allow at most five simultaneous protein pairs and 200 cluster
CPUs. With 105 pairs and three pairs per element, the plan contains 35 array
elements with a `%5` concurrency limit. Completed pair receipts are verified
and excluded on resubmission.

## Stage 03: labeled descriptive analysis

Explicit TSV evidence overrides inferred rules. Inferred rules are categorical
and have confidence 1.0. `nonself_opposite_hd_positive` remains disabled.

| Rule | Meaning |
| --- | --- |
| `cross_sublocus_negative` | Known subloci differ. Irrelevant in this A-alpha-only pilot but retained as a switch. |
| `same_hd_type_negative` | Both proteins belong to HD1 or both to HD2. |
| `same_allele_negative` | Both proteins are from the same allele. |
| `singleton_allele_opposite_hd_positive` | An allele represented by only one HD family can interact with the opposite family from other alleles in the same sublocus, regardless of how many instances represent that family. |
| `nonself_opposite_hd_positive` | Broadly label every nonself opposite-HD, same-sublocus pair positive. Disabled. |

Every plot family has a boolean under `plots`. Contact-frequency plots default
to false because they create one file per measured pair. PCA is exploratory:
it projects configured docking/affinity metrics and colors points by evidence;
it does not train or predict interaction classes.

Stage 03 has fixed output sections:

```text
03_analysis/
  tables/       pair_metrics.tsv, labels.tsv, plot indexes, PCA coordinates
  plots/
    heatmaps/
    distributions/
    relationships/
    convergence/
    contacts/   only when enabled
    self_nonself/
  reports/      README.md, report.md, summary.json
```

Plots use green for positives, red for negatives, and gray for unknowns.
Explicit evidence uses circles, inferred rules use triangles, and diamonds mark
explicit evidence supported by the same rule. Distributions use separate
categorical box-and-point groups rather than dashed and solid density curves.

## Validate and submit

From the repository root:

```bash
source scripts/configuration/env.sh
conda activate hdockking
python -m scripts.docking.hdockking validate
python -m scripts.docking.hdockking slurm
python -m scripts.docking.hdockking slurm --submit
```

The first `slurm` call previews the exact commands and creates a deterministic,
content-addressed batch manifest. It submits nothing. The `--submit` call reuses
that same manifest and submits preprocessing, the docking array, the collector,
and analysis with dependencies. All jobs use `--mail-type=NONE`.
