# Structural modelling and prediction of interactions between Mating Type A HD proteins of *Schizophyllum commune*

## Introduction

The mating-type A locus of the split-gill mushroom *Schizophyllum commune* contains two subloci, Aα and Aβ. Each encodes homeodomain-related proteins that contribute to mating recognition and sexual development. At Aα, Y is the HD2 protein and Z is the HD1 protein. The Aα1 specificity carries Y1 alone. Aβ can carry several HD1 and HD2 genes, which makes the combination of genes in each sublocus especially important. [Genome and mating-type organisation](https://www.nature.com/articles/nbt.1643) · [Aα functional genetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC49668/) · [Aβ characterisation](https://pmc.ncbi.nlm.nih.gov/articles/PMC12193891/)

This project builds a curated catalogue of the HD genes, groups proteins by their variable N-terminal regions, and uses that catalogue to model full-length proteins and protein pairs. The interaction analysis asks whether different partners use different residues in the region upstream of the homeodomain (pre-HD), where mating specificity has been mapped for Aα.

## Reference expansion

The published HD references give reliable starting points, but they cover a limited part of the sequence diversity in the assemblies. This matters particularly at Aβ, where divergent proteins can align only partially to the original queries. We searched NCBI nr with 29 curated query records using BLASTP restricted to *S. commune* (taxon 5334). We applied sublocus-specific identity and coverage filters, removed redundant hits, checked HD1 and HD2 evidence with full-length HMMs, and clustered the retained sequences with MMseqs2 before export.

| BLASTP filter | Aα | Aβ |
| --- | ---: | ---: |
| Minimum identity | 75% | 60% |
| Minimum query coverage | 90% | 70% |
| Minimum subject coverage | 85% | 70% |
| Maximum E-value | 1 × 10⁻⁵⁰ | 1 × 10⁻⁵⁰ |

The search yielded 748 raw alignment segments. After cleanup and biological filtering, 37 sequence groups passed and 36 were added to the Miniprot library (10 Aα and 26 Aβ). The full-length HMM cutoff was 1 × 10⁻²⁵. Auxiliary HMM warnings were retained for review. The added sequences have homology-based labels and expand the query evidence available to gene prediction. The original curated queries provide the votes for sublocus reassignment. [Reference expansion workflow](scripts/hd_reference_expansion/README.md)

![Aβ BLASTP hit identity and coverage by query](figures/reference_blast_a_beta.png)

*The Aβ search recovered hits across a range of sequence identities and coverage. The coverage filters help retain informative hits from this broader search.*

![Full-length HD1 and HD2 HMM assignments](figures/reference_hmm_validation.png)

*Full-length HMM evidence supports the HD-family assignments used for the expanded query set.*

## Protein-guided gene prediction and manual curation

1. **Prepare the genomic records.** Reuse the supplied repeat annotations to soft-mask the candidate regions.
2. **Locate HD genes.** Align curated and expanded protein queries to each record with Miniprot. Select candidate neighbourhoods and use curated query support to resolve sublocus assignments where needed.
3. **Predict gene structures.** Build AUGUSTUS hints from protein alignments and predict both strands of each complete soft-masked record with the Schco3 parameter set. Candidate boundaries and individual alignments remain visible in the diagnostic plots.
4. **Validate and curate.** Assign the translated models using full-length HD1 and HD2 HMMs (E-value ≤ 1 × 10⁻⁵ in this run). Review component-domain evidence, genomic context, and discrepancies between the translated models and their protein hints.

The automated run selected **903 candidates** and retained **881 predictions** across 143 sample IDs (282 Aα and 599 Aβ). Manual review reconciled sublocus-instance labels and refined the protein catalogue using the alignments and locus plots. The curated predicted FASTAs contain **274 Aα and 542 Aβ proteins**. These curated sequences and the main reference sets feed the downstream analyses. [Gene prediction workflow](scripts/hd_gene_prediction/README.md) · [Homeodomain annotation](configs/hd_annotation/README.md)

![Example AUGUSTUS locus plot with Miniprot protein alignments](figures/augustus_locus_example.png)

*The local view places AUGUSTUS models and Miniprot hits on the same genomic coordinates. This Aα record has full-coverage extended Y and Z alignments supporting the HD2 and HD1 predictions. The same view was used to review discrepant models.*

![AUGUSTUS prediction recovery across candidate intervals](figures/augustus_candidate_recovery.png)

*The recovery plot shows supporting predictions for 297 of 297 selected Aα candidates and 604 of 606 Aβ candidates. Its denominator is the set of selected candidates.*

## Protein clustering and allele definition

ProtT5 embeds each full-length protein first. The HD envelope from the annotation workflow then defines the pre-HD slice, and the residue embeddings within that slice are mean-pooled. HDBSCAN fits four independent groups in the native 1,024-dimensional space using Euclidean distance, excess-of-mass selection, and a minimum cluster size of five. We used min_samples of three at Aα and two at Aβ. The UMAP coordinates below are for display. [Embedding workflow](scripts/embeddings/README.md)

![UMAP display of the four native-space HD clustering fits](figures/prott5_clusters.png)

*HD1 and HD2 are clustered independently within each sublocus. Cluster IDs describe protein sequence groups. Allele assignment combines those groups within each sublocus instance.*

### Aα clustering, allele assignment, and sequence alignment

The native-space fits recovered eight HD1 clusters and nine HD2 clusters with no noise assignments. The combination of HD1 and HD2 clusters within each curated sublocus instance gave **nine inferred Aα alleles across 153 instances**, consistent with the number of specificities mapped by Specht and colleagues. Five patterns match the available Aa1, Aa3, Aa4, Aa5, and Aa6 references. Four patterns have provisional labels. Aa1 accounts for the supported Y-only pattern. [Allele definition workflow](scripts/allele_definition/README.md)

![Number of curated instances supporting each assigned Aα allele](figures/aa_allele_support.png)

We aligned the pre-HD sequences separately for HD1 and HD2 with MAFFT. The displayed alignments are balanced at six sequences per represented allele so that a frequently sampled allele does not dominate the display or the consensus. The panels contain 48 HD1 sequences across eight alleles and 54 HD2 sequences across nine. [Alignment and visualisation workflow](scripts/visualization/README.md)

![Balanced pre-homeodomain sequence alignment for Aα HD1](figures/aa_hd1_pre_hd_msa.png)

![Balanced pre-homeodomain sequence alignment for Aα HD2](figures/aa_hd2_pre_hd_msa.png)

### Aβ clustering and MMseqs2 audit

Aβ has more variable gene combinations. The initial HDBSCAN fits gave 19 HD1 clusters and 12 HD2 clusters, with five noise proteins in each family. We used MMseqs2 to audit the pre-HD sequences independently of their embedding distances. Passing alignments required at least **95% identity over 95% of the shorter sequence**. Cluster merges required at least two distinct supporting proteins and 20% member support on each side.

Three supported HD1 cluster links reduced the HD1 count to 16. The single cross-cluster HD2 link did not meet the merge rule, so HD2 retained 12 clusters. Unique MMseqs2 support assigned three noise proteins per family to existing groups. Two proteins per family remained unassigned.

![MMseqs2 merge and noise-expansion audit for Aβ HD1](figures/ab_mmseqs_hd1.png)

![MMseqs2 merge and noise-expansion audit for Aβ HD2](figures/ab_mmseqs_hd2.png)

We defined each Aβ allele by the set of HD1 and HD2 cluster assignments in its sublocus instance, retaining repeated copies. The audited catalogue assigned **147 of 152 instances** to **44 supported patterns**, three of which exactly match reference patterns. The five unresolved instances each retain at least one protein assigned to noise. The 41 provisional patterns describe sequence-based assignments and require independent evidence to establish mating specificity.

![Circular Aβ allele plot with links between gene slots that share an audited cluster](figures/ab_cluster_sharing.png)

*Each group is an inferred Aβ allele. Gene slots are coloured by HD family. The 436 chords connect slots in different alleles that share a protein cluster. The outer bars count displayed links per slot. The same protein cluster can appear in several distinct allele patterns.*

## Full-length ESMFold2 monomers

**Work in progress.** The current catalogue is prepared for full-length folding of **172 Aα and 351 Aβ monomers**, deduplicated by exact sequence within allele, HD family, and cluster. The production configuration uses one seed and one diffusion sample per protein, 20 folding loops, and 200 sampling steps. QC includes pLDDT and PAE, with an AlphaFold 3 comparison for corresponding full-length reference sequences available in both workflows.

The planned structure reports include Aα overlays by HD family and allele, Aβ overlays with separate panels for gene slots within each allele, and 20-residue sliding-window Cα RMSD. The secondary-structure comparison uses P-SEA assignments in the pre-HD region and reports low-confidence residues separately. The overlays and positional summaries use the annotated HD boundary after folding. [ESMFold2 workflow](scripts/esmfold2/README.md) · [Secondary-structure report script](scripts/visualization/plot_pre_hd_secondary_structure.py)

## Full-length ESMFold2 multimers

### Literature tests

We modelled full-length reference and predicted variants of named literature pairs, then evaluated interchain contacts within the two pre-HD regions. The Aα panel covered Y4, Y5, Z4, and Z5, including same-family controls. The Aβ panel covered the characterised Ab1 and Ab4 proteins, including the reported R1–S4 and V1–Q4 combinations and their crossed comparisons. Literature expectations are kept in a reporting table and join the predicted pairs after inference. [Aα assay](https://pmc.ncbi.nlm.nih.gov/articles/PMC1208095/) · [Aβ assay](https://pmc.ncbi.nlm.nih.gov/articles/PMC12193891/) · [Literature panel workflow](scripts/esmfold2/README.md#aα-and-aβ-literature-tests)

![pLDDT-coloured ESMFold2 cartoons of the Y4–Z5 and V1–Q4 reference pairs, with full-length and pre-HD views](figures/esmfold2_supported_pairs.png)

*Experimental studies support Y4–Z5 binding at Aα and V1–Q4 interaction at Aβ. Each column shows one full-length ESMFold2 prediction and an enlarged view of its pre-HD coordinates. Colour denotes local residue confidence (pLDDT). The low ipTM and high mean interchain PAE indicate uncertainty in the overall relative placement of the chains. Models shown use seed 1 and reference accessions P37935/Q02530 and XRB46324.1/XRB46329.1.* [Asada et al. (1997)](https://doi.org/10.1093/genetics/147.1.117) · [Chu et al. (2025)](https://doi.org/10.3390/jof11060451)

Arpeggio classified atom contacts in **946 Aα and 92 Aβ models**. The report retained contacts between residues with pLDDT ≥ 70 and PAE ≤ 10 Å in both directions. These thresholds define which predicted contacts enter this analysis.

![Arpeggio contact types for the Ab1 and Ab4 literature panel](figures/ab_literature_contacts.png)

*Each cell reports how many analysed variants showed a confident pre-HD contact of the indicated type.*

### Y4 and Y5 contacts around Z4 and Z5

![Z4 pre-homeodomain contacts with Y4 and Y5](figures/aa_z4_contacts.png)

![Z5 pre-homeodomain contacts with Y4 and Y5](figures/aa_z5_contacts.png)

*Edges show residue pairs supported by at least 80% of eligible models. Edge width scales with support, and edge colour shows the most frequent Arpeggio contact type. The central track marks Z residues contacted by one or both Y partners.*

| Z reference | Recurring contacts with Y4 | Recurring contacts with Y5 | Z positions contacted by both |
| --- | ---: | ---: | ---: |
| Z4 | 33 | 55 | 17 |
| Z5 | 51 | 41 | 19 |

Asada and colleagues observed binding in vitro across full-length Y and Z combinations, with mating-type-dependent binding for the isolated N-terminal polypeptides they tested. Our full-length models also show recurring pre-HD contacts in same-allele pairs. The shared and partner-specific contacts suggest that **the positions and chemistry of the contacts** might distinguish recognition better than contact counts alone. These models generate hypotheses about the interface. An assay is needed to determine which contacts contribute to recognition or activation.

The planned broader Aα comparison holds each Z variant fixed while comparing its same-allele Y partner with Y1, using Y5 as an additional comparator. A Y1-centred view will show whether the same Y1 residues recur across Z partners. This is a proposed analysis.

## Repository guide

| Workflow | Guide |
| --- | --- |
| BLASTP reference expansion | [scripts/hd_reference_expansion](scripts/hd_reference_expansion/README.md) |
| Miniprot and AUGUSTUS prediction | [scripts/hd_gene_prediction](scripts/hd_gene_prediction/README.md) |
| HD annotation and region boundaries | [configs/hd_annotation](configs/hd_annotation/README.md) |
| Protein embeddings and clustering | [scripts/embeddings](scripts/embeddings/README.md) |
| Allele assignment | [scripts/allele_definition](scripts/allele_definition/README.md) |
| ESMFold2 folding and QC | [scripts/esmfold2](scripts/esmfold2/README.md) |
| AlphaFold 3 reference modelling | [scripts/af3](scripts/af3/README.md) |
| Representative figures | [figures](figures/) |

HPC settings are in the workflow YAMLs under [configs](configs/). Raw inputs, complete outputs, and model weights are stored under the local data tree.

## Computing and data availability

Most analyses were run on LMU’s CoolHPC cluster and on LRZ AI Systems compute nodes. Because of their size, the datasets and generated outputs will be deposited in a separate data repository when the project is complete. The deposit link will be added to this README once it is available.

## References

- Ohm et al. (2010). [Genome sequence of the model mushroom *Schizophyllum commune*](https://doi.org/10.1038/nbt.1643).
- Specht et al. (1994). [Mapping the heterogeneous DNA region that determines the nine Aα mating-type specificities](https://doi.org/10.1093/genetics/137.3.709).
- Specht et al. (1992). [Functional analysis of the homeodomain-related proteins of the Aα locus of *Schizophyllum commune*](https://pmc.ncbi.nlm.nih.gov/articles/PMC49668/).
- Asada et al. (1997). [*Schizophyllum commune* Aα mating-type proteins, Y and Z, form complexes in all combinations in vitro](https://pmc.ncbi.nlm.nih.gov/articles/PMC1208095/).
- Robertson et al. (2002). [Evidence for interaction of *Schizophyllum commune* Y mating-type proteins in vivo](https://pmc.ncbi.nlm.nih.gov/articles/PMC1462057/).
- Chu et al. (2025). [Characterization of homeodomain proteins at the Aβ sublocus in *Schizophyllum commune* and their role in sexual compatibility and development](https://pmc.ncbi.nlm.nih.gov/articles/PMC12193891/).
- Li (2023). [Protein-to-genome alignment with Miniprot](https://doi.org/10.1093/bioinformatics/btad014). Stanke et al. (2008). [Evidence-guided gene finding with AUGUSTUS](https://doi.org/10.1093/bioinformatics/btn013).
- Elnaggar et al. (2022). [ProtTrans](https://doi.org/10.1109/TPAMI.2021.3095381). McInnes et al. (2017). [HDBSCAN](https://doi.org/10.21105/joss.00205).
- Steinegger and Söding (2017). [MMseqs2](https://doi.org/10.1038/nbt.3988). Katoh and Standley (2013). [MAFFT version 7](https://doi.org/10.1093/molbev/mst010).
- Labesse et al. (1997). [P-SEA assignment of secondary structure from Cα traces](https://doi.org/10.1093/bioinformatics/13.3.291).
- Biohub (2026). [Language Modeling Materializes a World Model of Protein Biology](https://biohub.ai/papers/esm_protein.pdf). Jubb et al. (2017). [Arpeggio](https://doi.org/10.1016/j.jmb.2016.12.004).
