#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Set, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build strain/sublocus consistency tables from MMseqs clusters."
    )
    parser.add_argument("--fasta", required=True, help="FASTA used for MMseqs clustering")
    parser.add_argument("--cluster-tsv", required=True, help="MMseqs *_cluster.tsv file")
    parser.add_argument("--consistency-out", required=True, help="Output strain+sublocus consistency table")
    parser.add_argument("--cluster-map-out", required=True, help="Output C-index to MMseqs representative mapping")
    parser.add_argument("--jaccard-out", required=True, help="Output all-vs-all strain+sublocus Jaccard comparison table")
    parser.add_argument(
        "--exclude-wsl",
        action="store_true",
        help="Exclude headers marked _WSL or _PWSL"
    )
    parser.add_argument(
        "--cluster-prefixed-fasta-out",
        required=True,
        help="Output FASTA where each header is prefixed with its C-index cluster ID"
    )
    return parser.parse_args()


def strip_flag_suffix(header: str) -> str:
    for suffix in ["_WSL", "_PWSL"]:
        if header.endswith(suffix):
            return header[:-len(suffix)]
    return header


def infer_flags(header: str) -> Tuple[str, bool, bool]:
    is_wsl = header.endswith("_WSL") or "_WSL" in header
    is_pwsl = header.endswith("_PWSL") or "_PWSL" in header

    flags = []
    if is_wsl:
        flags.append("WSL")
    if is_pwsl:
        flags.append("PWSL")

    return ",".join(flags) if flags else "none", is_wsl, is_pwsl


def read_fasta(path: Path) -> Dict[str, str]:
    records: Dict[str, str] = {}
    header = None
    seq_chunks: List[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records[header] = "".join(seq_chunks)
                header = line[1:].split()[0]
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence before first FASTA header at line {line_num}")
                seq_chunks.append(line)

        if header is not None:
            records[header] = "".join(seq_chunks)

    return records

def read_mmseqs_clusters(path: Path) -> Dict[str, str]:
    """
    MMseqs cluster TSV format:
        representative<TAB>member

    Returns:
        member/header -> representative/header
    Also stores stripped variants to make WSL/PWSL matching robust.
    """
    member_to_rep: Dict[str, str] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid MMseqs cluster TSV at line {line_num}: expected 2 columns."
                )

            rep, member = parts
            rep_clean = strip_flag_suffix(rep)
            member_clean = strip_flag_suffix(member)

            member_to_rep[member] = rep_clean
            member_to_rep[member_clean] = rep_clean

    return member_to_rep


def build_cluster_aliases(member_to_rep: Dict[str, str]) -> Dict[str, str]:
    representatives = sorted(set(member_to_rep.values()))
    return {rep: f"C{idx:03d}" for idx, rep in enumerate(representatives, start=1)}


def detect_sublocus(tokens: List[str]) -> Tuple[str, str, int | None]:
    """
    Detects A_alpha / A_beta or A-alpha / A-beta.
    Returns raw sublocus, clean sublocus, and start index.
    """
    for i in range(len(tokens) - 1):
        candidate_us = f"{tokens[i]}_{tokens[i + 1]}"
        candidate_dash = f"{tokens[i]}-{tokens[i + 1]}"

        if candidate_us in {"A_alpha", "A_beta"}:
            return candidate_us, "A-alpha" if candidate_us == "A_alpha" else "A-beta", i

        if candidate_dash in {"A-alpha", "A-beta"}:
            return candidate_dash, candidate_dash, i

    return "unknown", "unknown", None


def parse_ncbi_header(header: str) -> Dict[str, str]:
    """
    Handles examples like:
      ScTatD_KAI5835994.1_A_alpha_Z6_NCBI
      Schizophyllum_commune_AAB01373.1_A_alpha_Y4_NCBI
      Sc_LoenD_KAI4521757.1_HypotheticalProt_K525DRAFT_284599_NCBI

    If A_alpha/A_beta exists, use the following token as gene/protein label when possible.
    If no sublocus exists, keep sublocus unknown and assign an NCBI-derived protein ID.
    """
    clean = strip_flag_suffix(header)
    clean_no_ncbi = clean[:-5] if clean.endswith("_NCBI") else clean
    tokens = clean_no_ncbi.split("_")

    sublocus_raw, sublocus_clean, sublocus_idx = detect_sublocus(tokens)

    # Find an accession-like token, e.g. KAI5835994.1, AAB01373.1
    accession = "unknown_accession"
    accession_idx = None
    accession_pattern = re.compile(r"^[A-Z]{2,}[A-Z0-9]*\d+(?:\.\d+)?$")

    for i, tok in enumerate(tokens):
        if accession_pattern.match(tok):
            accession = tok
            accession_idx = i
            break

    # Best-effort strain/species:
    # If accession found, everything before accession is source name.
    if accession_idx is not None and accession_idx > 0:
        strain = "_".join(tokens[:accession_idx])
    else:
        strain = tokens[0] if tokens else "NCBI_UNKNOWN"

    if sublocus_idx is not None:
        # Example: A_alpha_Z6_NCBI -> gene/protein label = Z6
        if sublocus_idx + 2 < len(tokens):
            gene = tokens[sublocus_idx + 2]
        else:
            gene = accession
    else:
        # Unknown sublocus; use informative label if present, otherwise accession.
        informative = [
            tok for tok in tokens
            if tok not in {"NCBI"}
            and tok != accession
            and not accession_pattern.match(tok)
        ]

        if "HomeodomainProt" in tokens:
            gene = f"HomeodomainProt_{accession}"
        elif "HypotheticalProt" in tokens:
            gene = f"HypotheticalProt_{accession}"
        else:
            gene = f"NCBI_{accession}"

    flags, is_wsl, is_pwsl = infer_flags(header)

    return {
        "header": header,
        "clean_header": clean,
        "source": "NCBI",
        "strain": strain,
        "assembler": "NCBI",
        "sublocus": sublocus_raw,
        "sublocus_clean": sublocus_clean,
        "gene": gene,
        "gene_label": gene,
        "accession": accession,
        "augustus_model": "NA",
        "scaffold_info": "NA",
        "scaffold_region": "NA",
        "gene_start": "NA",
        "gene_end": "NA",
        "orientation": "NA",
        "flags": flags,
        "is_wsl": "1" if is_wsl else "0",
        "is_pwsl": "1" if is_pwsl else "0",
    }


def parse_bart_header(header: str) -> Dict[str, str]:
    """
    Parses Bart/AUGUSTUS-style headers.
    Example:
      ScAKK2_spades_ScAKK2_spades_NODE_435_length_19488_cov_30.982195_1-19488_A_alpha_g17_schc3_10276_13255_R
    """
    clean = strip_flag_suffix(header)
    tokens = clean.split("_")

    strain = tokens[0] if tokens else "UNKNOWN"
    assembler = tokens[1] if len(tokens) > 1 else "UNKNOWN"

    sublocus_raw, sublocus_clean, sublocus_idx = detect_sublocus(tokens)

    gene = "unknown_gene"
    gene_idx = None

    for i, tok in enumerate(tokens):
        if re.match(r"^g\d+$", tok):
            gene = tok
            gene_idx = i
            break

    augustus_model = (
        tokens[gene_idx + 1]
        if gene_idx is not None and gene_idx + 1 < len(tokens)
        else "unknown"
    )

    gene_start = "unknown"
    gene_end = "unknown"
    orientation = "unknown"

    if (
        len(tokens) >= 3
        and tokens[-1] in {"F", "R"}
        and tokens[-2].isdigit()
        and tokens[-3].isdigit()
    ):
        gene_start = tokens[-3]
        gene_end = tokens[-2]
        orientation = tokens[-1]

    scaffold_region = "unknown"
    scaffold_info = "unknown"

    if sublocus_idx is not None:
        pre_sublocus = tokens[:sublocus_idx]
        section_idx = None

        for i, tok in enumerate(pre_sublocus):
            if re.match(r"^\d+-\d+$", tok):
                section_idx = i

        if section_idx is not None:
            scaffold_region = pre_sublocus[section_idx]
            scaffold_info = "_".join(pre_sublocus[2:section_idx]) if section_idx > 2 else "unknown"

    flags, is_wsl, is_pwsl = infer_flags(header)

    return {
        "header": header,
        "clean_header": clean,
        "source": "BART",
        "strain": strain,
        "assembler": assembler,
        "sublocus": sublocus_raw,
        "sublocus_clean": sublocus_clean,
        "gene": gene,
        "gene_label": gene,
        "accession": "NA",
        "augustus_model": augustus_model,
        "scaffold_info": scaffold_info,
        "scaffold_region": scaffold_region,
        "gene_start": gene_start,
        "gene_end": gene_end,
        "orientation": orientation,
        "flags": flags,
        "is_wsl": "1" if is_wsl else "0",
        "is_pwsl": "1" if is_pwsl else "0",
    }


def parse_header(header: str) -> Dict[str, str]:
    if header.endswith("_NCBI") or "_NCBI" in header:
        return parse_ncbi_header(header)
    return parse_bart_header(header)


def cluster_set_from_string(cluster_set: str) -> Set[str]:
    if not cluster_set or cluster_set == "none":
        return set()
    return {x for x in cluster_set.split(";") if x}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def write_tsv(rows: List[Dict[str, str]], path: Path, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_cluster_prefixed_fasta(
    parsed_rows: List[Dict[str, str]],
    fasta_records: Dict[str, str],
    out_path: Path,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0

    with out_path.open("w", encoding="utf-8") as handle:
        for row in sorted(
            parsed_rows,
            key=lambda r: (r["cluster_id"], r["sublocus_clean"], r["strain"], r["gene_label"], r["header"])
        ):
            cluster_id = row["cluster_id"]

            if cluster_id == "MISSING_CLUSTER":
                continue

            header = row["header"]
            clean_header = row["clean_header"]

            seq = fasta_records.get(header) or fasta_records.get(clean_header)
            if seq is None:
                continue

            new_header = f"{cluster_id}_{header}"

            handle.write(f">{new_header}\n")
            for i in range(0, len(seq), 80):
                handle.write(seq[i:i + 80] + "\n")

            written += 1

    return written



def main() -> None:
    args = parse_args()

    fasta_records = read_fasta(Path(args.fasta))
    headers = list(fasta_records.keys())
    member_to_rep = read_mmseqs_clusters(Path(args.cluster_tsv))
    cluster_alias = build_cluster_aliases(member_to_rep)

    cluster_map_rows = [
        {
            "cluster_id": alias,
            "mmseqs_representative": rep,
        }
        for rep, alias in sorted(cluster_alias.items(), key=lambda x: x[1])
    ]

    parsed_rows: List[Dict[str, str]] = []
    missing_cluster = 0
    excluded_wsl = 0

    for header in headers:
        parsed = parse_header(header)

        if args.exclude_wsl and parsed["flags"] != "none":
            excluded_wsl += 1
            continue

        raw_rep = member_to_rep.get(header)
        if raw_rep is None:
            raw_rep = member_to_rep.get(parsed["clean_header"])

        if raw_rep is None:
            missing_cluster += 1
            cluster_id = "MISSING_CLUSTER"
            raw_rep = "MISSING_CLUSTER"
        else:
            cluster_id = cluster_alias[raw_rep]

        parsed["cluster_id"] = cluster_id
        parsed["mmseqs_representative"] = raw_rep
        parsed["gene_cluster_assignment"] = f"{cluster_id}_{parsed['gene_label']}"

        parsed_rows.append(parsed)

    # One row per strain + sublocus.
    groups: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)

    for row in parsed_rows:
        groups[(row["strain"], row["sublocus_clean"])].append(row)

    consistency_rows: List[Dict[str, str]] = []

    for (strain, sublocus), rows in sorted(groups.items()):
        genes = sorted({r["gene_label"] for r in rows})
        clusters = sorted({r["cluster_id"] for r in rows})
        sources = sorted({r["source"] for r in rows})
        flags = sorted({r["flags"] for r in rows if r["flags"] != "none"})

        assignments = sorted(
            f"{r['cluster_id']}_{r['gene_label']}"
            for r in rows
        )

        cluster_counts = Counter(r["cluster_id"] for r in rows)
        duplicate_clusters = sorted(
            c for c, n in cluster_counts.items()
            if n > 1 and c != "MISSING_CLUSTER"
        )

        consistency_rows.append({
            "strain": strain,
            "sublocus": sublocus,
            "source_types": ";".join(sources),
            "gene_count": str(len(rows)),
            "unique_gene_count": str(len(genes)),
            "cluster_count": str(len(clusters)),
            "gene_set": ";".join(genes),
            "cluster_set": ";".join(clusters),
            "gene_cluster_assignments": ";".join(assignments),
            "duplicate_cluster_ids_within_strain_sublocus": ";".join(duplicate_clusters) if duplicate_clusters else "none",
            "flags_present": ";".join(flags) if flags else "none",
            "member_headers": ";".join(r["header"] for r in rows),
        })

    # All-vs-all Jaccard comparison within the same sublocus.
    jaccard_rows: List[Dict[str, str]] = []

    for row1, row2 in combinations(consistency_rows, 2):
        if row1["sublocus"] != row2["sublocus"]:
            continue

        set1 = cluster_set_from_string(row1["cluster_set"])
        set2 = cluster_set_from_string(row2["cluster_set"])

        shared = sorted(set1 & set2)
        only1 = sorted(set1 - set2)
        only2 = sorted(set2 - set1)
        union = sorted(set1 | set2)
        score = jaccard(set1, set2)

        jaccard_rows.append({
            "sublocus": row1["sublocus"],
            "strain1": row1["strain"],
            "strain2": row2["strain"],
            "jaccard_similarity": f"{score:.4f}",
            "is_perfect_match": "1" if score == 1.0 else "0",
            "shared_cluster_count": str(len(shared)),
            "union_cluster_count": str(len(union)),
            "strain1_gene_count": row1["gene_count"],
            "strain2_gene_count": row2["gene_count"],
            "strain1_cluster_count": row1["cluster_count"],
            "strain2_cluster_count": row2["cluster_count"],
            "shared_clusters": ";".join(shared) if shared else "none",
            "only_in_strain1": ";".join(only1) if only1 else "none",
            "only_in_strain2": ";".join(only2) if only2 else "none",
            "strain1_gene_cluster_assignments": row1["gene_cluster_assignments"],
            "strain2_gene_cluster_assignments": row2["gene_cluster_assignments"],
            "strain1_cluster_set": row1["cluster_set"],
            "strain2_cluster_set": row2["cluster_set"],
        })

    consistency_fields = [
        "strain",
        "sublocus",
        "source_types",
        "gene_count",
        "unique_gene_count",
        "cluster_count",
        "gene_set",
        "cluster_set",
        "gene_cluster_assignments",
        "duplicate_cluster_ids_within_strain_sublocus",
        "flags_present",
        "member_headers",
    ]

    cluster_map_fields = [
        "cluster_id",
        "mmseqs_representative",
    ]

    jaccard_fields = [
        "sublocus",
        "strain1",
        "strain2",
        "jaccard_similarity",
        "is_perfect_match",
        "shared_cluster_count",
        "union_cluster_count",
        "strain1_gene_count",
        "strain2_gene_count",
        "strain1_cluster_count",
        "strain2_cluster_count",
        "shared_clusters",
        "only_in_strain1",
        "only_in_strain2",
        "strain1_gene_cluster_assignments",
        "strain2_gene_cluster_assignments",
        "strain1_cluster_set",
        "strain2_cluster_set",
    ]

    write_tsv(consistency_rows, Path(args.consistency_out), consistency_fields)
    write_tsv(cluster_map_rows, Path(args.cluster_map_out), cluster_map_fields)
    write_tsv(jaccard_rows, Path(args.jaccard_out), jaccard_fields)
    cluster_prefixed_records_written = write_cluster_prefixed_fasta(
        parsed_rows=parsed_rows,
        fasta_records=fasta_records,
        out_path=Path(args.cluster_prefixed_fasta_out),
    )

    print("=" * 80)
    print("CONSISTENCY TABLE SUMMARY")
    print("=" * 80)
    print(f"Input FASTA headers:                {len(headers)}")
    print(f"Rows after optional WSL filtering:  {len(parsed_rows)}")
    print(f"Strain+sublocus rows written:       {len(consistency_rows)}")
    print(f"Cluster aliases written:            {len(cluster_map_rows)}")
    print(f"Jaccard comparisons written:        {len(jaccard_rows)}")
    print(f"Missing cluster assignments:        {missing_cluster}")
    print(f"WSL/PWSL records excluded:          {excluded_wsl}")
    print(f"Consistency table:                  {args.consistency_out}")
    print(f"Cluster map:                        {args.cluster_map_out}")
    print(f"Jaccard table:                      {args.jaccard_out}")
    print(f"Cluster-prefixed FASTA:             {args.cluster_prefixed_fasta_out}")
    print(f"Cluster-prefixed records written:   {cluster_prefixed_records_written}")
    print("=" * 80)


if __name__ == "__main__":
    main()