#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Set, Tuple


CLUSTER_PREFIX_RE = re.compile(r"^(C\d{3,}(?:\.\d+)?)[_\s]")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build strain/sublocus consistency table from a cluster-prefixed FASTA."
    )
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--consistency-out", required=True)
    parser.add_argument("--jaccard-out", required=True)
    parser.add_argument("--cluster-assignments-out", required=True)
    parser.add_argument("--exclude-wsl", action="store_true")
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
    records = {}
    header = None
    seq_chunks = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records[header] = "".join(seq_chunks)
                header = line[1:].strip()
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence before first FASTA header at line {line_num}")
                seq_chunks.append(line)

        if header is not None:
            records[header] = "".join(seq_chunks)

    return records


def extract_cluster_id(header: str) -> Tuple[str, str]:
    """
    Input:
      C005_ScAKK2...
      C005.2_ScAKK2...

    Returns:
      cluster_id, header_without_cluster_prefix
    """
    m = CLUSTER_PREFIX_RE.match(header)
    if not m:
        return "MISSING_CLUSTER", header

    cluster_id = m.group(1)
    clean_header = header[m.end():]
    return cluster_id, clean_header


def detect_sublocus(tokens: List[str]) -> Tuple[str, str, int | None]:
    for i in range(len(tokens) - 1):
        candidate_us = f"{tokens[i]}_{tokens[i + 1]}"
        candidate_dash = f"{tokens[i]}-{tokens[i + 1]}"

        if candidate_us in {"A_alpha", "A_beta"}:
            return candidate_us, "A-alpha" if candidate_us == "A_alpha" else "A-beta", i

        if candidate_dash in {"A-alpha", "A-beta"}:
            return candidate_dash, candidate_dash, i

    return "unknown", "unknown", None


def parse_ncbi_header(header: str) -> Dict[str, str]:
    clean = strip_flag_suffix(header)
    clean_no_ncbi = clean[:-5] if clean.endswith("_NCBI") else clean
    tokens = clean_no_ncbi.split("_")

    sublocus_raw, sublocus_clean, sublocus_idx = detect_sublocus(tokens)

    accession = "unknown_accession"
    accession_idx = None
    accession_pattern = re.compile(r"^[A-Z]{2,}[A-Z0-9]*\d+(?:\.\d+)?$")

    for i, tok in enumerate(tokens):
        if accession_pattern.match(tok):
            accession = tok
            accession_idx = i
            break

    if accession_idx is not None and accession_idx > 0:
        strain = "_".join(tokens[:accession_idx])
    else:
        strain = tokens[0] if tokens else "NCBI_UNKNOWN"

    if sublocus_idx is not None:
        gene = tokens[sublocus_idx + 2] if sublocus_idx + 2 < len(tokens) else accession
    else:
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
        "flags": flags,
        "is_wsl": "1" if is_wsl else "0",
        "is_pwsl": "1" if is_pwsl else "0",
    }


def parse_bart_header(header: str) -> Dict[str, str]:
    clean = strip_flag_suffix(header)
    tokens = clean.split("_")

    strain = tokens[0] if tokens else "UNKNOWN"
    assembler = tokens[1] if len(tokens) > 1 else "UNKNOWN"

    sublocus_raw, sublocus_clean, sublocus_idx = detect_sublocus(tokens)

    gene = "unknown_gene"
    gene_idx = None

    # Allows g98, g98.1, g102.3 etc.
    for i, tok in enumerate(tokens):
        if re.match(r"^g\d+(?:\.\d+)?$", tok):
            gene = tok
            gene_idx = i
            break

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
        "flags": flags,
        "is_wsl": "1" if is_wsl else "0",
        "is_pwsl": "1" if is_pwsl else "0",
    }


def parse_header(header_without_cluster: str) -> Dict[str, str]:
    if header_without_cluster.endswith("_NCBI") or "_NCBI" in header_without_cluster:
        return parse_ncbi_header(header_without_cluster)
    return parse_bart_header(header_without_cluster)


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


def write_tsv(rows, path: Path, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    fasta_records = read_fasta(Path(args.fasta))

    parsed_rows = []
    excluded_wsl = 0
    missing_cluster = 0

    for full_header, seq in fasta_records.items():
        cluster_id, header_without_cluster = extract_cluster_id(full_header)

        if cluster_id == "MISSING_CLUSTER":
            missing_cluster += 1

        parsed = parse_header(header_without_cluster)

        if args.exclude_wsl and parsed["flags"] != "none":
            excluded_wsl += 1
            continue

        parsed["original_prefixed_header"] = full_header
        parsed["header"] = header_without_cluster
        parsed["clean_header"] = strip_flag_suffix(header_without_cluster)
        parsed["cluster_id"] = cluster_id
        parsed["gene_cluster_assignment"] = f"{cluster_id}_{parsed['gene_label']}"
        parsed["sequence_length"] = str(len(seq))

        parsed_rows.append(parsed)

    groups = defaultdict(list)

    for row in parsed_rows:
        groups[(row["strain"], row["sublocus_clean"])].append(row)

    consistency_rows = []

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
            "member_headers": ";".join(r["original_prefixed_header"] for r in rows),
        })

    jaccard_rows = []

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

    assignment_rows = []

    for row in sorted(parsed_rows, key=lambda r: (r["cluster_id"], r["sublocus_clean"], r["strain"], r["gene_label"])):
        assignment_rows.append({
            "cluster_id": row["cluster_id"],
            "protein_header": row["original_prefixed_header"],
            "header_without_cluster_prefix": row["header"],
            "source": row["source"],
            "strain": row["strain"],
            "sublocus": row["sublocus_clean"],
            "gene_label": row["gene_label"],
            "accession": row["accession"],
            "flags": row["flags"],
            "sequence_length": row["sequence_length"],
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

    assignment_fields = [
        "cluster_id",
        "protein_header",
        "header_without_cluster_prefix",
        "source",
        "strain",
        "sublocus",
        "gene_label",
        "accession",
        "flags",
        "sequence_length",
    ]

    write_tsv(consistency_rows, Path(args.consistency_out), consistency_fields)
    write_tsv(jaccard_rows, Path(args.jaccard_out), jaccard_fields)
    write_tsv(assignment_rows, Path(args.cluster_assignments_out), assignment_fields)

    print("=" * 80)
    print("CLUSTER-PREFIXED FASTA CONSISTENCY SUMMARY")
    print("=" * 80)
    print(f"Input FASTA headers:               {len(fasta_records)}")
    print(f"Rows after optional WSL filtering: {len(parsed_rows)}")
    print(f"Strain+sublocus rows written:      {len(consistency_rows)}")
    print(f"Jaccard comparisons written:       {len(jaccard_rows)}")
    print(f"Missing cluster prefixes:          {missing_cluster}")
    print(f"WSL/PWSL records excluded:         {excluded_wsl}")
    print(f"Consistency table:                 {args.consistency_out}")
    print(f"Jaccard table:                     {args.jaccard_out}")
    print(f"Cluster assignments table:         {args.cluster_assignments_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()