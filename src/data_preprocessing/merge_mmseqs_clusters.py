#!/usr/bin/env python3
"""
Merge proteins into mmseqs easy-cluster assignments using subject,target pairs.

Input 1: mmseqs easy-cluster cluster_assignment.tsv
         two columns, tab-separated: cluster_name/member, protein_header

Input 2: merge map CSV/TSV with columns: subject,target
         subject will be moved/added into the same cluster as target.

Output: updated cluster_assignment.tsv plus a report TSV.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def sniff_delimiter(path: Path) -> str:
    sample = path.read_text(encoding="utf-8", errors="replace")[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,")
        return dialect.delimiter
    except csv.Error:
        return "\t" if "\t" in sample else ","


def load_clusters(path: Path) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    cluster_to_members: Dict[str, List[str]] = defaultdict(list)
    protein_to_cluster: Dict[str, str] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not x.strip() for x in row):
                continue
            if len(row) < 2:
                raise ValueError(f"Bad cluster row at line {line_no}: expected 2 tab-separated columns, got {row!r}")

            cluster = row[0].strip()
            member = row[1].strip()
            if not cluster or not member:
                raise ValueError(f"Empty cluster/member at line {line_no}: {row!r}")

            cluster_to_members[cluster].append(member)

            # In normal mmseqs output each protein should appear once.
            if member in protein_to_cluster and protein_to_cluster[member] != cluster:
                raise ValueError(
                    f"Protein occurs in multiple clusters: {member}\n"
                    f"  first: {protein_to_cluster[member]}\n"
                    f"  second: {cluster}\n"
                )
            protein_to_cluster[member] = cluster

    return dict(cluster_to_members), protein_to_cluster


def find_matching_protein(query: str, protein_to_cluster: Dict[str, str]) -> Tuple[Optional[str], str]:
    """
    Exact match first. If that fails, allow substring matching because some FASTA
    headers may contain prefixes/suffixes such as cluster IDs.
    Returns (matched_protein, status).
    """
    if query in protein_to_cluster:
        return query, "exact"

    matches = [protein for protein in protein_to_cluster if query in protein or protein in query]
    if len(matches) == 1:
        return matches[0], "substring"
    if len(matches) > 1:
        return None, "ambiguous"
    return None, "missing"


def load_merge_pairs(path: Path) -> List[Tuple[str, str]]:
    delimiter = sniff_delimiter(path)
    pairs: List[Tuple[str, str]] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError("Merge file has no header. Expected columns: subject,target")

        normalized = {name.strip().lower(): name for name in reader.fieldnames}
        if "subject" not in normalized or "target" not in normalized:
            raise ValueError(f"Merge file must contain columns 'subject' and 'target'. Found: {reader.fieldnames}")

        subject_col = normalized["subject"]
        target_col = normalized["target"]

        for line_no, row in enumerate(reader, start=2):
            subject = (row.get(subject_col) or "").strip()
            target = (row.get(target_col) or "").strip()
            if not subject or not target:
                raise ValueError(f"Empty subject/target in merge file at line {line_no}: {row!r}")
            pairs.append((subject, target))

    return pairs


def remove_member(cluster_to_members: Dict[str, List[str]], cluster: str, member: str) -> None:
    cluster_to_members[cluster] = [x for x in cluster_to_members[cluster] if x != member]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move/add subject proteins into the same mmseqs cluster as their target proteins."
    )
    parser.add_argument("cluster_assignment", type=Path, help="mmseqs cluster_assignment.tsv / cluster TSV")
    parser.add_argument("merge_pairs", type=Path, help="CSV/TSV with columns subject,target")
    parser.add_argument("-o", "--output", type=Path, default=Path("cluster_assignment_merged.tsv"))
    parser.add_argument("--report", type=Path, default=Path("merge_report.tsv"))
    parser.add_argument(
        "--keep-old-membership",
        action="store_true",
        help="Add subject to target cluster but do NOT remove it from its old cluster. Default: move subject."
    )
    parser.add_argument(
        "--add-missing-subjects",
        action="store_true",
        help="If subject is not already in cluster assignment, add it to target cluster. Default: skip missing subjects."
    )
    args = parser.parse_args()

    cluster_to_members, protein_to_cluster = load_clusters(args.cluster_assignment)
    pairs = load_merge_pairs(args.merge_pairs)

    report_rows = []

    for subject_raw, target_raw in pairs:
        target_match, target_status = find_matching_protein(target_raw, protein_to_cluster)
        subject_match, subject_status = find_matching_protein(subject_raw, protein_to_cluster)

        if target_match is None:
            report_rows.append([subject_raw, target_raw, subject_status, target_status, "SKIPPED", "target missing/ambiguous", "", ""])
            continue

        target_cluster = protein_to_cluster[target_match]

        if subject_match is None:
            if subject_status == "missing" and args.add_missing_subjects:
                subject_to_add = subject_raw
                if subject_to_add not in cluster_to_members[target_cluster]:
                    cluster_to_members[target_cluster].append(subject_to_add)
                    protein_to_cluster[subject_to_add] = target_cluster
                report_rows.append([subject_raw, target_raw, subject_status, target_status, "ADDED", "subject was absent", "", target_cluster])
            else:
                report_rows.append([subject_raw, target_raw, subject_status, target_status, "SKIPPED", "subject missing/ambiguous", "", target_cluster])
            continue

        old_cluster = protein_to_cluster[subject_match]

        if old_cluster == target_cluster:
            report_rows.append([subject_raw, target_raw, subject_status, target_status, "UNCHANGED", "already in target cluster", old_cluster, target_cluster])
            continue

        if not args.keep_old_membership:
            remove_member(cluster_to_members, old_cluster, subject_match)

        if subject_match not in cluster_to_members[target_cluster]:
            cluster_to_members[target_cluster].append(subject_match)

        protein_to_cluster[subject_match] = target_cluster
        report_rows.append([subject_raw, target_raw, subject_status, target_status, "MOVED", "", old_cluster, target_cluster])

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for cluster, members in cluster_to_members.items():
            for member in members:
                writer.writerow([cluster, member])

    with args.report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "subject", "target", "subject_match_status", "target_match_status",
            "action", "note", "old_cluster", "new_cluster"
        ])
        writer.writerows(report_rows)

    print(f"Wrote merged cluster assignment: {args.output}")
    print(f"Wrote merge report: {args.report}")


if __name__ == "__main__":
    main()
