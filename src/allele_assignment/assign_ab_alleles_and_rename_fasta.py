#!/usr/bin/env python3
"""
assign_ab_alleles_and_rename_fasta.py

Create operational A-beta allele assignments from:
  1) HD assignment text file
       HD1:C001,C004,...
       HD2:C010,C024,...
  2) cluster consistency TSV
  3) cluster-prefixed FASTA headers, e.g.
       >C001_ScAKK2_spades_..._A_beta_g45_...

Rules implemented:
  - strains with the same cluster_set get the same operational allele.
  - a chosen strain can be forced to a chosen allele number
    (default: ScH4-8 -> Ab6).
  - specified strains are discarded
    (default: Sc and ScBn26).
  - output FASTA headers are prefixed like:
       Ab1HD1_Var1_C001_original_header
       Ab1HD2.2_Var3_C020_original_header
  - if an allele contains multiple clusters of the same HD type,
    the HD label gets an index: HD1.1, HD1.2, HD2.1, HD2.2, ...
  - duplicate genes / duplicate cluster occurrences are kept.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Iterable


CLUSTER_PREFIX_RE = re.compile(r"^(C\d{3,}(?:\.\d+)?)[_\s]")


def natural_cluster_key(cluster: str) -> Tuple[int, float, str]:
    """
    Sort C002 before C017 and C002.1 before C002.2.
    Unknown cluster names go last-ish but remain stable.
    """
    m = re.match(r"^C(\d+)(?:\.(\d+))?$", cluster)
    if not m:
        return (10**9, 10**9, cluster)
    main = int(m.group(1))
    sub = int(m.group(2)) if m.group(2) is not None else 0
    return (main, sub, cluster)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Assign operational A-beta alleles and rename cluster-prefixed FASTA headers."
    )
    p.add_argument("--hd-assignment", required=True, help="HD assignment txt, e.g. HD1:C001,...")
    p.add_argument("--consistency", required=True, help="Cluster consistency TSV")
    p.add_argument("--fasta", required=True, help="Cluster-prefixed FASTA")

    p.add_argument("--renamed-fasta-out", required=True, help="Output renamed FASTA")
    p.add_argument("--sequence-map-out", required=True, help="Output per-sequence mapping TSV")
    p.add_argument("--allele-map-out", required=True, help="Output allele-to-cluster-set mapping TSV")

    p.add_argument(
        "--discard-strains",
        nargs="*",
        default=["Sc", "ScBn26"],
        help="Strains to exclude completely. Default: Sc ScBn26",
    )
    p.add_argument(
        "--force-allele-strain",
        default="ScH4-8",
        help="Strain whose cluster_set should get the forced allele number. Default: ScH4-8",
    )
    p.add_argument(
        "--force-allele-number",
        type=int,
        default=6,
        help="Allele number assigned to --force-allele-strain. Default: 6",
    )
    p.add_argument(
        "--only-sublocus",
        default="A-beta",
        help="Only use this sublocus from the consistency table. Default: A-beta",
    )
    p.add_argument(
        "--no-var-if-single",
        action="store_true",
        help="If set, omit _Var1_ when only one sequence supports that allele+HD-slot+cluster.",
    )
    p.add_argument(
        "--wrap",
        type=int,
        default=80,
        help="FASTA sequence wrap length. Default: 80",
    )
    return p.parse_args()


def read_hd_assignment(path: Path) -> Dict[str, str]:
    """
    Returns cluster -> HD1/HD2.
    """
    cluster_to_hd: Dict[str, str] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(f"HD assignment line {line_num} lacks ':': {line!r}")

            hd_type, clusters = line.split(":", 1)
            hd_type = hd_type.strip()
            if hd_type not in {"HD1", "HD2"}:
                raise ValueError(f"Unknown HD type at line {line_num}: {hd_type!r}")

            for cluster in clusters.split(","):
                cluster = cluster.strip()
                if not cluster:
                    continue
                if cluster in cluster_to_hd and cluster_to_hd[cluster] != hd_type:
                    raise ValueError(
                        f"Cluster {cluster} assigned to both {cluster_to_hd[cluster]} and {hd_type}"
                    )
                cluster_to_hd[cluster] = hd_type

    return cluster_to_hd


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header = None
    seq_chunks: List[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_chunks)))
                header = line[1:].strip()
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence found before FASTA header at line {line_num}")
                seq_chunks.append(line.strip())

    if header is not None:
        records.append((header, "".join(seq_chunks)))

    return records


def parse_prefixed_header(header: str) -> Tuple[str, str]:
    """
    Returns cluster_id, unprefixed_header.
    """
    m = CLUSTER_PREFIX_RE.match(header)
    if not m:
        return "MISSING_CLUSTER", header
    cluster = m.group(1)
    unprefixed = header[m.end():]
    return cluster, unprefixed


def read_consistency(path: Path, only_sublocus: str, discard_strains: set[str]) -> List[dict]:
    """
    Read consistency rows.

    Strain exclusion is case-insensitive so both ScBn26 and ScBN26 are removed
    if either spelling is passed.
    """
    discard_lower = {s.lower() for s in discard_strains}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"strain", "sublocus", "cluster_set", "member_headers", "gene_cluster_assignments"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Consistency table missing columns: {sorted(missing)}")

        rows = []
        for row in reader:
            if row["strain"].lower() in discard_lower:
                continue
            if only_sublocus and row["sublocus"] != only_sublocus:
                continue
            rows.append(row)

    return rows


def assign_alleles(
    consistency_rows: List[dict],
    force_allele_strain: str,
    force_allele_number: int,
) -> Tuple[Dict[str, str], List[dict]]:
    """
    Returns:
      cluster_set -> allele label, e.g. "C001;C002" -> "Ab1"
      allele rows for output
    """
    cluster_sets = sorted({row["cluster_set"] for row in consistency_rows})
    forced_cluster_set = None

    for row in consistency_rows:
        if row["strain"] == force_allele_strain:
            forced_cluster_set = row["cluster_set"]
            break

    used_numbers = set()
    cluster_set_to_allele: Dict[str, str] = {}

    if forced_cluster_set is not None:
        cluster_set_to_allele[forced_cluster_set] = f"Ab{force_allele_number}"
        used_numbers.add(force_allele_number)

    next_num = 1
    for cluster_set in cluster_sets:
        if cluster_set in cluster_set_to_allele:
            continue
        while next_num in used_numbers:
            next_num += 1
        cluster_set_to_allele[cluster_set] = f"Ab{next_num}"
        used_numbers.add(next_num)
        next_num += 1

    # Build allele map rows.
    by_cluster_set = defaultdict(list)
    for row in consistency_rows:
        by_cluster_set[row["cluster_set"]].append(row)

    allele_rows = []
    for cluster_set, rows in sorted(by_cluster_set.items(), key=lambda kv: allele_sort_key(cluster_set_to_allele[kv[0]])):
        allele = cluster_set_to_allele[cluster_set]
        strains = sorted(row["strain"] for row in rows)
        allele_rows.append({
            "allele": allele,
            "cluster_set": cluster_set,
            "supporting_strain_count": str(len(strains)),
            "supporting_strains": ";".join(strains),
            "gene_counts": ";".join(str(row.get("gene_count", "")) for row in rows),
            "member_headers": ";".join(row["member_headers"] for row in rows),
        })

    return cluster_set_to_allele, allele_rows


def allele_sort_key(allele: str) -> int:
    m = re.match(r"^Ab(\d+)$", allele)
    return int(m.group(1)) if m else 10**9


def build_header_to_context(
    consistency_rows: List[dict],
    cluster_set_to_allele: Dict[str, str],
) -> Dict[str, dict]:
    """
    Maps each unprefixed member header to strain, cluster_set, allele.
    """
    header_to_context = {}
    for row in consistency_rows:
        allele = cluster_set_to_allele[row["cluster_set"]]
        member_headers = [h for h in row["member_headers"].split(";") if h]
        for h in member_headers:
            if h in header_to_context:
                # Same protein header appearing twice would be suspicious, but keep first and mark.
                header_to_context[h]["duplicate_header_in_consistency"] = "1"
                continue
            header_to_context[h] = {
                "strain": row["strain"],
                "sublocus": row["sublocus"],
                "cluster_set": row["cluster_set"],
                "allele": allele,
                "duplicate_header_in_consistency": "0",
            }
    return header_to_context


def build_hd_slots_for_alleles(
    allele_rows: List[dict],
    cluster_to_hd: Dict[str, str],
) -> Dict[Tuple[str, str], str]:
    """
    Returns (allele, cluster) -> HD slot label, e.g. HD1, HD2.1, HD2.2.
    If an allele has multiple clusters of the same HD type, index all of them.
    """
    allele_cluster_to_slot: Dict[Tuple[str, str], str] = {}

    for row in allele_rows:
        allele = row["allele"]
        clusters = [c for c in row["cluster_set"].split(";") if c]
        by_hd = defaultdict(list)
        for c in clusters:
            by_hd[cluster_to_hd.get(c, "HDUNK")].append(c)

        for hd_type, hd_clusters in by_hd.items():
            hd_clusters = sorted(hd_clusters, key=natural_cluster_key)
            if hd_type in {"HD1", "HD2"} and len(hd_clusters) == 1:
                allele_cluster_to_slot[(allele, hd_clusters[0])] = hd_type
            else:
                for idx, c in enumerate(hd_clusters, start=1):
                    allele_cluster_to_slot[(allele, c)] = f"{hd_type}.{idx}"

    return allele_cluster_to_slot


def build_variant_indices(sequence_rows: List[dict]) -> Dict[int, Tuple[int, int]]:
    """
    For each sequence row, assign VarX within:
       allele + hd_slot + cluster
    Returns index in sequence_rows -> (var_index, total_variants_for_group)
    """
    groups = defaultdict(list)
    for idx, row in enumerate(sequence_rows):
        key = (row["allele"], row["hd_slot"], row["cluster_id"])
        groups[key].append(idx)

    idx_to_var = {}
    for key, indices in groups.items():
        indices = sorted(
            indices,
            key=lambda i: (
                sequence_rows[i].get("strain", ""),
                sequence_rows[i].get("gene_label_guess", ""),
                sequence_rows[i].get("unprefixed_header", ""),
                sequence_rows[i].get("original_header", ""),
            ),
        )
        total = len(indices)
        for var_idx, row_idx in enumerate(indices, start=1):
            idx_to_var[row_idx] = (var_idx, total)

    return idx_to_var


def guess_gene_label_from_header(header: str) -> str:
    """
    Best-effort gene label only for sorting/diagnostics.
    Supports g110, g110.1, g110.2 and NCBI labels after A_beta.
    """
    tokens = header.split("_")
    for tok in tokens:
        if re.match(r"^g\d+(?:\.\d+)?$", tok):
            return tok
    for i in range(len(tokens) - 2):
        if f"{tokens[i]}_{tokens[i+1]}" == "A_beta":
            return tokens[i+2]
    return "unknown_gene"


def main() -> None:
    args = parse_args()

    hd_path = Path(args.hd_assignment)
    consistency_path = Path(args.consistency)
    fasta_path = Path(args.fasta)

    cluster_to_hd = read_hd_assignment(hd_path)
    consistency_rows = read_consistency(
        consistency_path,
        only_sublocus=args.only_sublocus,
        discard_strains=set(args.discard_strains),
    )

    cluster_set_to_allele, allele_rows = assign_alleles(
        consistency_rows,
        force_allele_strain=args.force_allele_strain,
        force_allele_number=args.force_allele_number,
    )
    header_to_context = build_header_to_context(consistency_rows, cluster_set_to_allele)
    allele_cluster_to_slot = build_hd_slots_for_alleles(allele_rows, cluster_to_hd)

    fasta_records = read_fasta(fasta_path)

    sequence_rows: List[dict] = []
    missing_context = 0
    missing_hd = 0

    for original_header, seq in fasta_records:
        cluster_id, unprefixed_header = parse_prefixed_header(original_header)

        ctx = header_to_context.get(unprefixed_header)
        if ctx is None:
            # This includes discarded strains and any FASTA/consistency mismatch.
            missing_context += 1
            continue

        allele = ctx["allele"]
        hd_type = cluster_to_hd.get(cluster_id, "HDUNK")
        if hd_type == "HDUNK":
            missing_hd += 1

        hd_slot = allele_cluster_to_slot.get((allele, cluster_id), hd_type)
        gene_label_guess = guess_gene_label_from_header(unprefixed_header)

        sequence_rows.append({
            "original_header": original_header,
            "unprefixed_header": unprefixed_header,
            "cluster_id": cluster_id,
            "hd_type": hd_type,
            "hd_slot": hd_slot,
            "allele": allele,
            "strain": ctx["strain"],
            "cluster_set": ctx["cluster_set"],
            "gene_label_guess": gene_label_guess,
            "sequence": seq,
            "sequence_length": str(len(seq)),
            "duplicate_header_in_consistency": ctx.get("duplicate_header_in_consistency", "0"),
        })

    idx_to_var = build_variant_indices(sequence_rows)

    # Fill final headers.
    for idx, row in enumerate(sequence_rows):
        var_idx, var_total = idx_to_var[idx]
        allele_hd_prefix = f"{row['allele']}{row['hd_slot']}"

        if args.no_var_if_single and var_total == 1:
            new_header = f"{allele_hd_prefix}_{row['cluster_id']}_{row['unprefixed_header']}"
            var_label = "none"
        else:
            var_label = f"Var{var_idx}"
            new_header = f"{allele_hd_prefix}_{var_label}_{row['cluster_id']}_{row['unprefixed_header']}"

        row["variant_index"] = str(var_idx)
        row["variant_total_for_allele_hd_cluster"] = str(var_total)
        row["variant_label"] = var_label
        row["new_header"] = new_header

    # Write renamed FASTA.
    renamed_fasta_out = Path(args.renamed_fasta_out)
    renamed_fasta_out.parent.mkdir(parents=True, exist_ok=True)
    with renamed_fasta_out.open("w", encoding="utf-8") as handle:
        for row in sorted(
            sequence_rows,
            key=lambda r: (allele_sort_key(r["allele"]), r["hd_slot"], natural_cluster_key(r["cluster_id"]), int(r["variant_index"]), r["strain"], r["unprefixed_header"])
        ):
            handle.write(f">{row['new_header']}\n")
            seq = row["sequence"]
            for i in range(0, len(seq), args.wrap):
                handle.write(seq[i:i + args.wrap] + "\n")

    # Write sequence map.
    sequence_map_fields = [
        "new_header",
        "original_header",
        "unprefixed_header",
        "allele",
        "hd_type",
        "hd_slot",
        "variant_label",
        "variant_index",
        "variant_total_for_allele_hd_cluster",
        "cluster_id",
        "strain",
        "gene_label_guess",
        "cluster_set",
        "sequence_length",
        "duplicate_header_in_consistency",
    ]
    sequence_map_out = Path(args.sequence_map_out)
    sequence_map_out.parent.mkdir(parents=True, exist_ok=True)
    with sequence_map_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sequence_map_fields, delimiter="\t")
        writer.writeheader()
        for row in sorted(
            sequence_rows,
            key=lambda r: (allele_sort_key(r["allele"]), r["hd_slot"], natural_cluster_key(r["cluster_id"]), int(r["variant_index"]), r["strain"], r["unprefixed_header"])
        ):
            writer.writerow({field: row.get(field, "") for field in sequence_map_fields})

    # Add HD slot summary to allele rows and write allele map.
    for row in allele_rows:
        allele = row["allele"]
        clusters = [c for c in row["cluster_set"].split(";") if c]
        slot_parts = []
        for c in sorted(clusters, key=natural_cluster_key):
            slot_parts.append(f"{c}:{allele_cluster_to_slot.get((allele, c), cluster_to_hd.get(c, 'HDUNK'))}")
        row["cluster_hd_slots"] = ";".join(slot_parts)

    allele_map_fields = [
        "allele",
        "cluster_set",
        "cluster_hd_slots",
        "supporting_strain_count",
        "supporting_strains",
        "gene_counts",
        "member_headers",
    ]
    allele_map_out = Path(args.allele_map_out)
    allele_map_out.parent.mkdir(parents=True, exist_ok=True)
    with allele_map_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=allele_map_fields, delimiter="\t")
        writer.writeheader()
        for row in sorted(allele_rows, key=lambda r: allele_sort_key(r["allele"])):
            writer.writerow({field: row.get(field, "") for field in allele_map_fields})

    print("=" * 80)
    print("A-BETA OPERATIONAL ALLELE FASTA RENAMING SUMMARY")
    print("=" * 80)
    print(f"HD assignment clusters loaded:       {len(cluster_to_hd)}")
    print(f"Consistency rows used:               {len(consistency_rows)}")
    print(f"Unique cluster sets / alleles:       {len(allele_rows)}")
    print(f"Forced allele strain:                {args.force_allele_strain} -> Ab{args.force_allele_number}")
    print(f"Discarded strains:                   {', '.join(args.discard_strains) if args.discard_strains else 'none'}")
    print(f"Input FASTA records:                 {len(fasta_records)}")
    print(f"Renamed FASTA records written:       {len(sequence_rows)}")
    print(f"FASTA records skipped/no context:    {missing_context}")
    print(f"Sequences with unknown HD assignment:{missing_hd}")
    print(f"Renamed FASTA:                       {args.renamed_fasta_out}")
    print(f"Sequence map:                        {args.sequence_map_out}")
    print(f"Allele map:                          {args.allele_map_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
