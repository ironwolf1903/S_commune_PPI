#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, Tuple


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-fasta", required=True)
    p.add_argument("--hd-assignment", required=True)
    p.add_argument("--allele-assignment", required=True)
    p.add_argument("--output-fasta", required=True)
    p.add_argument("--mapping-out", required=True)
    return p.parse_args()


def read_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    header = None
    chunks = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)

        if header is not None:
            yield header, "".join(chunks)


def read_assignment(path: Path) -> Dict[str, str]:
    """
    Reads files like:
      HD1:C001,C002
      Aa3:C001,C006

    Returns:
      C001 -> HD1
      C006 -> Aa3
    """
    cluster_to_label = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if ":" not in line:
                raise ValueError(f"Invalid assignment line {line_num}: {line}")

            label, clusters = line.split(":", 1)
            label = label.strip()

            for cluster in clusters.split(","):
                cluster = cluster.strip()
                if not cluster:
                    continue

                if cluster in cluster_to_label:
                    raise ValueError(
                        f"Cluster {cluster} assigned multiple times: "
                        f"{cluster_to_label[cluster]} and {label}"
                    )

                cluster_to_label[cluster] = label

    return cluster_to_label


def extract_cluster(header: str) -> str:
    """
    Expects headers like:
      C001_originalheader
    """
    first = header.split("_", 1)[0]

    if not first.startswith("C"):
        raise ValueError(f"Header does not start with cluster ID: {header}")

    return first


def write_wrapped(handle, seq: str, width: int = 80) -> None:
    for i in range(0, len(seq), width):
        handle.write(seq[i:i + width] + "\n")

def remove_cluster_prefix(header: str) -> str:
    parts = header.split("_", 1)
    if parts[0].startswith("C") and parts[0][1:].isdigit():
        return parts[1] if len(parts) > 1 else parts[0]
    return header

def main() -> None:
    args = parse_args()

    input_fasta = Path(args.input_fasta)
    hd_assignment = Path(args.hd_assignment)
    allele_assignment = Path(args.allele_assignment)
    output_fasta = Path(args.output_fasta)
    mapping_out = Path(args.mapping_out)

    cluster_to_hd = read_assignment(hd_assignment)
    cluster_to_allele = read_assignment(allele_assignment)

    records = []

    variant_counter = defaultdict(int)

    for old_header, seq in read_fasta(input_fasta):
        cluster = extract_cluster(old_header)

        allele = cluster_to_allele.get(cluster)
        hd = cluster_to_hd.get(cluster)

        if allele is None:
            allele = "UNKNOWN_ALLELE"

        if hd is None:
            hd = "UNKNOWN_HD"

        base_label = f"{allele}{hd}"

        variant_counter[base_label] += 1
        variant = variant_counter[base_label]

        new_label = f"{base_label}_Var{variant}"
        new_header = f"{new_label}_{old_header}"

        records.append({
            "sort_key": (allele, hd, variant, cluster, old_header),
            "old_header": old_header,
            "new_header": new_header,
            "cluster": cluster,
            "allele": allele,
            "hd": hd,
            "variant": str(variant),
            "sequence": seq,
        })

    records.sort(key=lambda r: r["sort_key"])

    output_fasta.parent.mkdir(parents=True, exist_ok=True)
    mapping_out.parent.mkdir(parents=True, exist_ok=True)

    with output_fasta.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(f">{rec['new_header']}\n")
            write_wrapped(out, rec["sequence"])

    with mapping_out.open("w", encoding="utf-8") as out:
        out.write(
            "new_header\told_header\tcluster\tallele_assignment\thd_assignment\tvariant\n"
        )
        for rec in records:
            out.write(
                f"{rec['new_header']}\t{rec['old_header']}\t{rec['cluster']}\t"
                f"{rec['allele']}\t{rec['hd']}\t{rec['variant']}\n"
            )

    print(f"Records written: {len(records)}")
    print(f"Output FASTA:    {output_fasta}")
    print(f"Mapping file:    {mapping_out}")


if __name__ == "__main__":
    main()