#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect possible wrong A-alpha/A-beta sublocus assignments based on genomic overlap."
    )
    parser.add_argument("-i", "--input", required=True, help="Input FASTA file")
    parser.add_argument("-o", "--output", required=True, help="Output FASTA with _WSL/_PWSL flags appended")
    parser.add_argument("-l", "--log", required=True, help="TSV log of detected overlaps")
    parser.add_argument(
        "--strong-overlap-fraction",
        type=float,
        default=0.90,
        help="Overlap fraction above which assignment is flagged as _WSL (default: 0.90)"
    )
    parser.add_argument(
        "--possible-overlap-fraction",
        type=float,
        default=0.50,
        help="Overlap fraction above which assignment is flagged as _PWSL (default: 0.50)"
    )
    parser.add_argument(
        "--flag-alpha-only",
        action="store_true",
        help="Only flag A-alpha records when they overlap A-beta records. Recommended based on Bart's comment."
    )
    return parser.parse_args()


def read_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    header = None
    seq_chunks: List[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line[1:]
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence before first header at line {line_num}")
                seq_chunks.append(line)

    if header is not None:
        yield header, "".join(seq_chunks)


def parse_record(header: str, seq: str) -> Dict[str, object]:
    is_ncbi = header.endswith("_NCBI") or "_NCBI" in header
    tokens = header.split("_")

    strain = tokens[0] if tokens else "UNKNOWN"
    assembler = tokens[1] if len(tokens) > 1 else "UNKNOWN"

    sublocus = "unknown"
    sublocus_idx = None
    for i in range(len(tokens) - 1):
        candidate = f"{tokens[i]}_{tokens[i + 1]}"
        if candidate in {"A_alpha", "A_beta"}:
            sublocus = candidate
            sublocus_idx = i
            break

    scaffold = ""
    scaffold_start = None
    scaffold_end = None

    if sublocus_idx is not None:
        pre_sublocus = tokens[:sublocus_idx]

        # Find scaffold section token like 1-19488 or 2555209-3371330
        section_idx = None
        for i, tok in enumerate(pre_sublocus):
            if re.match(r"^\d+-\d+$", tok):
                section_idx = i

        if section_idx is not None:
            section = pre_sublocus[section_idx]
            scaffold_start, scaffold_end = map(int, section.split("-"))
            scaffold = "_".join(pre_sublocus[2:section_idx]) if section_idx > 2 else ""

    gene_start = None
    gene_end = None
    orientation = ""

    if len(tokens) >= 3 and tokens[-1] in {"F", "R"} and tokens[-2].isdigit() and tokens[-3].isdigit():
        gene_start = int(tokens[-3])
        gene_end = int(tokens[-2])
        orientation = tokens[-1]

    abs_start = None
    abs_end = None

    if scaffold_start is not None and gene_start is not None and gene_end is not None:
        # Bart's example uses absolute = scaffold_region_start + gene_relative_start
        a = scaffold_start + gene_start
        b = scaffold_start + gene_end
        abs_start, abs_end = sorted((a, b))

    return {
        "header": header,
        "sequence": seq,
        "is_ncbi": is_ncbi,
        "strain": strain,
        "assembler": assembler,
        "sublocus": sublocus,
        "scaffold": scaffold,
        "scaffold_start": scaffold_start,
        "scaffold_end": scaffold_end,
        "gene_start": gene_start,
        "gene_end": gene_end,
        "orientation": orientation,
        "abs_start": abs_start,
        "abs_end": abs_end,
        "flag": "",
        "flag_reason": "",
    }


def interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> Tuple[int, float, float]:
    overlap = max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
    len_a = a_end - a_start + 1
    len_b = b_end - b_start + 1

    frac_a = overlap / len_a if len_a else 0.0
    frac_b = overlap / len_b if len_b else 0.0

    return overlap, frac_a, frac_b


def append_flag(header: str, flag: str) -> str:
    if not flag:
        return header
    if header.endswith("_WSL") or header.endswith("_PWSL"):
        return header
    return f"{header}_{flag}"


def write_fasta(records: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            header = append_flag(str(rec["header"]), str(rec["flag"]))
            seq = str(rec["sequence"])

            handle.write(f">{header}\n")
            for i in range(0, len(seq), 80):
                handle.write(seq[i:i + 80] + "\n")


def write_log(rows: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "flag",
        "flagged_header",
        "overlap_with_header",
        "strain",
        "sublocus_flagged",
        "sublocus_other",
        "scaffold_flagged",
        "scaffold_other",
        "orientation_flagged",
        "orientation_other",
        "abs_start_flagged",
        "abs_end_flagged",
        "abs_start_other",
        "abs_end_other",
        "overlap_bp",
        "overlap_fraction_flagged",
        "overlap_fraction_other",
        "reason",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    log_path = Path(args.log).resolve()

    records = [parse_record(h, s) for h, s in read_fasta(input_path)]

    log_rows: List[Dict[str, str]] = []

    comparable = [
        r for r in records
        if not r["is_ncbi"]
        and r["sublocus"] in {"A_alpha", "A_beta"}
        and r["abs_start"] is not None
        and r["abs_end"] is not None
    ]

    for i in range(len(comparable)):
        r1 = comparable[i]
        for r2 in comparable[i + 1:]:
            if r1["strain"] != r2["strain"]:
                continue
            if r1["assembler"] != r2["assembler"]:
                continue
            if r1["scaffold"] != r2["scaffold"]:
                continue
            if r1["orientation"] and r2["orientation"] and r1["orientation"] != r2["orientation"]:
                continue
            if r1["sublocus"] == r2["sublocus"]:
                continue

            overlap_bp, frac1, frac2 = interval_overlap(
                int(r1["abs_start"]),
                int(r1["abs_end"]),
                int(r2["abs_start"]),
                int(r2["abs_end"]),
            )

            if overlap_bp <= 0:
                continue

            max_frac = max(frac1, frac2)

            if max_frac >= args.strong_overlap_fraction:
                flag = "WSL"
                reason = "strong_A_alpha_A_beta_genomic_overlap"
            elif max_frac >= args.possible_overlap_fraction:
                flag = "PWSL"
                reason = "possible_A_alpha_A_beta_genomic_overlap"
            else:
                continue

            candidates_to_flag = []

            if args.flag_alpha_only:
                if r1["sublocus"] == "A_alpha":
                    candidates_to_flag.append((r1, r2, frac1, frac2))
                if r2["sublocus"] == "A_alpha":
                    candidates_to_flag.append((r2, r1, frac2, frac1))
            else:
                candidates_to_flag.append((r1, r2, frac1, frac2))
                candidates_to_flag.append((r2, r1, frac2, frac1))

            for flagged, other, frac_flagged, frac_other in candidates_to_flag:
                existing_flag = str(flagged["flag"])
                if existing_flag != "WSL":
                    flagged["flag"] = flag
                    flagged["flag_reason"] = reason

                log_rows.append({
                    "flag": flag,
                    "flagged_header": str(flagged["header"]),
                    "overlap_with_header": str(other["header"]),
                    "strain": str(flagged["strain"]),
                    "sublocus_flagged": str(flagged["sublocus"]),
                    "sublocus_other": str(other["sublocus"]),
                    "scaffold_flagged": str(flagged["scaffold"]),
                    "scaffold_other": str(other["scaffold"]),
                    "orientation_flagged": str(flagged["orientation"]),
                    "orientation_other": str(other["orientation"]),
                    "abs_start_flagged": str(flagged["abs_start"]),
                    "abs_end_flagged": str(flagged["abs_end"]),
                    "abs_start_other": str(other["abs_start"]),
                    "abs_end_other": str(other["abs_end"]),
                    "overlap_bp": str(overlap_bp),
                    "overlap_fraction_flagged": f"{frac_flagged:.4f}",
                    "overlap_fraction_other": f"{frac_other:.4f}",
                    "reason": reason,
                })

    write_fasta(records, output_path)
    write_log(log_rows, log_path)

    flagged_wsl = sum(1 for r in records if r["flag"] == "WSL")
    flagged_pwsl = sum(1 for r in records if r["flag"] == "PWSL")

    print("=" * 80)
    print("WRONG SUBLOCUS OVERLAP DETECTION SUMMARY")
    print("=" * 80)
    print(f"Input records:        {len(records)}")
    print(f"Comparable records:   {len(comparable)}")
    print(f"WSL flagged records:  {flagged_wsl}")
    print(f"PWSL flagged records: {flagged_pwsl}")
    print(f"Log rows written:     {len(log_rows)}")
    print(f"Output FASTA:         {output_path}")
    print(f"Log file:             {log_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()