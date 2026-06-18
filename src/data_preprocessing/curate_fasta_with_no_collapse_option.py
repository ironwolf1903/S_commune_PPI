#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterator, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Globally curate protein FASTA by removing duplicate sequences, collapsing strict fragments, and flagging suspicious overlaps."
    )
    parser.add_argument("-i", "--input", required=True, help="Input FASTA file")
    parser.add_argument("-o", "--output", required=True, help="Output curated FASTA file")
    parser.add_argument("--curation-log", required=True, help="TSV log of removed sequences")
    parser.add_argument("--flag-log", required=True, help="TSV log of suspicious overlap candidates")
    parser.add_argument("--ignore-case", action="store_true", help="Treat uppercase/lowercase amino acids as identical")
    parser.add_argument("--min-overlap-aa", type=int, default=30, help="Minimum exact overlap length for flagging")
    parser.add_argument("--max-end-gap-aa", type=int, default=50, help="Maximum genomic gap for overlap flagging")
    parser.add_argument(
        "--skip-strict-fragment-collapse",
        action="store_true",
        help="Deduplicate exact sequences, but skip the strict contained-fragment collapse step.",
    )
    parser.add_argument(
        "--no-collapse",
        action="store_true",
        help="Deprecated alias for --skip-strict-fragment-collapse. Exact duplicate sequences are still removed.",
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
                    raise ValueError(f"Invalid FASTA at line {line_num}: sequence before header")
                seq_chunks.append(line)

    if header is not None:
        yield header, "".join(seq_chunks)


def normalize_sequence(seq: str, ignore_case: bool) -> str:
    return seq.upper() if ignore_case else seq



def parse_header_metadata(header: str) -> Dict[str, str]:
    tokens = header.split("_")
    is_ncbi = header.endswith("_NCBI")

    strain = tokens[0] if tokens else "UNKNOWN"

    sublocus = ""
    for i in range(len(tokens) - 1):
        candidate = f"{tokens[i]}_{tokens[i + 1]}"
        if candidate in {"A_alpha", "A_beta", "A-alpha", "A-beta"}:
            sublocus = candidate
            break

    gene_start = ""
    gene_end = ""
    orientation = ""
    if len(tokens) >= 3 and tokens[-1] in {"F", "R"} and tokens[-2].isdigit() and tokens[-3].isdigit():
        gene_start = tokens[-3]
        gene_end = tokens[-2]
        orientation = tokens[-1]

    scaffold = ""
    node_match = re.search(r"(NODE_[^_]+(?:_[^_]+)*)", header)
    if node_match:
        scaffold = node_match.group(1)

    return {
        "header": header,
        "strain": strain,
        "sublocus": sublocus,
        "scaffold": scaffold,
        "gene_start": gene_start,
        "gene_end": gene_end,
        "orientation": orientation,
        "is_ncbi": "1" if is_ncbi else "0",
    }


def choose_preferred_record(records: List[Dict[str, str]]) -> Dict[str, str]:
    """
    Preference:
    1. Keep _NCBI if available.
    2. Keep longest sequence.
    3. Stable lexicographic header.
    """
    return sorted(
        records,
        key=lambda r: (
            0 if r["is_ncbi"] == "1" else 1,
            -len(r["sequence"]),
            r["header"],
        ),
    )[0]


def genomic_overlap_or_near(rec1: Dict[str, str], rec2: Dict[str, str], max_gap: int) -> bool:
    if not rec1["scaffold"] or not rec2["scaffold"]:
        return False
    if rec1["scaffold"] != rec2["scaffold"]:
        return False
    if not rec1["orientation"] or not rec2["orientation"]:
        return False
    if rec1["orientation"] != rec2["orientation"]:
        return False
    if not rec1["gene_start"] or not rec2["gene_start"]:
        return False

    a1, a2 = sorted((int(rec1["gene_start"]), int(rec1["gene_end"])))
    b1, b2 = sorted((int(rec2["gene_start"]), int(rec2["gene_end"])))

    if max(a1, b1) <= min(a2, b2):
        return True

    gap = min(abs(a2 - b1), abs(b2 - a1))
    return gap <= max_gap


def longest_common_substring_length(s1: str, s2: str) -> int:
    if not s1 or not s2:
        return 0

    if len(s1) < len(s2):
        short, long_ = s1, s2
    else:
        short, long_ = s2, s1

    prev = [0] * (len(long_) + 1)
    best = 0

    for i in range(1, len(short) + 1):
        curr = [0] * (len(long_) + 1)
        c1 = short[i - 1]
        for j in range(1, len(long_) + 1):
            if c1 == long_[j - 1]:
                curr[j] = prev[j - 1] + 1
                best = max(best, curr[j])
        prev = curr

    return best


def write_fasta(records: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(f">{rec['header']}\n")
            seq = rec["sequence"]
            for i in range(0, len(seq), 80):
                handle.write(seq[i:i + 80] + "\n")


def write_tsv(rows: List[Dict[str, str]], path: Path, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    curation_log_path = Path(args.curation_log).resolve()
    flag_log_path = Path(args.flag_log).resolve()

    records: List[Dict[str, str]] = []

    print("=" * 80)
    print("READING FASTA")
    print("=" * 80)

    for header, seq in read_fasta(input_path):
        rec = parse_header_metadata(header)
        rec["sequence"] = seq
        rec["seq_norm"] = normalize_sequence(seq, args.ignore_case)
        records.append(rec)

    print(f"Total input records: {len(records)}")

    curation_rows: List[Dict[str, str]] = []
    flag_rows: List[Dict[str, str]] = []

    exact_removed = 0
    fragment_removed = 0

    skip_strict_fragment_collapse = args.skip_strict_fragment_collapse or args.no_collapse

    print()
    print("=" * 80)
    print("STEP 1: GLOBAL EXACT DUPLICATE COLLAPSE")
    print("=" * 80)

    seq_to_records: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for rec in records:
        seq_to_records[rec["seq_norm"]].append(rec)

    post_exact: List[Dict[str, str]] = []

    for seq_norm, same_seq_records in seq_to_records.items():
        keeper = choose_preferred_record(same_seq_records)
        post_exact.append(keeper)

        if len(same_seq_records) > 1:
            for rec in same_seq_records:
                if rec["header"] == keeper["header"]:
                    continue
                exact_removed += 1
                curation_rows.append({
                    "action": "REMOVE",
                    "reason": "exact_duplicate_sequence",
                    "kept_header": keeper["header"],
                    "removed_header": rec["header"],
                    "kept_is_ncbi": keeper["is_ncbi"],
                    "removed_is_ncbi": rec["is_ncbi"],
                    "kept_length": str(len(keeper["sequence"])),
                    "removed_length": str(len(rec["sequence"])),
                    "kept_strain": keeper["strain"],
                    "removed_strain": rec["strain"],
                    "kept_sublocus": keeper["sublocus"],
                    "removed_sublocus": rec["sublocus"],
                    "details": "Global exact duplicate collapse; preferred _NCBI, then longest, then stable header"
                })

    print(f"Exact duplicate sequences removed globally: {exact_removed}")
    print(f"Records after exact duplicate collapse: {len(post_exact)}")

    print()
    print("=" * 80)
    print("STEP 2: GLOBAL STRICT CONTAINED FRAGMENT COLLAPSE")
    print("=" * 80)

    if skip_strict_fragment_collapse:
        print("Strict contained-fragment collapse was skipped.")
        post_fragment = list(post_exact)
    else:
        removed_headers = set()

        # Sort long-to-short so longer sequences are preferentially retained
        sorted_records = sorted(post_exact, key=lambda r: -len(r["seq_norm"]))

        for i, longer in enumerate(sorted_records):
            if longer["header"] in removed_headers:
                continue

            for shorter in sorted_records[i + 1:]:
                if shorter["header"] in removed_headers:
                    continue

                if shorter["seq_norm"] and shorter["seq_norm"] in longer["seq_norm"]:
                    removed_headers.add(shorter["header"])
                    fragment_removed += 1

                    curation_rows.append({
                        "action": "REMOVE",
                        "reason": "strict_contained_fragment",
                        "kept_header": longer["header"],
                        "removed_header": shorter["header"],
                        "kept_is_ncbi": longer["is_ncbi"],
                        "removed_is_ncbi": shorter["is_ncbi"],
                        "kept_length": str(len(longer["sequence"])),
                        "removed_length": str(len(shorter["sequence"])),
                        "kept_strain": longer["strain"],
                        "removed_strain": shorter["strain"],
                        "kept_sublocus": longer["sublocus"],
                        "removed_sublocus": shorter["sublocus"],
                        "details": "Global strict contained-fragment collapse; kept longer sequence"
                    })

        post_fragment = [rec for rec in post_exact if rec["header"] not in removed_headers]

    print(f"Strict contained fragments removed globally: {fragment_removed}")
    print(f"Records after strict contained-fragment step: {len(post_fragment)}")

    print()
    print("=" * 80)
    print("STEP 3: FLAG SUSPICIOUS OVERLAP / SPLIT-PREDICTION CASES")
    print("=" * 80)

    flagged = 0

    # To avoid too many meaningless comparisons, flag only pairs with genomic support.
    for rec1, rec2 in combinations(post_fragment, 2):
        if not genomic_overlap_or_near(rec1, rec2, args.max_end_gap_aa):
            continue

        s1 = rec1["seq_norm"]
        s2 = rec2["seq_norm"]

        if s1 == s2 or s1 in s2 or s2 in s1:
            continue

        lcs = longest_common_substring_length(s1, s2)

        if lcs >= args.min_overlap_aa:
            flagged += 1
            flag_rows.append({
                "flag_type": "possible_split_or_redundant_prediction",
                "header_1": rec1["header"],
                "header_2": rec2["header"],
                "strain_1": rec1["strain"],
                "strain_2": rec2["strain"],
                "sublocus_1": rec1["sublocus"],
                "sublocus_2": rec2["sublocus"],
                "scaffold_1": rec1["scaffold"],
                "scaffold_2": rec2["scaffold"],
                "orientation_1": rec1["orientation"],
                "orientation_2": rec2["orientation"],
                "gene_start_1": rec1["gene_start"],
                "gene_end_1": rec1["gene_end"],
                "gene_start_2": rec2["gene_start"],
                "gene_end_2": rec2["gene_end"],
                "length_1": str(len(rec1["sequence"])),
                "length_2": str(len(rec2["sequence"])),
                "longest_exact_overlap_aa": str(lcs),
                "details": "Same/near genomic interval and substantial exact protein overlap; review manually"
            })

    print(f"Suspicious overlap/split-prediction pairs flagged: {flagged}")

    print()
    print("=" * 80)
    print("WRITING OUTPUTS")
    print("=" * 80)

    final_records = sorted(post_fragment, key=lambda r: r["header"])
    write_fasta(final_records, output_path)

    curation_fields = [
        "action", "reason",
        "kept_header", "removed_header",
        "kept_is_ncbi", "removed_is_ncbi",
        "kept_length", "removed_length",
        "kept_strain", "removed_strain",
        "kept_sublocus", "removed_sublocus",
        "details",
    ]

    flag_fields = [
        "flag_type",
        "header_1", "header_2",
        "strain_1", "strain_2",
        "sublocus_1", "sublocus_2",
        "scaffold_1", "scaffold_2",
        "orientation_1", "orientation_2",
        "gene_start_1", "gene_end_1",
        "gene_start_2", "gene_end_2",
        "length_1", "length_2",
        "longest_exact_overlap_aa",
        "details",
    ]

    write_tsv(curation_rows, curation_log_path, curation_fields)
    write_tsv(flag_rows, flag_log_path, flag_fields)

    print(f"Curated FASTA written to: {output_path}")
    print(f"Curation log written to: {curation_log_path}")
    print(f"Flag log written to: {flag_log_path}")

    print()
    print("=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Input records:                         {len(records)}")
    print(f"Exact duplicate sequences removed:     {exact_removed}")
    print(f"Strict contained fragments removed:    {fragment_removed}")
    print(f"Strict fragment collapse skipped:     {'yes' if skip_strict_fragment_collapse else 'no'}")
    print(f"Flagged suspicious overlap pairs:      {flagged}")
    print(f"Final curated records kept:            {len(final_records)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
