#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Iterator, List, Tuple, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove duplicate FASTA entries based on sequence content."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input FASTA file."
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output FASTA file with duplicate sequences removed."
    )
    parser.add_argument(
        "-l", "--log",
        required=True,
        help="TSV log file for removed duplicate sequences."
    )
    parser.add_argument(
        "--ignore-case",
        action="store_true",
        help="Treat lowercase/uppercase letters as identical."
    )
    parser.add_argument(
        "--strip-gaps",
        action="store_true",
        help="Remove '-' characters before duplicate checking."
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
                    raise ValueError(
                        f"Invalid FASTA format in {path} at line {line_num}: "
                        "sequence before first header."
                    )
                seq_chunks.append(line)

    if header is not None:
        yield header, "".join(seq_chunks)


def normalize_sequence(seq: str, ignore_case: bool, strip_gaps: bool) -> str:
    normalized = seq
    if ignore_case:
        normalized = normalized.upper()
    if strip_gaps:
        normalized = normalized.replace("-", "")
    return normalized


def write_fasta(records: List[Tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for header, seq in records:
            handle.write(f">{header}\n")
            for i in range(0, len(seq), 80):
                handle.write(seq[i:i + 80] + "\n")


def write_log(rows: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            "removed_header\tkept_header\tremoved_length\tkept_length\treason\n"
        )
        for row in rows:
            handle.write(
                f"{row['removed_header']}\t"
                f"{row['kept_header']}\t"
                f"{row['removed_length']}\t"
                f"{row['kept_length']}\t"
                f"{row['reason']}\n"
            )


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    log_path = Path(args.log).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input FASTA not found: {input_path}")

    seen_sequences: Dict[str, Tuple[str, str]] = {}
    kept_records: List[Tuple[str, str]] = []
    duplicate_log: List[Dict[str, str]] = []

    total = 0
    for header, seq in read_fasta(input_path):
        total += 1
        norm_seq = normalize_sequence(
            seq,
            ignore_case=args.ignore_case,
            strip_gaps=args.strip_gaps
        )

        if norm_seq in seen_sequences:
            kept_header, kept_seq = seen_sequences[norm_seq]
            duplicate_log.append({
                "removed_header": header,
                "kept_header": kept_header,
                "removed_length": str(len(seq)),
                "kept_length": str(len(kept_seq)),
                "reason": "identical_sequence"
            })
        else:
            seen_sequences[norm_seq] = (header, seq)
            kept_records.append((header, seq))

    write_fasta(kept_records, output_path)
    write_log(duplicate_log, log_path)

    print(f"Total input sequences: {total}")
    print(f"Unique sequences kept: {len(kept_records)}")
    print(f"Duplicate sequences removed: {len(duplicate_log)}")
    print(f"Deduplicated FASTA written to: {output_path}")
    print(f"Duplicate log written to: {log_path}")


if __name__ == "__main__":
    main()