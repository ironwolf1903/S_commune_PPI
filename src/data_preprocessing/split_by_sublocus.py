#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split a FASTA file into A-alpha, A-beta, and unknown sublocus FASTA files."
    )
    parser.add_argument("-i", "--input", required=True, help="Input FASTA file")
    parser.add_argument("-o", "--outdir", required=True, help="Output directory")
    parser.add_argument(
        "--prefix",
        default="split",
        help="Prefix for output FASTA files. Default: split"
    )
    return parser.parse_args()


def read_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    header = None
    seq_chunks = []

    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line[1:].split()[0]
                seq_chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence before first FASTA header at line {line_num}")
                seq_chunks.append(line)

        if header is not None:
            yield header, "".join(seq_chunks)


def infer_sublocus(header: str) -> str:
    if "A_alpha" in header or "A-alpha" in header:
        return "A-alpha"
    if "A_beta" in header or "A-beta" in header:
        return "A-beta"
    return "unknown"


def write_record(handle, header: str, seq: str) -> None:
    handle.write(f">{header}\n")
    for i in range(0, len(seq), 80):
        handle.write(seq[i:i + 80] + "\n")


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    alpha_path = outdir / f"{args.prefix}_A_alpha.fasta"
    beta_path = outdir / f"{args.prefix}_A_beta.fasta"
    unknown_path = outdir / f"{args.prefix}_unknown_sublocus.fasta"

    counts = {
        "A-alpha": 0,
        "A-beta": 0,
        "unknown": 0,
    }

    with (
        alpha_path.open("w", encoding="utf-8") as alpha_out,
        beta_path.open("w", encoding="utf-8") as beta_out,
        unknown_path.open("w", encoding="utf-8") as unknown_out,
    ):
        for header, seq in read_fasta(input_path):
            sublocus = infer_sublocus(header)

            if sublocus == "A-alpha":
                write_record(alpha_out, header, seq)
                counts["A-alpha"] += 1
            elif sublocus == "A-beta":
                write_record(beta_out, header, seq)
                counts["A-beta"] += 1
            else:
                write_record(unknown_out, header, seq)
                counts["unknown"] += 1

    print("=" * 80)
    print("SPLIT BY SUBLOCUS SUMMARY")
    print("=" * 80)
    print(f"A-alpha records: {counts['A-alpha']} -> {alpha_path}")
    print(f"A-beta records:  {counts['A-beta']} -> {beta_path}")
    print(f"Unknown records: {counts['unknown']} -> {unknown_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()