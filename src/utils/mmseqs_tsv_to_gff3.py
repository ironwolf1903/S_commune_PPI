#!/usr/bin/env python3

import argparse
import csv
import re
from urllib.parse import quote


def clean_attr(x):
    return quote(str(x), safe="._:-")


def main():
    parser = argparse.ArgumentParser(
        description="Convert MMseqs2/BLAST-like TSV hits to GFF3 for Geneious."
    )
    parser.add_argument("-i", "--input", required=True, help="Input TSV file")
    parser.add_argument("-o", "--output", required=True, help="Output GFF3 file")
    parser.add_argument("--source", default="MMseqs2", help="GFF3 source column")
    parser.add_argument("--type", default="match", help="GFF3 feature type")
    parser.add_argument("--max-evalue", type=float, default=None)
    parser.add_argument("--min-bits", type=float, default=None)
    parser.add_argument(
        "--zero-based",
        action="store_true",
        help="Use if tstart/tend are 0-based coordinates; converts start +1"
    )
    args = parser.parse_args()

    with open(args.input, newline="") as inp, open(args.output, "w", newline="") as out:
        reader = csv.DictReader(
            inp,
            delimiter="\t",
            fieldnames=[
                "query", "target",
                "qstart", "qend",
                "tstart", "tend",
                "evalue", "bits",
                "pident", "alnlen"
            ]
        )

        out.write("##gff-version 3\n")

        counter = 1

        for row in reader:
            query = row["query"]
            target = row["target"]

            tstart = int(float(row["tstart"]))
            tend = int(float(row["tend"]))
            evalue = float(row["evalue"])
            bits = float(row["bits"])

            if args.max_evalue is not None and evalue > args.max_evalue:
                continue

            if args.min_bits is not None and bits < args.min_bits:
                continue

            strand = "+" if tstart <= tend else "-"

            start = min(tstart, tend)
            end = max(tstart, tend)

            if args.zero_based:
                start += 1

            feature_id = f"hit_{counter}_{clean_attr(query)}"

            attributes = [
                f"ID={feature_id}",
                f"Name={clean_attr(query)}",
                f"Query={clean_attr(query)}",
                f"Target={clean_attr(target)}",
                f"Evalue={row['evalue']}",
                f"Bitscore={row['bits']}",
                f"Identity={row['pident']}",
                f"AlnLength={row['alnlen']}",
                f"Qstart={row['qstart']}",
                f"Qend={row['qend']}",
            ]

            out.write(
                f"{target}\t"
                f"{args.source}\t"
                f"{args.type}\t"
                f"{start}\t"
                f"{end}\t"
                f"{bits}\t"
                f"{strand}\t"
                f".\t"
                f"{';'.join(attributes)}\n"
            )

            counter += 1


if __name__ == "__main__":
    main()