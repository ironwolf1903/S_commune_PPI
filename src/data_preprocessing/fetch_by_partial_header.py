#!/usr/bin/env python3
from pathlib import Path
import argparse

def read_query_headers(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]

def fasta_records(path):
    header = None
    seq_lines = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if line.startswith(">"):
                if header is not None:
                    yield header, seq_lines

                header = line
                seq_lines = []
            else:
                seq_lines.append(line)

        if header is not None:
            yield header, seq_lines

def main():
    parser = argparse.ArgumentParser(
        description="Fetch FASTA records whose headers contain any header listed in a txt file."
    )
    parser.add_argument("-f", "--fasta", required=True, help="Input FASTA file")
    parser.add_argument("-q", "--queries", required=True, help="TXT file with headers to search for")
    parser.add_argument("-o", "--output", required=True, help="Output FASTA file")
    args = parser.parse_args()

    query_headers = read_query_headers(args.queries)

    matched_queries = set()
    written = 0

    with open(args.output, "w", encoding="utf-8") as out:
        for header, seq_lines in fasta_records(args.fasta):
            header_without_gt = header[1:]

            matching_queries = [
                q for q in query_headers
                if q in header_without_gt
            ]

            if matching_queries:
                out.write(header + "\n")
                out.write("\n".join(seq_lines) + "\n")

                written += 1
                matched_queries.update(matching_queries)

    missing = [q for q in query_headers if q not in matched_queries]

    print(f"Written FASTA records: {written}")
    print(f"Matched query headers: {len(matched_queries)} / {len(query_headers)}")

    if missing:
        print("\nMissing query headers:")
        for q in missing:
            print(q)

if __name__ == "__main__":
    main()