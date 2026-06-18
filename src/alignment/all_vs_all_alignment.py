#!/usr/bin/env python3

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from Bio import SeqIO
from Bio.Align import PairwiseAligner


def align_pair(args):
    id1, seq1, id2, seq2, match, mismatch, gap_open, gap_extend = args

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = match
    aligner.mismatch_score = mismatch
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend

    aln = aligner.align(seq1, seq2)[0]
    aligned1, aligned2 = str(aln[0]), str(aln[1])

    matches = 0
    aligned_positions = 0
    gaps = 0

    for a, b in zip(aligned1, aligned2):
        if a == "-" or b == "-":
            gaps += 1
            continue
        aligned_positions += 1
        if a == b:
            matches += 1

    identity = matches / aligned_positions if aligned_positions else 0
    coverage_q = aligned_positions / len(seq1) if seq1 else 0
    coverage_s = aligned_positions / len(seq2) if seq2 else 0
    coverage_min = min(coverage_q, coverage_s)
    coverage_max = max(coverage_q, coverage_s)

    return [
        id1,
        id2,
        len(seq1),
        len(seq2),
        aln.score,
        matches,
        aligned_positions,
        gaps,
        identity,
        coverage_q,
        coverage_s,
        coverage_min,
        coverage_max,
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Concurrent all-to-all global protein alignment."
    )
    parser.add_argument("-i", "--input", required=True, help="Input FASTA")
    parser.add_argument("-o", "--output", required=True, help="Output TSV")
    parser.add_argument("-t", "--threads", type=int, default=4, help="Number of workers")

    parser.add_argument("--match", type=float, default=1.0)
    parser.add_argument("--mismatch", type=float, default=-1.0)
    parser.add_argument("--gap-open", type=float, default=-10.0)
    parser.add_argument("--gap-extend", type=float, default=-0.5)

    args = parser.parse_args()

    records = [
        (rec.id, str(rec.seq).replace("*", ""))
        for rec in SeqIO.parse(args.input, "fasta")
    ]

    jobs = [
        (id1, seq1, id2, seq2, args.match, args.mismatch, args.gap_open, args.gap_extend)
        for (id1, seq1), (id2, seq2) in combinations(records, 2)
    ]

    header = [
        "query",
        "subject",
        "query_len",
        "subject_len",
        "global_score",
        "matches",
        "aligned_non_gap_positions",
        "gap_positions",
        "identity",
        "coverage_query",
        "coverage_subject",
        "coverage_min",
        "coverage_max",
    ]

    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(header)

        with ProcessPoolExecutor(max_workers=args.threads) as executor:
            futures = [executor.submit(align_pair, job) for job in jobs]

            for future in as_completed(futures):
                writer.writerow(future.result())

    print(f"Done. Wrote {len(jobs)} pairwise alignments to {args.output}")


if __name__ == "__main__":
    main()