#!/usr/bin/env python3

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert HMMER domtblout output to GFF3."
    )
    parser.add_argument("-i", "--input", required=True, help="Input HMMER domtblout file")
    parser.add_argument("-o", "--output", required=True, help="Output GFF3 file")
    parser.add_argument(
        "--coord",
        choices=["ali", "env"],
        default="ali",
        help="Coordinate type to use for GFF start/end: ali or env. Default: ali"
    )
    return parser.parse_args()


def parse_domtblout_line(line):
    fields = line.rstrip("\n").split(maxsplit=22)

    if len(fields) < 22:
        return None

    return {
        "target": fields[0],
        "target_acc": fields[1],
        "target_len": fields[2],
        "query": fields[3],
        "query_acc": fields[4],
        "query_len": fields[5],
        "full_evalue": fields[6],
        "full_score": fields[7],
        "full_bias": fields[8],
        "domain_num": fields[9],
        "domain_total": fields[10],
        "c_evalue": fields[11],
        "i_evalue": fields[12],
        "domain_score": fields[13],
        "domain_bias": fields[14],
        "hmm_from": fields[15],
        "hmm_to": fields[16],
        "ali_from": fields[17],
        "ali_to": fields[18],
        "env_from": fields[19],
        "env_to": fields[20],
        "acc": fields[21],
        "description": fields[22] if len(fields) > 22 else "."
    }


def gff_escape(value):
    return str(value).replace(";", "%3B").replace("=", "%3D").replace(" ", "%20")


def main():
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    with input_path.open() as infile, output_path.open("w") as out:
        out.write("##gff-version 3\n")

        hit_id = 1

        for line in infile:
            if line.startswith("#") or not line.strip():
                continue

            hit = parse_domtblout_line(line)

            if hit is None:
                continue

            if args.coord == "ali":
                start = hit["ali_from"]
                end = hit["ali_to"]
            else:
                start = hit["env_from"]
                end = hit["env_to"]

            attributes = {
                "ID": f"hmmer_hit_{hit_id}",
                "Name": hit["query"],
                "Target": hit["query"],
                "hmm_from": hit["hmm_from"],
                "hmm_to": hit["hmm_to"],
                "ali_from": hit["ali_from"],
                "ali_to": hit["ali_to"],
                "env_from": hit["env_from"],
                "env_to": hit["env_to"],
                "full_evalue": hit["full_evalue"],
                "i_evalue": hit["i_evalue"],
                "domain_score": hit["domain_score"],
                "acc": hit["acc"],
                "description": hit["description"],
            }

            attr_string = ";".join(
                f"{key}={gff_escape(value)}" for key, value in attributes.items()
            )

            gff_line = [
                hit["target"],          # seqid
                "HMMER",                # source
                "protein_domain",       # type
                start,                  # start
                end,                    # end
                hit["domain_score"],    # score
                ".",                    # strand
                ".",                    # phase
                attr_string             # attributes
            ]

            out.write("\t".join(gff_line) + "\n")
            hit_id += 1


if __name__ == "__main__":
    main()