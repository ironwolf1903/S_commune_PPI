"""Bootstrap proteins.tsv from exact PeSTo/PDB/annotation matches; no interaction claims."""
import argparse
import csv
import os
from pathlib import Path
import re

from ..core.common import read_tsv, write_tsv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pesto",
        default="data/structure_annotation/pesto/tables/all/pesto_all_residues.tsv",
    )
    parser.add_argument("--annotations", default="data/hd_annotation/summary/homeodomain_predictions.tsv")
    parser.add_argument(
        "--pdb-dir", default="data/structure_annotation/dssp/structures"
    )
    parser.add_argument("--output", default="configs/docking/hdockking/input_tables/proteins.tsv")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError(f"Refusing to overwrite curated metadata: {out}")
    annotations = {}
    for row in read_tsv(args.annotations):
        pid = row["protein_id"]
        if pid in annotations:
            raise ValueError(f"Duplicate annotation for {pid}")
        annotations[pid] = row
    keys = sorted({(r["structure_id"], r["chain_id"]) for r in read_tsv(args.pesto)})
    rows = []
    for pid, chain in keys:
        annotation = annotations[pid]
        match = re.match(r"^(A[ab])(\d+)_", pid)
        if not match:
            raise ValueError(f"Cannot infer initial sublocus/allele; curate manually: {pid}")
        pdb = Path(args.pdb_dir).resolve() / (pid + ".pdb")
        if not pdb.is_file():
            raise ValueError(f"Missing PDB: {pdb}")
        rows.append({"protein_id": pid, "structure_id": pid, "pdb_path": os.path.relpath(pdb, out.parent),
                     "chain_id": chain, "hd_start": annotation["selected_hd_start"], "hd_type": annotation["normalized_hd_type"],
                     "allele": match.group(0).rstrip("_"), "sublocus": match.group(1), "sequence_offset": 0,
                     "metadata_source": "exact_project_annotation_and_header_allele", "original_header": annotation["original_header"]})
    write_tsv(out, rows)
    print(f"Wrote {len(rows)} proteins to {out}; review metadata and add explicit interaction evidence separately.")


if __name__ == "__main__":
    main()
