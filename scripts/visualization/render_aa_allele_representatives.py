#!/usr/bin/env python3
"""Render one centroid-proximal predicted protein per current A-alpha allele."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


DEFAULT_ALIGNMENT_DIR = Path("data/hd_annotation/alignments/aa_predicted_catalogue")
DEFAULT_ALLELE_DIR = Path(
    "data/embeddings/analysis/full_context_pre_homeodomain/alleles/hdbscan_native"
)
REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

AA_COLORS = {
    **{aa: "#80A0F0" for aa in "AILMFWV"},
    **{aa: "#F01505" for aa in "KR"},
    **{aa: "#15C015" for aa in "NQST"},
    **{aa: "#C048C0" for aa in "DE"},
    "C": "#F08080",
    "G": "#F09048",
    "P": "#C0C000",
    **{aa: "#15A4A4" for aa in "HY"},
    "X": "#B8B8B8",
    "B": "#B8B8B8",
    "Z": "#B8B8B8",
    "J": "#B8B8B8",
    "U": "#B8B8B8",
    "O": "#B8B8B8",
    "*": "#4A4A4A",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path, default=DEFAULT_ALIGNMENT_DIR)
    parser.add_argument("--allele-dir", type=Path, default=DEFAULT_ALLELE_DIR)
    parser.add_argument("--columns-per-block", type=int, default=100)
    return parser.parse_args()


def allele_key(value: str) -> tuple[int, int, str]:
    known = re.fullmatch(r"Aa(\d+)", value)
    if known:
        return (0, int(known.group(1)), value)
    novel = re.search(r"(\d+)$", value)
    return (1, int(novel.group(1)) if novel else 10**9, value)


def consensus(sequences: list[str]) -> str:
    chars = []
    for column in zip(*sequences):
        nongaps = [aa for aa in column if aa != "-"]
        if not nongaps:
            chars.append("-")
            continue
        values, counts = np.unique(nongaps, return_counts=True)
        winner = str(values[np.argmax(counts)])
        chars.append(winner)
    return "".join(chars)


def choose_representatives(
    group: str,
    assignment: pd.DataFrame,
    distances: pd.DataFrame,
    aligned_records: dict[str, SeqRecord],
) -> pd.DataFrame:
    hd_type = "HD1" if group == "AaHD1" else "HD2"
    members = assignment.loc[assignment["hd_type"].eq(hd_type)].copy()
    own = distances.loc[
        distances["hd_type"].eq(hd_type)
        & distances["comparison"].eq("own_leave_one_out")
        & distances["allele"].eq(distances["centroid_allele"])
    ].copy()
    own["distance"] = pd.to_numeric(own["distance"], errors="coerce")

    rows = []
    for allele in sorted(members["assigned_allele"].dropna().unique(), key=allele_key):
        candidates = own.loc[own["allele"].eq(allele)].sort_values(
            ["distance", "protein_id"], kind="stable"
        )
        candidates = candidates.loc[candidates["protein_id"].isin(aligned_records)]
        if candidates.empty:
            fallback = members.loc[
                members["assigned_allele"].eq(allele)
                & members["original_protein_id"].isin(aligned_records)
            ].sort_values("original_protein_id")
            if fallback.empty:
                raise RuntimeError(f"No aligned {group} protein for allele {allele}")
            protein_id = fallback.iloc[0]["original_protein_id"]
            distance = float("nan")
        else:
            protein_id = candidates.iloc[0]["protein_id"]
            distance = float(candidates.iloc[0]["distance"])

        member = members.loc[
            members["assigned_allele"].eq(allele)
            & members["original_protein_id"].eq(protein_id)
        ].iloc[0]
        rows.append(
            {
                "group": group,
                "hd_type": hd_type,
                "allele": allele,
                "protein_id": protein_id,
                "sample": member["sample"],
                "strain_token": member["strain_token"],
                "cluster_label": member["cluster_label"],
                "assignment_type": member["assignment_type"],
                "distance_to_leave_one_out_centroid": distance,
            }
        )
    return pd.DataFrame(rows)


def trim_all_gap_columns(sequences: list[str]) -> tuple[list[str], np.ndarray]:
    matrix = np.asarray([list(seq) for seq in sequences], dtype="U1")
    keep = np.any(matrix != "-", axis=0)
    return ["".join(row[keep]) for row in matrix], np.flatnonzero(keep) + 1


def draw_cell(draw: ImageDraw.ImageDraw, x: int, y: int, aa: str, consensus_aa: str,
              cell_w: int, row_h: int, font: ImageFont.FreeTypeFont, is_consensus: bool) -> None:
    if is_consensus:
        if aa == "-":
            fill, text, ink = "#49534E", "–", "#FFFFFF"
        else:
            fill, text, ink = AA_COLORS.get(aa, "#B8B8B8"), aa, "#101714"
    elif aa == "-":
        fill, text, ink = "#49534E", "–", "#FFFFFF"
    elif aa == consensus_aa:
        fill, text, ink = "#F4F7F5", "·", "#9CA7A1"
    else:
        fill, text, ink = AA_COLORS.get(aa, "#B8B8B8"), aa, "#101714"

    draw.rectangle((x, y, x + cell_w - 1, y + row_h - 1), fill=fill)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x + (cell_w - tw) / 2, y + (row_h - th) / 2 - 1), text, font=font, fill=ink)


def render(
    group: str,
    representatives: pd.DataFrame,
    aligned_records: dict[str, SeqRecord],
    output_path: Path,
    columns_per_block: int,
) -> tuple[list[SeqRecord], pd.DataFrame]:
    raw_sequences = [str(aligned_records[row.protein_id].seq).upper() for row in representatives.itertuples()]
    sequences, original_columns = trim_all_gap_columns(raw_sequences)
    con = consensus(sequences)
    alignment_length = len(con)
    blocks = math.ceil(alignment_length / columns_per_block)

    cell_w = 12
    row_h = 20
    label_width = 570
    right_margin = 26
    top = 146
    block_header = 34
    block_gap = 28
    n_rows = len(sequences) + 1
    block_height = block_header + n_rows * row_h + block_gap
    width = label_width + columns_per_block * cell_w + right_margin
    height = top + blocks * block_height + 48

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(BOLD_FONT, 25)
    subtitle_font = ImageFont.truetype(REGULAR_FONT, 14)
    label_font = ImageFont.truetype(REGULAR_FONT, 13)
    label_bold = ImageFont.truetype(BOLD_FONT, 13)
    residue_font = ImageFont.truetype(BOLD_FONT, 13)

    draw.text((22, 14), f"{group}: one predicted representative per assigned Aα allele",
              font=title_font, fill="#17231D")
    absent = " • Aa1 has no HD1 gene" if group == "AaHD1" else ""
    draw.text(
        (22, 52),
        f"Centroid-proximal representatives from the current pre-HD allele run{absent}",
        font=subtitle_font,
        fill="#53625A",
    )
    draw.text(
        (22, 78),
        "Consensus is shown first • conserved residues = dots • substitutions = coloured letters • gaps = dark dashes",
        font=subtitle_font,
        fill="#53625A",
    )
    draw.text(
        (22, 104),
        f"{len(sequences)} allele representatives • {alignment_length} retained columns after removing representative-only all-gap columns",
        font=subtitle_font,
        fill="#53625A",
    )

    details = []
    for idx, row in enumerate(representatives.itertuples()):
        seq = sequences[idx]
        substitutions = sum(a != "-" and c != "-" and a != c for a, c in zip(seq, con))
        gaps = sum(a == "-" and c != "-" for a, c in zip(seq, con))
        insertions = sum(a != "-" and c == "-" for a, c in zip(seq, con))
        details.append({
            **row._asdict(),
            "substitutions_vs_consensus": substitutions,
            "gaps_vs_consensus": gaps,
            "residues_where_consensus_is_gap": insertions,
            "retained_alignment_columns": alignment_length,
        })

    for block in range(blocks):
        start = block * columns_per_block
        end = min(alignment_length, start + columns_per_block)
        y0 = top + block * block_height
        x0 = label_width

        source_start = int(original_columns[start])
        source_end = int(original_columns[end - 1])
        draw.text((22, y0 + 4),
                  f"Representative alignment columns {start + 1}–{end}  "
                  f"(source MSA columns {source_start}–{source_end})",
                  font=label_bold, fill="#34423B")

        # Ruler at 10-column intervals within each wrapped block.
        ruler_y = y0 + 27
        draw.line((x0, ruler_y, x0 + (end - start) * cell_w, ruler_y), fill="#76827B", width=1)
        for local in range(0, end - start):
            absolute = start + local + 1
            if local == 0 or absolute % 10 == 0 or absolute == end:
                x = x0 + local * cell_w
                draw.line((x, ruler_y - 4, x, ruler_y + 4), fill="#59665F", width=1)
                text = str(absolute)
                draw.text((x - label_font.getlength(text) / 2, ruler_y - 22),
                          text, font=label_font, fill="#59665F")

        rows = [("Consensus", con, True)]
        for idx, row in enumerate(representatives.itertuples()):
            label = f"{row.allele}  |  {row.sample}  |  {row.cluster_label}"
            rows.append((label, sequences[idx], False))

        for row_index, (label, seq, is_consensus) in enumerate(rows):
            y = y0 + block_header + row_index * row_h
            draw.text((22, y + 2), label,
                      font=label_bold if is_consensus else label_font,
                      fill="#17231D")
            for local, aa in enumerate(seq[start:end]):
                draw_cell(
                    draw,
                    x0 + local * cell_w,
                    y,
                    aa,
                    con[start + local],
                    cell_w,
                    row_h,
                    residue_font,
                    is_consensus,
                )

    draw.text(
        (22, height - 31),
        "Representatives minimize distance to their allele's leave-one-out embedding centroid; alignment columns are not raw residue coordinates.",
        font=subtitle_font,
        fill="#53625A",
    )
    image.save(output_path, format="PNG", optimize=True)

    fasta_records = []
    for idx, row in enumerate(representatives.itertuples()):
        fasta_records.append(
            SeqRecord(
                Seq(sequences[idx]),
                id=f"{row.allele}_{group}_representative",
                description=f"protein_id={row.protein_id} sample={row.sample} cluster={row.cluster_label}",
            )
        )
    return fasta_records, pd.DataFrame(details)


def main() -> int:
    args = parse_args()
    assignment_path = args.allele_dir / "tables/assignments/allele_assignment.tsv"
    distances_path = args.allele_dir / "tables/distances/allele_distance_proteins.tsv"
    assignment = pd.read_csv(assignment_path, sep="\t")
    assignment = assignment.loc[assignment['inferred_sublocus'].eq('mat_Aa')]
    distances = pd.read_csv(distances_path, sep="\t")

    combined_details = []
    for group in ("AaHD1", "AaHD2"):
        alignment_path = args.alignment_dir / f"{group}.mafft.faa"
        aligned_records = {record.id: record for record in SeqIO.parse(alignment_path, "fasta")}
        representatives = choose_representatives(group, assignment, distances, aligned_records)
        png_path = args.alignment_dir / f"{group}.allele_representatives.png"
        fasta_path = args.alignment_dir / f"{group}.allele_representatives.aligned.faa"
        records, details = render(
            group, representatives, aligned_records, png_path, args.columns_per_block
        )
        SeqIO.write(records, fasta_path, "fasta")
        combined_details.append(details)
        print(png_path)
        print(fasta_path)

    details_path = args.alignment_dir / "allele_representatives.tsv"
    pd.concat(combined_details, ignore_index=True).to_csv(details_path, sep="\t", index=False)
    print(details_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
