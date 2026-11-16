#!/usr/bin/env python3
"""Align balanced samples of defined A-alpha pre-HD proteins per allele."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path
import re
import subprocess

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


DEFAULT_PRE_HD_FASTA = Path("data/hd_annotation/fasta/selected_constructs.mat_Aa_pred.fasta")
DEFAULT_ALLELE_DIR = Path("data/embeddings/analysis/full_context_pre_homeodomain/alleles/hdbscan_native")
DEFAULT_OUTPUT = Path("data/hd_annotation/alignments/aa_predicted_catalogue/pre_hd_all_grouped")
DEFAULT_MAFFT = Path("/dss/dsshome1/04/ra28fib/miniconda3/envs/iqtree/bin/mafft")
REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

AA_COLORS = {
    **{aa: "#80A0F0" for aa in "AILMFWV"},
    **{aa: "#F01505" for aa in "KR"},
    **{aa: "#15C015" for aa in "NQST"},
    **{aa: "#C048C0" for aa in "DE"},
    "C": "#F08080", "G": "#F09048", "P": "#C0C000",
    **{aa: "#15A4A4" for aa in "HY"},
    "X": "#B8B8B8", "B": "#B8B8B8", "Z": "#B8B8B8",
    "J": "#B8B8B8", "U": "#B8B8B8", "O": "#B8B8B8", "*": "#4A4A4A",
}

GROUP_COLORS = [
    ("#DDEFE5", "#1C7D45"),
    ("#E2EEF5", "#367EAE"),
    ("#F6E8D9", "#C06A24"),
    ("#EEE6F5", "#805BA4"),
    ("#F4E5E7", "#A9485A"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-hd-fasta", type=Path, default=DEFAULT_PRE_HD_FASTA)
    parser.add_argument("--allele-dir", type=Path, default=DEFAULT_ALLELE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mafft", type=Path, default=DEFAULT_MAFFT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def allele_key(value: str) -> tuple[int, int, str]:
    known = re.fullmatch(r"Aa(\d+)", value)
    if known:
        return (0, int(known.group(1)), value)
    novel = re.search(r"(\d+)$", value)
    return (1, int(novel.group(1)) if novel else 10**9, value)


def run_mafft(mafft: Path, threads: int, input_path: Path, output_path: Path, log_path: Path) -> None:
    command = [
        str(mafft), "--thread", str(threads), "--threadit", "0", "--inputorder",
        "--amino", "--localpair", "--maxiterate", "1000", str(input_path),
    ]
    with output_path.open("w") as output, log_path.open("w") as log:
        result = subprocess.run(command, stdout=output, stderr=log, text=True)
    if result.returncode:
        raise RuntimeError(f"MAFFT failed for {input_path}; see {log_path}")


def global_consensus(sequences: list[str]) -> str:
    result = []
    for column in zip(*sequences):
        nongaps = [aa for aa in column if aa != "-"]
        if not nongaps:
            result.append("-")
            continue
        counts = Counter(nongaps)
        result.append(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0])
    return "".join(result)


def balance_alleles(rows: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Downsample every represented allele to the smallest support per HD type.

    Hash-ranked pseudo-random selection is reproducible and independent of TSV
    order. Missing HD families (Aa1 HD1) are not invented or counted as zero.
    """
    if rows.empty:
        raise ValueError('No assigned Aα proteins to balance')
    if rows['original_protein_id'].duplicated().any():
        raise ValueError('Duplicate protein IDs in MSA assignment rows')
    sizes = rows.groupby('assigned_allele').size()
    target = int(sizes.min())
    audit = rows.copy()
    audit['available_proteins_in_allele'] = audit['assigned_allele'].map(sizes)
    audit['target_per_allele'] = target
    audit['selection_seed'] = seed
    audit['selection_key'] = audit['original_protein_id'].map(
        lambda protein: hashlib.sha256(f'{seed}\0{protein}'.encode()).hexdigest())
    audit = audit.sort_values(['assigned_allele', 'selection_key', 'original_protein_id'])
    audit['selection_rank'] = audit.groupby('assigned_allele').cumcount() + 1
    audit['selected_for_msa'] = audit['selection_rank'].le(target)
    selected = audit.loc[audit['selected_for_msa'], rows.columns].copy()
    return selected, audit


def draw_cell(draw: ImageDraw.ImageDraw, x: int, y: int, aa: str, consensus_aa: str,
              cell_w: int, row_h: int, font: ImageFont.FreeTypeFont, top_row: bool) -> None:
    if top_row:
        if aa == "-":
            fill, text, ink = "#49534E", "–", "white"
        else:
            fill, text, ink = AA_COLORS.get(aa, "#B8B8B8"), aa, "#101714"
    elif aa == "-":
        fill, text, ink = "#49534E", "–", "white"
    elif aa == consensus_aa:
        fill, text, ink = "#F4F7F5", "·", "#9CA7A1"
    else:
        fill, text, ink = AA_COLORS.get(aa, "#B8B8B8"), aa, "#101714"
    draw.rectangle((x, y, x + cell_w - 1, y + row_h - 1), fill=fill)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x + (cell_w - tw) / 2, y + (row_h - th) / 2 - 1), text, font=font, fill=ink)


def render(group: str, ordered: pd.DataFrame, aligned_by_id: dict[str, SeqRecord],
           output_path: Path) -> pd.DataFrame:
    sequences = [str(aligned_by_id[protein_id].seq).upper() for protein_id in ordered["original_protein_id"]]
    alignment_length = len(sequences[0])
    if len({len(seq) for seq in sequences}) != 1:
        raise RuntimeError(f"Unequal aligned lengths for {group}")
    consensus = global_consensus(sequences)

    cell_w, row_h = 10, 15
    allele_width, label_width, right_margin = 130, 630, 24
    x0 = allele_width + label_width
    top, bottom = 150, 42
    consensus_gap = 10
    width = x0 + alignment_length * cell_w + right_margin
    height = top + row_h + consensus_gap + len(ordered) * row_h + bottom

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(BOLD_FONT, 26)
    subtitle_font = ImageFont.truetype(REGULAR_FONT, 14)
    label_font = ImageFont.truetype(REGULAR_FONT, 11)
    group_font = ImageFont.truetype(BOLD_FONT, 14)
    residue_font = ImageFont.truetype(BOLD_FONT, 11)

    draw.text((22, 14), f"{group}: allele-balanced pre-homeodomain alignment",
              font=title_font, fill="#17231D")
    draw.text((22, 53),
              "Equal-size samples per allele aligned jointly; cap = least-supported allele within this HD type",
              font=subtitle_font, fill="#53625A")
    draw.text((22, 80),
              "Balanced consensus first • conserved residues = dots • substitutions = coloured letters • gaps = dark dashes",
              font=subtitle_font, fill="#53625A")
    absent = " • Aa1 is HD2-only" if group == "AaHD1" else ""
    draw.text((22, 107),
              f"n={len(ordered)} proteins • {ordered['assigned_allele'].nunique()} alleles • n={int(ordered.groupby('assigned_allele').size().min())} per allele • {alignment_length} columns{absent}",
              font=subtitle_font, fill="#53625A")

    ruler_y = top - 10
    draw.line((x0, ruler_y, x0 + alignment_length * cell_w, ruler_y), fill="#68746D", width=1)
    for column in range(alignment_length):
        absolute = column + 1
        if column == 0 or absolute % 10 == 0 or absolute == alignment_length:
            x = x0 + column * cell_w
            draw.line((x, ruler_y - 4, x, ruler_y + 4), fill="#4E5B54", width=1)
            text = str(absolute)
            draw.text((x - subtitle_font.getlength(text) / 2, ruler_y - 24),
                      text, font=subtitle_font, fill="#4E5B54")

    consensus_y = top
    draw.text((22, consensus_y + 1), "Balanced consensus", font=group_font, fill="#17231D")
    for column, aa in enumerate(consensus):
        draw_cell(draw, x0 + column * cell_w, consensus_y, aa, aa,
                  cell_w, row_h, residue_font, True)

    row_top = top + row_h + consensus_gap
    audit_rows = []
    alleles = sorted(ordered["assigned_allele"].unique(), key=allele_key)
    for allele_index, allele in enumerate(alleles):
        indices = ordered.index[ordered["assigned_allele"].eq(allele)].tolist()
        first_pos = ordered.index.get_loc(indices[0])
        last_pos = ordered.index.get_loc(indices[-1])
        y_start = row_top + first_pos * row_h
        y_end = row_top + (last_pos + 1) * row_h
        pale, accent = GROUP_COLORS[allele_index % len(GROUP_COLORS)]
        draw.rectangle((8, y_start, allele_width - 8, y_end - 1), fill=pale, outline=accent, width=2)
        label = f"{allele}\nn={len(indices)}"
        bbox = draw.multiline_textbbox((0, 0), label, font=group_font, spacing=3, align="center")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.multiline_text((allele_width / 2 - tw / 2, (y_start + y_end) / 2 - th / 2),
                            label, font=group_font, fill=accent, spacing=3, align="center")
        draw.line((allele_width, y_start, width - right_margin, y_start), fill=accent, width=2)
        draw.line((allele_width, y_end, width - right_margin, y_end), fill=accent, width=2)

    for row_position, row in enumerate(ordered.itertuples(index=False)):
        y = row_top + row_position * row_h
        seq = sequences[row_position]
        label = f"{row.sample} | {row.strain_token} | {row.cluster_label}"
        draw.text((allele_width + 10, y + 1), label, font=label_font, fill="#17231D")
        substitutions = 0
        gaps = 0
        for column, aa in enumerate(seq):
            draw_cell(draw, x0 + column * cell_w, y, aa, consensus[column],
                      cell_w, row_h, residue_font, False)
            substitutions += int(aa != "-" and consensus[column] != "-" and aa != consensus[column])
            gaps += int(aa == "-" and consensus[column] != "-")
        audit_rows.append({
            "group": group,
            "allele": row.assigned_allele,
            "protein_id": row.original_protein_id,
            "sample": row.sample,
            "strain_token": row.strain_token,
            "cluster_label": row.cluster_label,
            "alignment_row": row_position + 1,
            "substitutions_vs_global_consensus": substitutions,
            "gaps_vs_global_consensus": gaps,
        })

    draw.text((22, height - 28),
              "Colored allele blocks and horizontal separators mark the exact start and end of every allele group.",
              font=subtitle_font, fill="#53625A")
    image.save(output_path, format="PNG", optimize=True)
    return pd.DataFrame(audit_rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment = pd.read_csv(args.allele_dir / "tables/assignments/allele_assignment.tsv", sep="\t")
    assignment = assignment.loc[assignment['inferred_sublocus'].eq('mat_Aa')]
    pre_hd = {record.id: record for record in SeqIO.parse(args.pre_hd_fasta, "fasta")}
    audits = []
    selections = []

    for group, hd_type in (("AaHD1", "HD1"), ("AaHD2", "HD2")):
        selected = assignment.loc[
            assignment["hd_type"].eq(hd_type) & assignment["assigned_allele"].notna()
        ].copy()
        selected, selection = balance_alleles(selected, args.seed)
        selection.insert(0, 'group', group)
        selections.append(selection)
        selected["allele_sort"] = selected["assigned_allele"].map(allele_key)
        selected = selected.sort_values(
            ["allele_sort", "sample", "strain_token", "original_protein_id"], kind="stable"
        ).drop(columns="allele_sort").reset_index(drop=True)
        missing = sorted(set(selected["original_protein_id"]) - set(pre_hd))
        if missing:
            raise RuntimeError(f"Missing {len(missing)} pre-HD records for {group}: {missing[:3]}")

        input_path = args.output_dir / f"{group}.pre_hd.grouped.input.faa"
        alignment_path = args.output_dir / f"{group}.pre_hd.grouped.mafft.faa"
        log_path = args.output_dir / f"{group}.pre_hd.grouped.mafft.log"
        png_path = args.output_dir / f"{group}.pre_hd.balanced_grouped.png"
        SeqIO.write([pre_hd[protein_id] for protein_id in selected["original_protein_id"]], input_path, "fasta")
        run_mafft(args.mafft, args.threads, input_path, alignment_path, log_path)
        aligned_by_id = {record.id: record for record in SeqIO.parse(alignment_path, "fasta")}
        audits.append(render(group, selected, aligned_by_id, png_path))
        print(png_path)
        print(alignment_path)

    audit_path = args.output_dir / "row_order_and_deviations.tsv"
    pd.concat(audits, ignore_index=True).to_csv(audit_path, sep="\t", index=False)
    pd.concat(selections, ignore_index=True).to_csv(
        args.output_dir / 'balanced_selection.tsv', sep='\t', index=False)
    print(audit_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
