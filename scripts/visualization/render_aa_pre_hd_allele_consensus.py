#!/usr/bin/env python3
"""Build and display pre-homeodomain consensus sequences for defined A-alpha alleles."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import subprocess

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


DEFAULT_PRE_HD_FASTA = Path("data/hd_annotation/fasta/selected_constructs.mat_Aa_pred.fasta")
DEFAULT_ALLELE_DIR = Path("data/embeddings/analysis/full_context_pre_homeodomain/alleles/hdbscan_native")
DEFAULT_OUTPUT = Path("data/hd_annotation/alignments/aa_predicted_catalogue/pre_hd_allele_consensus")
DEFAULT_MAFFT = Path("/dss/dsshome1/04/ra28fib/miniconda3/envs/iqtree/bin/mafft")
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
    "*": "#4A4A4A",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-hd-fasta", type=Path, default=DEFAULT_PRE_HD_FASTA)
    parser.add_argument("--allele-dir", type=Path, default=DEFAULT_ALLELE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mafft", type=Path, default=DEFAULT_MAFFT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--columns-per-block", type=int, default=90)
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


def within_allele_consensus(records: list[SeqRecord]) -> tuple[str, dict[str, float]]:
    sequences = [str(record.seq).upper() for record in records]
    if len({len(seq) for seq in sequences}) != 1:
        raise RuntimeError("Within-allele alignment rows have unequal lengths")

    consensus_chars: list[str] = []
    support: list[float] = []
    occupancy: list[float] = []
    for column in zip(*sequences):
        counts_all = Counter(column)
        gap_fraction = counts_all.get("-", 0) / len(column)
        # Majority-gap columns represent minority insertions and are omitted from
        # the ungapped allele consensus before the second-level alignment.
        if gap_fraction >= 0.5:
            continue
        nongaps = [aa for aa in column if aa != "-"]
        counts = Counter(nongaps)
        aa, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
        consensus_chars.append(aa)
        support.append(count / len(nongaps))
        occupancy.append(len(nongaps) / len(column))

    sequence = "".join(consensus_chars)
    metrics = {
        "member_count": len(records),
        "consensus_length": len(sequence),
        "mean_consensus_support": float(np.mean(support)),
        "minimum_consensus_support": float(np.min(support)),
        "mean_column_occupancy": float(np.mean(occupancy)),
    }
    return sequence, metrics


def across_allele_consensus(sequences: list[str]) -> str:
    chars = []
    for column in zip(*sequences):
        nongaps = [aa for aa in column if aa != "-"]
        if not nongaps:
            chars.append("-")
            continue
        counts = Counter(nongaps)
        aa = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        chars.append(aa)
    return "".join(chars)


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


def render(group: str, aligned_records: list[SeqRecord], summary: pd.DataFrame,
           output_path: Path, columns_per_block: int) -> pd.DataFrame:
    sequences = [str(record.seq).upper() for record in aligned_records]
    alignment_length = len(sequences[0])
    if len({len(seq) for seq in sequences}) != 1:
        raise RuntimeError(f"Unequal second-level alignment lengths for {group}")
    cross_consensus = across_allele_consensus(sequences)

    blocks = math.ceil(alignment_length / columns_per_block)
    cell_w, row_h = 14, 23
    label_width, right_margin = 520, 26
    top, block_header, block_gap = 146, 36, 34
    rows_per_block = len(sequences) + 1
    block_height = block_header + rows_per_block * row_h + block_gap
    width = label_width + columns_per_block * cell_w + right_margin
    height = top + blocks * block_height + 49

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(BOLD_FONT, 26)
    subtitle_font = ImageFont.truetype(REGULAR_FONT, 14)
    label_font = ImageFont.truetype(REGULAR_FONT, 14)
    label_bold = ImageFont.truetype(BOLD_FONT, 14)
    residue_font = ImageFont.truetype(BOLD_FONT, 14)

    draw.text((22, 14), f"{group} pre-homeodomain consensus alignment",
              font=title_font, fill="#17231D")
    draw.text((22, 53),
              "First align all assigned proteins within each allele → call one allele consensus → align allele consensuses",
              font=subtitle_font, fill="#53625A")
    draw.text((22, 80),
              "Across-allele consensus is shown first • conserved residues = dots • substitutions = coloured letters • gaps = dark dashes",
              font=subtitle_font, fill="#53625A")
    absent = " • Aa1 is HD2-only" if group == "AaHD1" else ""
    draw.text((22, 107),
              f"{len(sequences)} defined allele consensuses • {alignment_length} aligned pre-HD columns{absent}",
              font=subtitle_font, fill="#53625A")

    summary_index = summary.set_index("allele")
    deviations = []
    for record, seq in zip(aligned_records, sequences):
        substitutions = sum(a != "-" and c != "-" and a != c for a, c in zip(seq, cross_consensus))
        gaps = sum(a == "-" and c != "-" for a, c in zip(seq, cross_consensus))
        insertions = sum(a != "-" and c == "-" for a, c in zip(seq, cross_consensus))
        deviations.append({
            "group": group,
            "allele": record.id,
            "substitutions_vs_across_allele_consensus": substitutions,
            "gaps_vs_across_allele_consensus": gaps,
            "residues_where_across_allele_consensus_is_gap": insertions,
        })

    for block in range(blocks):
        start = block * columns_per_block
        end = min(alignment_length, start + columns_per_block)
        y0 = top + block * block_height
        x0 = label_width
        draw.text((22, y0 + 5), f"Alignment columns {start + 1}–{end}",
                  font=label_bold, fill="#34423B")
        ruler_y = y0 + 29
        draw.line((x0, ruler_y, x0 + (end - start) * cell_w, ruler_y), fill="#76827B", width=1)
        for local in range(end - start):
            absolute = start + local + 1
            if local == 0 or absolute % 10 == 0 or absolute == end:
                x = x0 + local * cell_w
                draw.line((x, ruler_y - 4, x, ruler_y + 4), fill="#59665F", width=1)
                text = str(absolute)
                draw.text((x - label_font.getlength(text) / 2, ruler_y - 23),
                          text, font=label_font, fill="#59665F")

        rows = [("Across-allele consensus", cross_consensus, True)]
        for record, seq in zip(aligned_records, sequences):
            metrics = summary_index.loc[record.id]
            label = (
                f"{record.id}  n={int(metrics['member_count'])}  "
                f"within-allele support={metrics['mean_consensus_support']:.1%}"
            )
            rows.append((label, seq, False))

        for row_index, (label, seq, top_row) in enumerate(rows):
            y = y0 + block_header + row_index * row_h
            draw.text((22, y + 3), label,
                      font=label_bold if top_row else label_font, fill="#17231D")
            for local, aa in enumerate(seq[start:end]):
                draw_cell(draw, x0 + local * cell_w, y, aa, cross_consensus[start + local],
                          cell_w, row_h, residue_font, top_row)

    draw.text((22, height - 31),
              "Consensus residues are majority calls among occupied within-allele alignment columns; majority-gap insertion columns are omitted before second-level alignment.",
              font=subtitle_font, fill="#53625A")
    image.save(output_path, format="PNG", optimize=True)
    return pd.DataFrame(deviations)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment = pd.read_csv(args.allele_dir / "tables/assignments/allele_assignment.tsv", sep="\t")
    assignment = assignment.loc[assignment['inferred_sublocus'].eq('mat_Aa')]
    pre_hd_records = {record.id: record for record in SeqIO.parse(args.pre_hd_fasta, "fasta")}
    all_summary = []
    all_deviations = []

    for group, hd_type in (("AaHD1", "HD1"), ("AaHD2", "HD2")):
        group_dir = args.output_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        members = assignment.loc[assignment["hd_type"].eq(hd_type)].copy()
        allele_consensus_records = []
        summary_rows = []

        for allele in sorted(members["assigned_allele"].dropna().unique(), key=allele_key):
            allele_members = members.loc[members["assigned_allele"].eq(allele)].copy()
            ids = allele_members["original_protein_id"].tolist()
            missing = sorted(set(ids) - set(pre_hd_records))
            if missing:
                raise RuntimeError(f"Missing {len(missing)} pre-HD sequences for {allele}: {missing[:3]}")

            input_records = [pre_hd_records[protein_id] for protein_id in ids]
            input_path = group_dir / f"{allele}.members.pre_hd.faa"
            aligned_path = group_dir / f"{allele}.members.pre_hd.mafft.faa"
            log_path = group_dir / f"{allele}.members.pre_hd.mafft.log"
            SeqIO.write(input_records, input_path, "fasta")
            run_mafft(args.mafft, args.threads, input_path, aligned_path, log_path)
            aligned = list(SeqIO.parse(aligned_path, "fasta"))
            sequence, metrics = within_allele_consensus(aligned)
            allele_consensus_records.append(SeqRecord(Seq(sequence), id=allele, description=""))
            summary_rows.append({"group": group, "hd_type": hd_type, "allele": allele, **metrics})

        summary = pd.DataFrame(summary_rows)
        unaligned_consensus_path = group_dir / f"{group}.pre_hd.allele_consensus.faa"
        aligned_consensus_path = group_dir / f"{group}.pre_hd.allele_consensus.mafft.faa"
        aligned_log = group_dir / f"{group}.pre_hd.allele_consensus.mafft.log"
        png_path = args.output_dir / f"{group}.pre_hd.allele_consensus.png"
        SeqIO.write(allele_consensus_records, unaligned_consensus_path, "fasta")
        run_mafft(args.mafft, args.threads, unaligned_consensus_path, aligned_consensus_path, aligned_log)
        aligned_consensuses = list(SeqIO.parse(aligned_consensus_path, "fasta"))
        deviations = render(group, aligned_consensuses, summary, png_path, args.columns_per_block)
        all_summary.append(summary)
        all_deviations.append(deviations)
        print(png_path)
        print(aligned_consensus_path)

    summary = pd.concat(all_summary, ignore_index=True)
    deviations = pd.concat(all_deviations, ignore_index=True)
    merged = summary.merge(deviations, on=["group", "allele"], how="left")
    summary_path = args.output_dir / "pre_hd_allele_consensus_summary.tsv"
    merged.to_csv(summary_path, sep="\t", index=False)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
