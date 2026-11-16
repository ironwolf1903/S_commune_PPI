#!/usr/bin/env python3
"""Align the renamed predicted A-alpha HD proteins and render AliView-style PNGs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

from Bio import SeqIO
from PIL import Image, ImageDraw, ImageFont
import numpy as np


DEFAULT_INPUT = Path(
    "data/sequences/predicted/Schizophyllum_commune/matAa/mat_Aa.renamed.faa"
)
DEFAULT_OUTPUT = Path("data/hd_annotation/alignments/aa_predicted_catalogue")
DEFAULT_MAFFT = Path("/dss/dsshome1/04/ra28fib/miniconda3/envs/iqtree/bin/mafft")

REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# A Clustal-style physicochemical palette, rendered in the familiar
# residue-coloured alignment-viewer idiom.
AA_COLORS = {
    **{aa: "#80A0F0" for aa in "AILMFWV"},  # hydrophobic
    **{aa: "#F01505" for aa in "KR"},       # basic
    **{aa: "#15C015" for aa in "NQST"},     # polar
    **{aa: "#C048C0" for aa in "DE"},       # acidic
    "C": "#F08080",
    "G": "#F09048",
    "P": "#C0C000",
    **{aa: "#15A4A4" for aa in "HY"},
    "-": "#F3F4F3",
    "X": "#B8B8B8",
    "B": "#B8B8B8",
    "Z": "#B8B8B8",
    "J": "#B8B8B8",
    "U": "#B8B8B8",
    "O": "#B8B8B8",
    "*": "#4A4A4A",
}

LEGEND = [
    ("AILMFWV", "hydrophobic", "#80A0F0"),
    ("KR", "basic", "#F01505"),
    ("NQST", "polar", "#15C015"),
    ("DE", "acidic", "#C048C0"),
    ("C", "cysteine", "#F08080"),
    ("G", "glycine", "#F09048"),
    ("P", "proline", "#C0C000"),
    ("HY", "aromatic/basic", "#15A4A4"),
    ("–", "gap", "#F3F4F3"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mafft", type=Path, default=DEFAULT_MAFFT)
    parser.add_argument("--threads", type=int, default=12)
    return parser.parse_args()


def split_catalogue(input_fasta: Path, output_dir: Path) -> dict[str, Path]:
    groups = {"AaHD1": [], "AaHD2": []}
    for record in SeqIO.parse(input_fasta, "fasta"):
        if re.search(r"_HD1(?:-\d+)?_", record.id):
            groups["AaHD1"].append(record)
        elif re.search(r"_HD2(?:-\d+)?_", record.id):
            groups["AaHD2"].append(record)
        else:
            raise RuntimeError(f"Cannot infer HD class from FASTA identifier: {record.id}")

    expected = {"AaHD1": 128, "AaHD2": 161}
    paths = {}
    for group, records in groups.items():
        if len(records) != expected[group]:
            raise RuntimeError(
                f"Expected {expected[group]} {group} records, found {len(records)}"
            )
        path = output_dir / f"{group}.input.faa"
        SeqIO.write(records, path, "fasta")
        paths[group] = path
    return paths


def run_mafft(mafft: Path, threads: int, input_path: Path, output_path: Path, log_path: Path) -> list[str]:
    command = [
        str(mafft),
        "--thread", str(threads),
        "--threadit", "0",
        "--inputorder",
        "--amino",
        "--localpair",
        "--maxiterate", "1000",
        str(input_path),
    ]
    with output_path.open("w") as aligned, log_path.open("w") as log:
        completed = subprocess.run(command, stdout=aligned, stderr=log, text=True)
    if completed.returncode:
        raise RuntimeError(f"MAFFT failed for {input_path}; see {log_path}")
    return command


def consensus(sequences: list[str]) -> str:
    result = []
    for column in zip(*sequences):
        counts = Counter(aa for aa in column if aa != "-")
        if not counts:
            result.append("-")
            continue
        aa, count = counts.most_common(1)[0]
        occupied = sum(counts.values())
        result.append(aa.upper() if count / occupied >= 0.5 else aa.lower())
    return "".join(result)


def rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def draw_alignment(group: str, alignment_path: Path, output_path: Path) -> dict[str, int | str]:
    records = list(SeqIO.parse(alignment_path, "fasta"))
    if not records:
        raise RuntimeError(f"No sequences in {alignment_path}")
    sequences = [str(record.seq).upper() for record in records]
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1:
        raise RuntimeError(f"Alignment contains unequal row lengths: {sorted(lengths)}")
    aln_len = lengths.pop()
    sequence_count = len(records)

    font = ImageFont.truetype(REGULAR_FONT, 11)
    small_font = ImageFont.truetype(REGULAR_FONT, 12)
    small_bold = ImageFont.truetype(BOLD_FONT, 12)
    title_font = ImageFont.truetype(BOLD_FONT, 24)
    subtitle_font = ImageFont.truetype(REGULAR_FONT, 15)
    label_font = ImageFont.truetype(REGULAR_FONT, 11)
    consensus_font = ImageFont.truetype(BOLD_FONT, 11)

    cell_w = 8
    row_h = 15
    label_pad = 18
    label_width = max(470, int(max(label_font.getlength(record.id) for record in records)) + 24)
    top = 132
    consensus_gap = 8
    bottom = 62
    alignment_width = aln_len * cell_w
    canvas_width = label_width + alignment_width + 24
    canvas_height = top + sequence_count * row_h + consensus_gap + row_h + bottom

    image = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((18, 12), f"{group} predicted-protein multiple sequence alignment",
              font=title_font, fill="#17231D")
    draw.text((18, 47),
              f"MAFFT L-INS-i • {sequence_count} full-length proteins • {aln_len} alignment columns • input order retained",
              font=subtitle_font, fill="#53625A")

    # Compact residue-class legend.
    legend_x = 18
    legend_y = 77
    for residues, label, color in LEGEND:
        box_w = 26
        draw.rectangle((legend_x, legend_y, legend_x + box_w, legend_y + 17),
                       fill=color, outline="#AEB8B2")
        draw.text((legend_x + box_w + 5, legend_y + 1), f"{residues} {label}",
                  font=small_font, fill="#39443E")
        legend_x += box_w + 8 + int(small_font.getlength(f"{residues} {label}")) + 18

    # Alignment-column coordinate ruler.
    x0 = label_width
    ruler_y = top - 29
    draw.line((x0, ruler_y + 18, x0 + alignment_width, ruler_y + 18), fill="#68746D", width=1)
    for position in range(1, aln_len + 1):
        if position == 1 or position % 50 == 0 or position == aln_len:
            x = x0 + (position - 1) * cell_w
            draw.line((x, ruler_y + 12, x, ruler_y + 22), fill="#35423B", width=1)
            label = str(position)
            draw.text((x - small_font.getlength(label) / 2, ruler_y - 3), label,
                      font=small_font, fill="#35423B")

    all_rows = sequences + [consensus(sequences)]
    labels = [record.id for record in records] + ["Consensus (uppercase ≥50%)"]
    for row_index, (label, seq) in enumerate(zip(labels, all_rows)):
        is_consensus = row_index == sequence_count
        y = top + row_index * row_h + (consensus_gap if is_consensus else 0)
        if is_consensus:
            draw.line((16, y - 5, canvas_width - 16, y - 5), fill="#53625A", width=1)

        # Build a one-pixel-per-column colour strip and scale it without smoothing.
        strip = np.empty((1, aln_len, 3), dtype=np.uint8)
        for column, aa in enumerate(seq.upper()):
            strip[0, column] = rgb(AA_COLORS.get(aa, "#B8B8B8"))
        row_background = Image.fromarray(strip, mode="RGB").resize(
            (alignment_width, row_h), Image.Resampling.NEAREST
        )
        image.paste(row_background, (x0, y))

        draw.text((label_pad, y + 1), label,
                  font=consensus_font if is_consensus else label_font,
                  fill="#17231D")

        # Render each complete monospaced row once, then stretch its mask to the
        # exact cell grid so every character stays registered to its colour tile.
        natural_width = max(1, int(font.getlength(seq)) + 2)
        text_mask = Image.new("L", (natural_width, row_h), 0)
        mask_draw = ImageDraw.Draw(text_mask)
        mask_draw.text((0, -1), seq, font=font, fill=235)
        text_mask = text_mask.resize((alignment_width, row_h), Image.Resampling.BILINEAR)
        ink = Image.new("RGB", (alignment_width, row_h), "#101714")
        image.paste(ink, (x0, y), text_mask)

    draw.text((18, canvas_height - 34),
              "Colouring is AliView-style physicochemical colouring; lowercase consensus residues occur in <50% of occupied sequences.",
              font=small_font, fill="#53625A")
    image.save(output_path, format="PNG", optimize=True)
    return {
        "group": group,
        "sequence_count": sequence_count,
        "alignment_columns": aln_len,
        "image_width": canvas_width,
        "image_height": canvas_height,
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if not args.mafft.exists():
        raise FileNotFoundError(args.mafft)

    inputs = split_catalogue(args.input, args.output_dir)
    metadata = {
        "source_fasta": str(args.input.resolve()),
        "mafft": str(args.mafft),
        "threads": args.threads,
        "groups": {},
    }
    for group, input_path in inputs.items():
        alignment_path = args.output_dir / f"{group}.mafft.faa"
        log_path = args.output_dir / f"{group}.mafft.log"
        png_path = args.output_dir / f"{group}.aliview.png"
        command = run_mafft(args.mafft, args.threads, input_path, alignment_path, log_path)
        details = draw_alignment(group, alignment_path, png_path)
        metadata["groups"][group] = {
            **details,
            "input_fasta": str(input_path),
            "alignment_fasta": str(alignment_path),
            "png": str(png_path),
            "mafft_log": str(log_path),
            "command": command,
        }
        print(png_path)

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
