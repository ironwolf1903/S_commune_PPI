"""Plot reference-mapped Aα pre-homeodomain contacts from an Arpeggio report."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmfold2.common import load_manifest
from esmfold2.prediction.predict import run_root


Y_GENES = ("Y4", "Y5")
Z_GENES = ("Z4", "Z5")
ANY_CONTACT = "Any typed contact"
TYPE_COLORS = {
    "Ionic": "#C44426",
    "Hydrogen bond": "#235FB4",
    "Aromatic": "#7D3597",
    "Hydrophobic": "#348067",
    "van der Waals": "#626C78",
}
Z_COLORS = {
    frozenset(("Y4",)): ("Y4 only", "#99CFFF"),
    frozenset(Y_GENES): ("Both Y partners", "#F5CC6F"),
    frozenset(("Y5",)): ("Y5 only", "#DEB7EC"),
}


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def reference_sequences(manifest):
    sequences = {}
    for target in manifest["targets"]:
        for chain in target["chains"]:
            variant = manifest["panel_variants"][chain["target_key"]]
            gene = variant["gene"]
            if gene in (*Y_GENES, *Z_GENES) and chain["protein_id"] == variant["anchor"]:
                sequence = chain["sequence"][:variant["pre_hd_length"]]
                previous = sequences.setdefault(gene, sequence)
                if not sequence or sequence != previous:
                    raise ValueError(f"Inconsistent reference pre-HD sequence for {gene}")
    missing = set((*Y_GENES, *Z_GENES)) - sequences.keys()
    if missing:
        raise ValueError(f"Missing reference pre-HD sequences: {', '.join(sorted(missing))}")
    return sequences


def select_contacts(tables, sequences, min_support):
    model_counts = Counter(
        tuple(sorted((row["gene_A"], row["gene_B"])))
        for row in read_tsv(tables / "variant_pairs.tsv")
        if row["status"] == "complete"
    )
    frequencies = defaultdict(dict)
    for row in read_tsv(tables / "aligned_contact_frequencies.tsv"):
        a, b = row["gene_A"], row["gene_B"]
        a_pos, b_pos = int(row["reference_position_A"]), int(row["reference_position_B"])
        if a in Z_GENES:
            a, b, a_pos, b_pos = b, a, b_pos, a_pos
        if a in Y_GENES and b in Z_GENES:
            frequencies[a, b, a_pos, b_pos][row["contact_type"]] = row

    selected = defaultdict(list)
    for (y, z, y_pos, z_pos), types in sorted(frequencies.items()):
        union = types[ANY_CONTACT]
        frequency = float(union["frequency"])
        if frequency < min_support:
            continue
        if not (1 <= y_pos <= len(sequences[y]) and 1 <= z_pos <= len(sequences[z])):
            raise ValueError(f"Contact outside reference pre-HD sequence: {y}{y_pos}, {z}{z_pos}")
        eligible = int(union["eligible_models"])
        total = model_counts[y, z]
        if not 0 < int(union["contacting_models"]) <= eligible <= total:
            raise ValueError(f"Inconsistent support counts for {y}{y_pos}, {z}{z_pos}")
        type_counts = {
            name: int(types[name]["contacting_models"]) if name in types else 0
            for name in TYPE_COLORS
        }
        display_type = max(type_counts, key=type_counts.get)
        if not type_counts[display_type]:
            raise ValueError(f"No contact type recorded for {y}{y_pos}, {z}{z_pos}")
        selected[y, z].append({
            "Y_gene": y, "Z_gene": z,
            "Y_position": y_pos, "Z_position": z_pos,
            "Y_residue": sequences[y][y_pos - 1], "Z_residue": sequences[z][z_pos - 1],
            "contacting_models": int(union["contacting_models"]),
            "eligible_models": eligible, "analyzed_pair_models": total,
            "fractional_support": frequency, "display_type": display_type,
            **type_counts,
        })
    return selected, model_counts


def edge_width(frequency):
    return 2.8 * frequency


def draw_tracks(z, sequences, selected, model_counts, min_support, confidence):
    max_length = max(map(len, sequences.values()))
    rows = {"Y4": 2.0, z: 0.0, "Y5": -2.0}
    starts = {gene: (max_length - len(sequences[gene])) / 2 for gene in rows}
    fig, ax = plt.subplots(figsize=(17.5, 6.15))
    fig.subplots_adjust(left=0.025, right=0.98, top=0.85, bottom=0.19)
    fig.text(0.04, 0.94, f"{z} pre-homeodomain contacts with Y4 and Y5",
             size=21, weight="bold", color="#1B2533")
    fig.text(0.04, 0.885,
             "Residue numbers follow the reference proteins. Colored Z residues show partner usage among the displayed contacts.",
             size=10.5, color="#425064")
    height = 0.22

    z_partners = defaultdict(set)
    for y in Y_GENES:
        contacts = selected[y, z]
        direction = 1 if rows[y] > 0 else -1
        segments, colors, widths = [], [], []
        for contact in sorted(contacts, key=lambda edge: edge["fractional_support"]):
            y_pos, z_pos = contact["Y_position"], contact["Z_position"]
            z_partners[z_pos].add(y)
            segments.append(((starts[y] + y_pos, rows[y] - direction * height),
                             (starts[z] + z_pos, direction * height)))
            colors.append(TYPE_COLORS[contact["display_type"]])
            widths.append(edge_width(contact["fractional_support"]))
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=widths,
                                         alpha=0.50, zorder=1))

    for gene, row in rows.items():
        sequence = sequences[gene]
        start = starts[gene]
        ax.add_patch(Rectangle((start + 0.5, row - height), len(sequence), 2 * height,
                               facecolor="#F1F4F7", edgecolor="none", zorder=2))
        for pos, residue in enumerate(sequence, start=1):
            x = start + pos
            if gene == z and z_partners[pos]:
                _, color = Z_COLORS[frozenset(z_partners[pos])]
                ax.add_patch(Rectangle((x - 0.5, row - height), 1, 2 * height,
                                       facecolor=color, edgecolor="none", zorder=3))
            ax.text(x, row, residue, family="monospace", ha="center", va="center",
                    fontsize=8.1, weight="bold", color="#182331", zorder=4)
            if pos == 1 or pos % 10 == 0 or pos == len(sequence) and pos % 10 > 2:
                # Place numbering on the outward side for the two Y tracks.
                sign = 1 if gene == "Y4" else -1
                ax.text(x, row + sign * (height + 0.13), str(pos),
                        ha="center", va="center", fontsize=7.1, color="#526074", zorder=4)
        ax.add_patch(Rectangle((start + 0.5, row - height), len(sequence), 2 * height,
                               facecolor="none", edgecolor="#CCD4DD", linewidth=0.65, zorder=4))
        ax.text(-1.6, row + 0.05, gene, size=14, weight="bold", color="#172536",
                ha="right", va="center")
        detail = f"{len(sequence)} aa"
        if gene in Y_GENES:
            relation = "same allele" if gene[1:] == z[1:] else "different alleles"
            detail = (f"{relation}\nn={model_counts[gene, z]} models\n"
                      f"{len(selected[gene, z])} contacts")
        ax.text(-1.6, row - 0.18, detail, size=8.7, color="#425064",
                ha="right", va="top", linespacing=1.32)

    ax.set(xlim=(-14.7, max_length + 1), ylim=(-2.88, 2.52))
    ax.axis("off")

    type_keys = [Line2D([0], [0], color=color, lw=2.5, alpha=0.65, label=name)
                 for name, color in TYPE_COLORS.items()]
    type_legend = fig.legend(handles=type_keys, title="Most frequent contact type",
                             loc="lower left", bbox_to_anchor=(0.035, 0.062),
                             frameon=False, ncol=len(type_keys), fontsize=9)
    type_legend.get_title().set_weight("bold")

    site_keys = [Patch(facecolor=color, edgecolor="#CCD4DD", label=label)
                 for label, color in Z_COLORS.values()]
    site_legend = fig.legend(handles=site_keys, title=f"{z} residue usage",
                             loc="lower center", bbox_to_anchor=(0.57, 0.062),
                             frameon=False, ncol=len(site_keys), fontsize=9)
    site_legend.get_title().set_weight("bold")

    support_keys = [Line2D([0], [0], color="#4B5563", lw=edge_width(level),
                           label=f"{level:.0%}") for level in (min_support, 1.0)]
    support_legend = fig.legend(handles=support_keys, title="Eligible-model support",
                                loc="lower right", bbox_to_anchor=(0.965, 0.062),
                                frameon=False, ncol=2, fontsize=9)
    support_legend.get_title().set_weight("bold")

    fig.text(0.04, 0.033, (
        f"Shown at ≥{min_support:.0%} support. An eligible model contains both mapped residues. "
        f"Arpeggio contacts require pLDDT ≥{confidence['min_plddt']:g} on both residues "
        f"and PAE ≤{confidence['max_directional_pae_A']:g} Å in both directions."
    ), size=9, color="#425064")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Aα literature-test manifest")
    parser.add_argument("--min-support", type=float, default=0.8,
                        help="Minimum fraction of eligible models with any confident typed contact")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the Arpeggio plots/z_centered directory")
    args = parser.parse_args()
    if not 0 < args.min_support <= 1:
        parser.error("--min-support must be in (0, 1]")

    manifest = load_manifest(args.manifest, verify_code=False)
    report = run_root(manifest) / "contacts" / "arpeggio"
    confidence = json.loads((report / "summary.json").read_text())
    sequences = reference_sequences(manifest)
    selected, model_counts = select_contacts(report / "tables", sequences, args.min_support)
    missing_pairs = [(y, z) for z in Z_GENES for y in Y_GENES if not model_counts[y, z]]
    if missing_pairs:
        raise ValueError(f"Missing completed Arpeggio analyses for {missing_pairs}")

    output = args.output_dir or report / "plots" / "z_centered"
    output.mkdir(parents=True, exist_ok=True)
    for z in Z_GENES:
        fig = draw_tracks(z, sequences, selected, model_counts, args.min_support, confidence)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{z}_pre_hd_contacts.{ext}", dpi=260, facecolor="white")
        plt.close(fig)
        counts = ", ".join(f"{y} {len(selected[y, z])} contacts across "
                           f"{model_counts[y, z]} models" for y in Y_GENES)
        print(f"{z}: {counts}")

    fields = ("Y_gene", "Z_gene", "Y_position", "Z_position", "Y_residue", "Z_residue",
              "contacting_models", "eligible_models", "analyzed_pair_models",
              "fractional_support", "display_type", *TYPE_COLORS)
    with (output / "plotted_contacts.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(edge for z in Z_GENES for y in Y_GENES for edge in selected[y, z])
    print(f"Saved figures and plotted contact counts to {output}")


if __name__ == "__main__":
    main()
