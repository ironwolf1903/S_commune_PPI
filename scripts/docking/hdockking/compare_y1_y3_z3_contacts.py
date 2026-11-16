#!/usr/bin/env python3
"""Compare HADDOCK contact fingerprints for two Y1 proteins and Y3 against Z3."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import gzip
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.stats import fisher_exact

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.docking.common import atomic_text, read_tsv, write_json, write_tsv
from scripts.docking.structure import atoms


DOCKING = REPO / "data" / "docking" / "hdockking"
PAIR_TABLE = DOCKING / "03_analysis" / "tables" / "pair_metrics.tsv"
OUTPUT = DOCKING / "04_interface_comparison" / "y1_y3_vs_z3"
LABEL_ORDER = ["Y1_candidate-Z3", "Y1_reference-Z3", "Y3_reference-Z3"]


def protein_label(protein_id: str) -> str:
    if "_Y1_" in protein_id and "cand_manual" in protein_id:
        return "Y1_candidate"
    if "_Y1_" in protein_id:
        return "Y1_reference"
    if "_Y3_" in protein_id:
        return "Y3_reference"
    raise ValueError(f"Unexpected Y protein: {protein_id}")


def sequence(path: str, chain: str) -> str:
    seen = set()
    values = []
    for atom in atoms(path):
        key = (atom["resid"], atom["icode"])
        if atom["chain"] == chain and key not in seen:
            seen.add(key)
            values.append(atom["aa"])
    if not values:
        raise ValueError(f"No residues for chain {chain}: {path}")
    return "".join(values)


def alignment_map(reference: str, query: str) -> tuple[dict[int, int], dict[str, float]]:
    aligner = PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(reference, query)[0]
    mapping = {}
    matches = 0
    aligned_count = 0
    for (ref_start, ref_end), (query_start, query_end) in zip(
            alignment.aligned[0], alignment.aligned[1]):
        if ref_end - ref_start != query_end - query_start:
            raise ValueError("Unexpected unequal aligned blocks")
        for ref_index, query_index in zip(range(ref_start, ref_end), range(query_start, query_end)):
            mapping[query_index + 1] = ref_index + 1
            aligned_count += 1
            matches += reference[ref_index] == query[query_index]
    return mapping, {
        "aligned_residues": aligned_count,
        "sequence_identity": matches / aligned_count,
        "query_coverage": aligned_count / len(query),
        "reference_coverage": aligned_count / len(reference),
    }


def cosine(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    a = np.asarray([left.get(key, 0.0) for key in keys], dtype=float)
    b = np.asarray([right.get(key, 0.0) for key in keys], dtype=float)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else float("nan")


def weighted_jaccard(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    denominator = sum(max(left.get(key, 0.0), right.get(key, 0.0)) for key in keys)
    return (sum(min(left.get(key, 0.0), right.get(key, 0.0)) for key in keys) /
            denominator if denominator else float("nan"))


def jaccard(left: set, right: set) -> float:
    return len(left & right) / len(left | right) if left or right else float("nan")


def residue_profile(contact_profile: dict[tuple[int, int], float], axis: int) -> dict[int, float]:
    result = defaultdict(float)
    for key, frequency in contact_profile.items():
        result[key[axis]] += frequency
    return dict(result)


def threshold_sets(profile: dict[tuple[int, int], float], threshold: float):
    pairs = {key for key, frequency in profile.items() if frequency >= threshold}
    return pairs, {key[0] for key in pairs}, {key[1] for key in pairs}


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    result = [1.0] * len(p_values)
    previous = 1.0
    for rank, index in reversed(list(enumerate(sorted(range(len(p_values)),
                                                        key=p_values.__getitem__), 1))):
        previous = min(previous, p_values[index] * len(p_values) / rank)
        result[index] = previous
    return result


def matrix(profile: dict[tuple[int, int], float], z_max: int, y_max: int) -> np.ndarray:
    result = np.zeros((z_max, y_max), dtype=float)
    for (z_residue, y_residue), value in profile.items():
        result[z_residue - 1, y_residue - 1] = value
    return result


def main() -> None:
    rows = read_tsv(PAIR_TABLE)
    selected = []
    for row in rows:
        proteins = {row["protein_a"], row["protein_b"]}
        z = [protein for protein in proteins if "_Z3_" in protein]
        y = [protein for protein in proteins if "_Y1_" in protein or "_Y3_" in protein]
        if len(z) == 1 and len(y) == 1:
            selected.append((row, y[0], z[0]))
    if len(selected) != 3:
        raise ValueError(f"Expected exactly three Y1/Y3-Z3 pairs; found {len(selected)}")

    entries = {}
    sequences = {}
    for row, y_protein, z_protein in selected:
        y_side = "a" if row["protein_a"] == y_protein else "b"
        z_side = "a" if row["protein_a"] == z_protein else "b"
        label = protein_label(y_protein) + "-Z3"
        y_path = row[f"pdb_path_{y_side}"]
        sequences[label] = sequence(y_path, row[f"chain_id_{y_side}"])
        entries[label] = {
            "row": row,
            "pair_id": row["pair_id"],
            "y_protein": y_protein,
            "z_protein": z_protein,
            "y_side": y_side,
            "z_side": z_side,
            "z_path": row[f"pdb_path_{z_side}"],
            "z_chain": row[f"chain_id_{z_side}"],
            "models_evaluated": int(row["top_model_count"]),
        }
    if set(entries) != set(LABEL_ORDER):
        raise ValueError(f"Unexpected comparison labels: {sorted(entries)}")

    reference_label = "Y1_reference-Z3"
    reference_sequence = sequences[reference_label]
    alignment_rows = []
    maps = {}
    for label in LABEL_ORDER:
        maps[label], metrics = alignment_map(reference_sequence, sequences[label])
        alignment_rows.append({"complex": label, "sequence_length": len(sequences[label]), **metrics})

    for label, entry in entries.items():
        pair_dir = DOCKING / "02_docking" / entry["pair_id"]
        contacts = read_tsv(pair_dir / "contact_frequencies.tsv")
        canonical = defaultdict(float)
        canonical_counts = defaultdict(int)
        unmapped = 0
        for contact in contacts:
            z_residue = int(contact[f"residue_{entry['z_side']}"])
            y_residue = int(contact[f"residue_{entry['y_side']}"])
            y_reference_residue = maps[label].get(y_residue)
            if y_reference_residue is None:
                unmapped += 1
                continue
            canonical[(z_residue, y_reference_residue)] += float(contact["frequency"])
            canonical_counts[(z_residue, y_reference_residue)] += int(contact["model_count"])
        entry["contacts"] = dict(canonical)
        entry["contact_counts"] = dict(canonical_counts)
        entry["z_profile"] = residue_profile(entry["contacts"], 0)
        entry["y_profile"] = residue_profile(entry["contacts"], 1)
        entry["unmapped_contact_rows"] = unmapped

    summary_rows = []
    for left_label, right_label in combinations(LABEL_ORDER, 2):
        left, right = entries[left_label], entries[right_label]
        base = {
            "complex_left": left_label,
            "complex_right": right_label,
            "left_models": left["models_evaluated"],
            "right_models": right["models_evaluated"],
            "contact_pair_cosine": cosine(left["contacts"], right["contacts"]),
            "contact_pair_weighted_jaccard": weighted_jaccard(left["contacts"], right["contacts"]),
            "z3_profile_cosine": cosine(left["z_profile"], right["z_profile"]),
            "y_aligned_profile_cosine": cosine(left["y_profile"], right["y_profile"]),
        }
        for threshold in (0.2, 0.5):
            left_pairs, left_z, left_y = threshold_sets(left["contacts"], threshold)
            right_pairs, right_z, right_y = threshold_sets(right["contacts"], threshold)
            suffix = str(threshold).replace(".", "p")
            base.update({
                f"contact_pair_jaccard_ge_{suffix}": jaccard(left_pairs, right_pairs),
                f"z3_residue_jaccard_ge_{suffix}": jaccard(left_z, right_z),
                f"y_aligned_residue_jaccard_ge_{suffix}": jaccard(left_y, right_y),
                f"z3_shared_residues_ge_{suffix}": ",".join(map(str, sorted(left_z & right_z))),
                f"y_shared_reference_residues_ge_{suffix}": ",".join(map(str, sorted(left_y & right_y))),
            })
        summary_rows.append(base)

    z_rows = []
    z_residues = sorted(set().union(*(entry["z_profile"] for entry in entries.values())))
    for residue in z_residues:
        z_rows.append({"z3_residue": residue, **{
            label: entries[label]["z_profile"].get(residue, 0.0) for label in LABEL_ORDER}})
    y_rows = []
    for residue in range(1, len(reference_sequence) + 1):
        row = {"y1_reference_coordinate": residue, "y1_reference_amino_acid": reference_sequence[residue - 1]}
        for label in LABEL_ORDER:
            query_positions = [query for query, ref in maps[label].items() if ref == residue]
            row[f"{label}_query_coordinate"] = query_positions[0] if query_positions else ""
            row[f"{label}_amino_acid"] = sequences[label][query_positions[0] - 1] if query_positions else ""
            row[f"{label}_contact_intensity"] = entries[label]["y_profile"].get(residue, 0.0)
        y_rows.append(row)

    contact_rows = []
    all_pairs = sorted(set().union(*(entry["contacts"] for entry in entries.values())))
    for z_residue, y_residue in all_pairs:
        contact_rows.append({
            "z3_residue": z_residue,
            "y1_reference_coordinate": y_residue,
            **{label: entries[label]["contacts"].get((z_residue, y_residue), 0.0)
               for label in LABEL_ORDER},
        })

    y1_labels = ["Y1_candidate-Z3", "Y1_reference-Z3"]
    y3_label = "Y3_reference-Z3"
    y1_models = sum(entries[label]["models_evaluated"] for label in y1_labels)
    y3_models = entries[y3_label]["models_evaluated"]
    pooled_counts = {
        key: sum(entries[label]["contact_counts"].get(key, 0) for label in y1_labels)
        for key in all_pairs
    }
    pooled_y1 = {key: count / y1_models for key, count in pooled_counts.items()}
    differential_rows = []
    p_values = []
    y3_inverse = {reference: query for query, reference in maps[y3_label].items()}
    z_sequence = sequence(entries[y3_label]["z_path"], entries[y3_label]["z_chain"])
    for z_residue, y_residue in all_pairs:
        y1_count = pooled_counts.get((z_residue, y_residue), 0)
        y3_count = entries[y3_label]["contact_counts"].get((z_residue, y_residue), 0)
        y1_frequency = y1_count / y1_models
        y3_frequency = y3_count / y3_models
        odds_ratio, p_value = fisher_exact(
            [[y1_count, y1_models - y1_count], [y3_count, y3_models - y3_count]],
            alternative="two-sided")
        if not np.isfinite(odds_ratio):
            odds_ratio = ((y1_count + 0.5) * (y3_models - y3_count + 0.5) /
                          ((y1_models - y1_count + 0.5) * (y3_count + 0.5)))
        y3_coordinate = y3_inverse.get(y_residue)
        differential_rows.append({
            "z3_residue": z_residue,
            "z3_amino_acid": z_sequence[z_residue - 1],
            "y1_reference_coordinate": y_residue,
            "y1_reference_amino_acid": reference_sequence[y_residue - 1],
            "y3_coordinate": y3_coordinate or "",
            "y3_amino_acid": sequences[y3_label][y3_coordinate - 1] if y3_coordinate else "",
            "y1_candidate_count": entries[y1_labels[0]]["contact_counts"].get(
                (z_residue, y_residue), 0),
            "y1_candidate_models": entries[y1_labels[0]]["models_evaluated"],
            "y1_candidate_frequency": entries[y1_labels[0]]["contacts"].get(
                (z_residue, y_residue), 0.0),
            "y1_reference_count": entries[y1_labels[1]]["contact_counts"].get(
                (z_residue, y_residue), 0),
            "y1_reference_models": entries[y1_labels[1]]["models_evaluated"],
            "y1_reference_frequency": entries[y1_labels[1]]["contacts"].get(
                (z_residue, y_residue), 0.0),
            "y1_pooled_count": y1_count,
            "y1_pooled_models": y1_models,
            "y1_pooled_frequency": y1_frequency,
            "y3_count": y3_count,
            "y3_models": y3_models,
            "y3_frequency": y3_frequency,
            "frequency_difference_y1_minus_y3": y1_frequency - y3_frequency,
            "odds_ratio_y1_vs_y3": odds_ratio,
            "fisher_p_value": p_value,
        })
        p_values.append(p_value)
    adjusted = bh_adjust(p_values)
    for row, q_value in zip(differential_rows, adjusted):
        row["fdr_q_value"] = q_value
    differential_rows.sort(key=lambda row: (-abs(row["frequency_difference_y1_minus_y3"]),
                                             row["fdr_q_value"], row["z3_residue"],
                                             row["y1_reference_coordinate"]))
    y1_enriched = sorted(differential_rows,
                         key=lambda row: row["frequency_difference_y1_minus_y3"], reverse=True)
    y3_enriched = sorted(differential_rows,
                         key=lambda row: row["frequency_difference_y1_minus_y3"])
    top_differential_rows = []
    for direction, values in [("Y1_enriched", y1_enriched[:20]),
                              ("Y3_enriched", y3_enriched[:20])]:
        for rank, row in enumerate(values, 1):
            top_differential_rows.append({"direction": direction, "rank": rank, **row})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_tsv(OUTPUT / "sequence_alignment_summary.tsv", alignment_rows)
    write_tsv(OUTPUT / "interface_similarity.tsv", summary_rows)
    write_tsv(OUTPUT / "z3_contact_profiles.tsv", z_rows)
    write_tsv(OUTPUT / "y_aligned_contact_profiles.tsv", y_rows)
    write_tsv(OUTPUT / "contact_pair_profiles.tsv", contact_rows)
    write_tsv(OUTPUT / "differential_contact_pairs.tsv", differential_rows)
    write_tsv(OUTPUT / "top_differential_contacts.tsv", top_differential_rows)

    pdb_dir = OUTPUT / "pdb"
    pdb_rows = []
    for label in LABEL_ORDER:
        entry = entries[label]
        pair_dir = DOCKING / "02_docking" / entry["pair_id"]
        for source in sorted((pair_dir / "retained_models").glob("model_*.pdb.gz")):
            target = pdb_dir / f"{label.lower().replace('-', '_')}_{source.name[:-3]}"
            with gzip.open(source, "rt") as handle:
                atomic_text(target, handle.read())
            pdb_rows.append({
                "complex": label,
                "pair_id": entry["pair_id"],
                "pdb_path": str(target.resolve()),
                "chain_A": entry["row"]["protein_a"],
                "chain_B": entry["row"]["protein_b"],
            })
    write_tsv(OUTPUT / "pdb_manifest.tsv", pdb_rows)

    colors = {"Y1_candidate-Z3": "#0072B2", "Y1_reference-Z3": "#56B4E9",
              "Y3_reference-Z3": "#D55E00"}
    figure, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for label in LABEL_ORDER:
        z_profile = entries[label]["z_profile"]
        axes[0].plot(sorted(z_profile), [z_profile[x] for x in sorted(z_profile)],
                     marker="o", markersize=2.5, linewidth=1.2, label=label, color=colors[label])
        y_profile = entries[label]["y_profile"]
        axes[1].plot(sorted(y_profile), [y_profile[x] for x in sorted(y_profile)],
                     marker="o", markersize=2.5, linewidth=1.2, label=label, color=colors[label])
    axes[0].set(title="Contacts observed on the common Z3 partner", xlabel="Z3 residue",
                ylabel="Contact intensity")
    axes[1].set(title="Contacts on Y proteins aligned to Y1-reference coordinates",
                xlabel="Y1-reference alignment coordinate", ylabel="Contact intensity")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, ncol=3)
    figure.savefig(OUTPUT / "contact_profile_comparison.png", dpi=220)
    plt.close(figure)

    z_max = max(key[0] for key in all_pairs)
    y_max = max(key[1] for key in all_pairs)
    frequency_matrices = {label: matrix(entries[label]["contacts"], z_max, y_max)
                          for label in LABEL_ORDER}
    pooled_matrix = matrix(pooled_y1, z_max, y_max)
    differential_matrix = pooled_matrix - frequency_matrices[y3_label]
    figure, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    panels = [(LABEL_ORDER[0], frequency_matrices[LABEL_ORDER[0]]),
              (LABEL_ORDER[1], frequency_matrices[LABEL_ORDER[1]]),
              (y3_label, frequency_matrices[y3_label])]
    for axis, (label, values) in zip(axes.flat[:3], panels):
        image = axis.imshow(values, origin="lower", aspect="auto", interpolation="nearest",
                            cmap="viridis", vmin=0, vmax=1,
                            extent=(0.5, y_max + 0.5, 0.5, z_max + 0.5))
        axis.set(title=f"{label} contact frequency", xlabel="Y residue (Y1-reference coordinate)",
                 ylabel="Z3 residue")
    difference_limit = max(0.25, float(np.abs(differential_matrix).max()))
    difference_image = axes[1, 1].imshow(
        differential_matrix, origin="lower", aspect="auto", interpolation="nearest",
        cmap="RdBu_r", vmin=-difference_limit, vmax=difference_limit,
        extent=(0.5, y_max + 0.5, 0.5, z_max + 0.5))
    axes[1, 1].set(title="Pooled Y1 minus Y3 contact frequency",
                   xlabel="Y residue (Y1-reference coordinate)", ylabel="Z3 residue")
    figure.colorbar(image, ax=axes.flat[:3].tolist(), shrink=0.75, label="Contact frequency")
    figure.colorbar(difference_image, ax=axes[1, 1], shrink=0.75,
                    label="Frequency difference (Y1 - Y3)")
    figure.savefig(OUTPUT / "contact_frequency_heatmaps.png", dpi=220)
    plt.close(figure)

    strongly_different = [row for row in differential_rows
                          if abs(row["frequency_difference_y1_minus_y3"]) >= 0.25]
    fdr_contacts = [row for row in differential_rows if row["fdr_q_value"] <= 0.05]

    report = [
        "# HADDOCK Y1/Y3 interaction with Z3",
        "",
        "Contact frequencies were calculated by the existing HADDOCK pipeline across all evaluated top models. "
        "The two Y1 proteins and Y3 were globally aligned to the reference Y1 sequence before comparing "
        "Y-side contacts. Z3 coordinates are directly comparable because the same Z3 structure was used.",
        "",
        "Contact intensity is the sum of contact-pair frequencies involving a residue; it is the mean number "
        "of partner residues contacted per evaluated model and may exceed one.",
        "",
        "## Inputs",
        "",
        "| Complex | Pair ID | Models evaluated | Within-pair contact Jaccard |",
        "|---|---:|---:|---:|",
    ]
    for label in LABEL_ORDER:
        entry = entries[label]
        report.append(f"| {label} | `{entry['pair_id']}` | {entry['models_evaluated']} | "
                      f"{float(entry['row']['contact_jaccard_mean']):.3f} |")
    report.extend(["", "## Cross-complex similarity", "",
                   "| Comparison | Contact-pair cosine | Weighted Jaccard | Z3-profile cosine | Y-profile cosine | Z3 Jaccard (>=20%) | Y Jaccard (>=20%) |",
                   "|---|---:|---:|---:|---:|---:|---:|"])
    for row in summary_rows:
        report.append(
            f"| {row['complex_left']} vs {row['complex_right']} | "
            f"{row['contact_pair_cosine']:.3f} | {row['contact_pair_weighted_jaccard']:.3f} | "
            f"{row['z3_profile_cosine']:.3f} | {row['y_aligned_profile_cosine']:.3f} | "
            f"{row['z3_residue_jaccard_ge_0p2']:.3f} | "
            f"{row['y_aligned_residue_jaccard_ge_0p2']:.3f} |")
    by_comparison = {(row["complex_left"], row["complex_right"]): row for row in summary_rows}
    y1_y1 = by_comparison[("Y1_candidate-Z3", "Y1_reference-Z3")]
    y1c_y3 = by_comparison[("Y1_candidate-Z3", "Y3_reference-Z3")]
    y1r_y3 = by_comparison[("Y1_reference-Z3", "Y3_reference-Z3")]
    report.extend([
        "",
        "## Interpretation",
        "",
        f"The two Y1 instances give a strongly similar Z3 residue profile (cosine "
        f"{y1_y1['z3_profile_cosine']:.3f}), while Y1-candidate versus Y3 and Y1-reference "
        f"versus Y3 are much lower ({y1c_y3['z3_profile_cosine']:.3f} and "
        f"{y1r_y3['z3_profile_cosine']:.3f}). Exact residue-pair fingerprints show the same "
        f"ordering: {y1_y1['contact_pair_cosine']:.3f} for Y1/Y1, compared with "
        f"{y1c_y3['contact_pair_cosine']:.3f} and {y1r_y3['contact_pair_cosine']:.3f} for "
        "the Y1/Y3 comparisons.",
        "",
        "The Y-side residue profiles are comparatively similar in all three complexes. The strongest "
        "difference is therefore which surface of the common Z3 partner is contacted, not simply which "
        "region of Y participates. This is consistent with a distinct Y3-Z3 docking topology, but the "
        "restraint design and unequal model counts mean it should be treated as a structural hypothesis, "
        "not proof of activation.",
        "",
        "## Pooled Y1 versus Y3 contact frequencies",
        "",
        f"The two Y1 ensembles contain {y1_models} models in total and the Y3 ensemble contains "
        f"{y3_models}. There are {len(strongly_different)} residue-pair contacts with an absolute "
        f"frequency difference of at least 0.25. {len(fdr_contacts)} contacts remain significant at "
        "Benjamini-Hochberg FDR <= 0.05. These tests treat docked models as observations and are "
        "descriptive because models generated by the same docking run are not fully independent.",
        "",
        "The full ranked results are in `differential_contact_pairs.tsv`, and the two-dimensional "
        "frequency and Y1-minus-Y3 maps are in `contact_frequency_heatmaps.png`.",
        "",
        "### Strongest Y1-enriched contacts",
        "",
        "| Z3 residue | Aligned Y residue | Y1 frequency | Y3 frequency | Difference | FDR q |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in y1_enriched[:5]:
        report.append(
            f"| {row['z3_amino_acid']}{row['z3_residue']} | "
            f"{row['y1_reference_amino_acid']}{row['y1_reference_coordinate']} | "
            f"{row['y1_pooled_frequency']:.3f} | {row['y3_frequency']:.3f} | "
            f"{row['frequency_difference_y1_minus_y3']:+.3f} | {row['fdr_q_value']:.3g} |")
    report.extend([
        "",
        "### Strongest Y3-enriched contacts",
        "",
        "| Z3 residue | Aligned Y residue | Y1 frequency | Y3 frequency | Difference | FDR q |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in y3_enriched[:5]:
        report.append(
            f"| {row['z3_amino_acid']}{row['z3_residue']} | "
            f"{row['y1_reference_amino_acid']}{row['y1_reference_coordinate']} | "
            f"{row['y1_pooled_frequency']:.3f} | {row['y3_frequency']:.3f} | "
            f"{row['frequency_difference_y1_minus_y3']:+.3f} | {row['fdr_q_value']:.3g} |")
    report.extend([
        "",
        "The exact contact-pair measures are the strictest comparison. Residue-profile cosine similarity "
        "allows nearby partner contacts to differ while asking whether the same parts of Z3 or Y are used.",
        "",
        "Six decompressed PDB files (two retained models per complex) are in `pdb/`; chain identities are "
        "listed in `pdb_manifest.tsv`.",
    ])
    atomic_text(OUTPUT / "report.md", "\n".join(report) + "\n")
    write_json(OUTPUT / "summary.json", {
        "labels": LABEL_ORDER,
        "reference_sequence": reference_label,
        "frequency_thresholds": [0.2, 0.5],
        "pooled_y1_models": y1_models,
        "y3_models": y3_models,
        "contacts_absolute_difference_ge_0.25": len(strongly_different),
        "contacts_fdr_q_le_0.05": len(fdr_contacts),
        "output_directory": str(OUTPUT.resolve()),
        "pdb_files": len(pdb_rows),
    })
    print(OUTPUT)


if __name__ == "__main__":
    main()
