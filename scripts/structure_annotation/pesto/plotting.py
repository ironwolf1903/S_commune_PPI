"""Alignment-aware PeSTo profiles and DSSP summaries for HD groups."""

from __future__ import annotations

import logging
import re
import subprocess
from collections import defaultdict
from io import StringIO
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from backend import CHANNELS
from common import (
    StructureAnnotationError,
    atomic_write_text,
    read_tsv,
    save_figure,
    write_rows,
)

LOGGER = logging.getLogger("pesto.plots")
STATES = ("helix", "strand", "coil")
STATE_COLORS = {"helix": "#4477aa", "strand": "#eeaa33", "coil": "#999999"}
CHANNEL_COLORS = {
    "protein": "#0072b2",
    "nucleic_acid": "#d55e00",
    "ion": "#009e73",
    "ligand": "#cc79a7",
    "lipid": "#7b3294",
}
PROBABILITY_CMAP = "plasma"


def hd_group(name):
    match = re.match(r"^A([ab])\d+_HD([12])(?:\.\d+)?_", name, re.IGNORECASE)
    if not match:
        raise StructureAnnotationError(
            f"cannot infer HD group from structure ID: {name}"
        )
    return f"A{match[1].lower()}HD{match[2]}"


def align_sequences(sequences, directory, group, executable):
    """Use stable short MAFFT IDs; retain input, alignment and name lookup."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ids = {f"s{i:04d}": name for i, name in enumerate(sorted(sequences))}
    fasta = "".join(f">{sid}\n{sequences[name]}\n" for sid, name in ids.items())
    source = directory / "input.fasta"
    atomic_write_text(source, fasta)
    if len(ids) == 1:
        aligned = fasta
    else:
        command = [executable, "--auto", "--thread", "1", str(source)]
        LOGGER.info("aligning %s (%d sequences) with %s", group, len(ids), executable)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        atomic_write_text(directory / "mafft.log", result.stderr)
        if result.returncode:
            raise StructureAnnotationError(
                f"MAFFT failed for {group}: {result.stderr[-2000:]}"
            )
        aligned = result.stdout
    records = list(SeqIO.parse(StringIO(aligned), "fasta"))
    if (
        len(records) != len(ids)
        or {r.id for r in records} != set(ids)
        or len({len(r.seq) for r in records}) != 1
    ):
        raise StructureAnnotationError(f"invalid MAFFT alignment for {group}")
    output = {ids[r.id]: str(r.seq).upper() for r in records}
    if any(output[name].replace("-", "") != seq for name, seq in sequences.items()):
        raise StructureAnnotationError("alignment changed an input sequence")
    atomic_write_text(directory / "aligned.fasta", aligned)
    write_rows(
        directory / "ids.tsv",
        [dict(alignment_id=sid, structure_id=name) for sid, name in ids.items()],
    )
    return output


def residue_key(row, dssp=False):
    return (
        row["structure_id"],
        row["chain_id"],
        int(row["pdb_residue_number"] if dssp else row["residue_number"]),
        row["pdb_insertion_code"] if dssp else row["insertion_code"],
    )


def project_alignment(names, alignment, by_name, dssp, min_plddt):
    """Project residue data; keep DSSP even when pLDDT is below the cutoff."""
    length = len(alignment[names[0]])
    probabilities = np.full((len(names), length, len(CHANNELS)), np.nan)
    ss = np.full((len(names), length), -1, int)
    present = np.zeros((len(names), length), bool)
    confident = np.zeros_like(present)
    mapping = []
    for i, name in enumerate(names):
        sequence_index = 0
        for column, aa in enumerate(alignment[name]):
            if aa == "-":
                continue
            row = by_name[name][sequence_index]
            sequence_index += 1
            if row["amino_acid"] != aa:
                raise StructureAnnotationError(
                    f"PeSTo sequence/alignment mismatch for {name}"
                )
            key = residue_key(row)
            present[i, column] = True
            confident[i, column] = float(row["mean_atom_plddt"]) >= min_plddt
            if confident[i, column]:
                probabilities[i, column] = [
                    float(row[f"p_{label}"]) for label in CHANNELS
                ]
            secondary = dssp.get(key)
            if secondary is not None:
                dssp_aa = secondary["amino_acid"]
                if ("C" if dssp_aa.islower() else dssp_aa) != aa:
                    raise StructureAnnotationError(f"DSSP amino acid mismatch: {key}")
                state = secondary["secondary_structure_class"]
                if state not in STATES:
                    raise StructureAnnotationError(f"invalid DSSP class: {key}")
                ss[i, column] = STATES.index(state)
            mapping.append(
                dict(
                    structure_id=name,
                    alignment_column=column + 1,
                    chain_id=row["chain_id"],
                    residue_number=row["residue_number"],
                    insertion_code=row["insertion_code"],
                    sequence_index=row["sequence_index"],
                    amino_acid=aa,
                    included=bool(confident[i, column]),
                )
            )
    return probabilities, ss, present, confident, mapping


def summarize_columns(probabilities, ss, min_coverage):
    count = np.sum(np.isfinite(probabilities[:, :, 0]), axis=0)
    total = np.nansum(probabilities, axis=0)
    means = np.divide(
        total, count[:, None], out=np.full_like(total, np.nan), where=count[:, None] > 0
    )
    variance = np.divide(
        np.nansum((probabilities - means[None, :, :]) ** 2, axis=0),
        count[:, None],
        out=np.full_like(total, np.nan),
        where=count[:, None] > 0,
    )
    supported = count / probabilities.shape[0] >= min_coverage
    means[~supported] = np.nan
    sd = np.sqrt(variance)
    sd[~supported] = np.nan
    ss_count = np.sum(ss >= 0, axis=0)
    frequencies = np.stack(
        [
            np.divide(
                np.sum(ss == i, axis=0),
                ss_count,
                out=np.full(ss_count.shape, np.nan),
                where=ss_count > 0,
            )
            for i in range(3)
        ]
    )
    frequencies[:, ss_count / probabilities.shape[0] < min_coverage] = np.nan
    return means, sd, count, frequencies, ss_count


def read_homeodomain_starts(path, by_name):
    """Validate exact IDs and return 1-based first-homeodomain positions."""
    annotations = {}
    for row in read_tsv(path):
        name = row.get("protein_id", "")
        if not name:
            raise StructureAnnotationError("homeodomain TSV has a blank protein_id")
        if name in annotations:
            raise StructureAnnotationError(f"duplicate homeodomain annotation: {name}")
        annotations[name] = row
    starts = {}
    for name, residues in by_name.items():
        if name not in annotations:
            raise StructureAnnotationError(f"homeodomain annotation missing: {name}")
        row = annotations[name]
        try:
            start = int(row["selected_hd_start"])
            clipped_length = int(row["clipped_length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StructureAnnotationError(
                f"invalid homeodomain coordinates for {name}"
            ) from exc
        if row.get("has_homeodomain", "").lower() != "true":
            raise StructureAnnotationError(f"no selected homeodomain for {name}")
        if clipped_length != len(residues):
            raise StructureAnnotationError(
                f"modeled length differs from TSV clipped_length for {name}: "
                f"{len(residues)} != {clipped_length}"
            )
        if not 1 < start <= len(residues):
            raise StructureAnnotationError(
                f"selected_hd_start is outside the modeled sequence for {name}: {start}"
            )
        starts[name] = start
    return starts


def crop_before_homeodomain(names, alignment, starts, arrays):
    """Mask each sequence at its own HD start, then remove all-empty columns."""
    keep = np.zeros((len(names), len(alignment[names[0]])), bool)
    masked_alignment = {}
    for i, name in enumerate(names):
        sequence_index = 0
        characters = []
        for column, aa in enumerate(alignment[name]):
            if aa != "-":
                sequence_index += 1
            before_hd = aa != "-" and sequence_index < starts[name]
            keep[i, column] = before_hd
            characters.append(aa if before_hd else "-")
        masked_alignment[name] = "".join(characters)
    columns = keep.any(axis=0)
    if not columns.any():
        raise StructureAnnotationError("pre-homeodomain alignment is empty")
    result_alignment = {
        name: "".join(np.asarray(list(masked_alignment[name]))[columns])
        for name in names
    }
    cropped = []
    for array in arrays:
        value = array[:, columns].copy()
        local_keep = keep[:, columns]
        if value.ndim == 3:
            value[~local_keep] = np.nan
        elif value.dtype == bool:
            value[~local_keep] = False
        else:
            value[~local_keep] = -1
        cropped.append(value)
    return result_alignment, cropped


def write_column_summary(path, probabilities, ss, present, min_coverage):
    means, sd, count, frequencies, ss_count = summarize_columns(
        probabilities, ss, min_coverage
    )

    def value(number):
        return "" if not np.isfinite(number) else float(number)

    rows = []
    for column in range(probabilities.shape[1]):
        rows.append(
            dict(
                alignment_column=column + 1,
                n_residues=int(present[:, column].sum()),
                n_confident=int(count[column]),
                n_dssp=int(ss_count[column]),
                **{
                    f"mean_{channel}": value(means[column, i])
                    for i, channel in enumerate(CHANNELS)
                },
                sd_protein=value(sd[column, 0]),
                **{
                    f"fraction_{state}": value(frequencies[i, column])
                    for i, state in enumerate(STATES)
                },
            )
        )
    write_rows(path, rows)
    return means, sd, count, frequencies


def plot_summary(group, region, names, probabilities, ss, present, confident, output_stem, config):
    """Render the established four-panel summary for one aligned region."""
    options = config["plots"]
    means, sd, count, frequencies, _ = summarize_columns(
        probabilities, np.where(confident, ss, -1), options["min_coverage"]
    )
    x = np.arange(1, probabilities.shape[1] + 1)
    fig, axes = plt.subplots(
        4, 1,
        figsize=(14, 10 + len(names) * 0.15),
        sharex=True,
        gridspec_kw={"height_ratios": [3, max(2, len(names) * 0.3), 1, 1.5]},
        layout="constrained",
    )
    for i, channel in enumerate(CHANNELS):
        axes[0].plot(
            x,
            means[:, i],
            label=channel.replace("_", " "),
            lw=1.3,
            color=CHANNEL_COLORS[channel],
        )
    axes[0].fill_between(
        x, np.clip(means[:, 0] - sd[:, 0], 0, 1),
        np.clip(means[:, 0] + sd[:, 0], 0, 1), alpha=0.15,
        color=CHANNEL_COLORS["protein"], label="protein ± SD",
    )
    axes[0].set(ylim=(0, 1), ylabel="Binding probability")
    axes[0].legend(ncol=3, fontsize=8)
    cmap = plt.get_cmap(PROBABILITY_CMAP).with_extremes(bad="#d0d0d0")
    image = axes[1].imshow(
        probabilities[:, :, CHANNELS.index("protein")], aspect="auto",
        vmin=0, vmax=1, cmap=cmap,
        extent=(0.5, len(x) + 0.5, len(names) - 0.5, -0.5),
    )
    axes[1].set_yticks(range(len(names)), names, fontsize=6)
    axes[1].set_title(
        "Individual protein-binding probabilities; gray = gap or low pLDDT",
        fontsize=9,
    )
    fig.colorbar(image, ax=axes[1], label="Protein-binding probability", fraction=0.025, pad=0.01)
    axes[2].plot(x, present.sum(axis=0), label="residues", color="gray")
    axes[2].plot(x, count, label="pLDDT-qualified", color="black")
    axes[2].set(ylabel="Coverage (n)", ylim=(0, len(names) + 0.5))
    axes[2].legend(fontsize=8, ncol=2)
    axes[3].stackplot(
        x,
        frequencies,
        labels=STATES,
        colors=[STATE_COLORS[state] for state in STATES],
    )
    axes[3].set(
        ylim=(0, 1),
        ylabel="DSSP fraction",
        xlabel=f"Multiple-sequence alignment column ({region})",
    )
    axes[3].legend(ncol=3, fontsize=8)
    axes[3].set_xlim(0.5, len(x) + 0.5)
    fig.suptitle(
        f"{group}: {len(names)} representatives | {region} | pLDDT ≥ {options['min_plddt']:g} | "
        f"minimum coverage {options['min_coverage']:.0%}\n"
        "DSSP consensus describes secondary structure, not an averaged 3D model",
        fontsize=11,
    )
    save_figure(fig, output_stem, config)
    plt.close(fig)


def secondary_structure_segments(aligned_sequence, states):
    """Join equal DSSP states across alignment gaps between adjacent residues."""
    segments = []
    active_state = None
    first_column = last_column = None
    for column, aa in enumerate(aligned_sequence):
        if aa == "-":
            continue
        state = states[column]
        if state < 0:
            if active_state is not None:
                segments.append((active_state, first_column, last_column))
            active_state = None
            continue
        if state != active_state:
            if active_state is not None:
                segments.append((active_state, first_column, last_column))
            active_state = state
            first_column = column
        last_column = column
    if active_state is not None:
        segments.append((active_state, first_column, last_column))
    return segments


def draw_secondary_structure(axis, y, aligned_sequence, states):
    for state_index, first, last in secondary_structure_segments(aligned_sequence, states):
        state = STATES[state_index]
        left, right = first + 0.65, last + 1.35
        color = STATE_COLORS[state]
        if state == "helix":
            x = np.linspace(left, right, max(20, 12 * (last - first + 1)))
            cycles = max(1, (right - left) / 2.5)
            axis.plot(
                x,
                y + 0.12 * np.sin(np.linspace(0, cycles * 2 * np.pi, len(x))),
                color=color,
                lw=1.4,
            )
        elif state == "strand":
            axis.annotate(
                "",
                xy=(right, y),
                xytext=(left, y),
                arrowprops=dict(
                    arrowstyle="-|>", color=color, lw=1.5, mutation_scale=8
                ),
            )
        else:
            axis.plot([left, right], [y, y], color=color, lw=1.4)


def plot_residue_alignment(
    group, names, alignment, probabilities, ss, confident, output_stem, config
):
    """Plot aligned residue letters colored by protein-binding probability."""
    length = len(alignment[names[0]])
    fig, axis = plt.subplots(
        figsize=(min(24, max(11, length * 0.105)), max(4.5, 1.0 + len(names) * 0.68)),
        layout="constrained",
    )
    cmap = plt.get_cmap(PROBABILITY_CMAP)
    norm = Normalize(0, 1)
    protein_channel = CHANNELS.index("protein")
    label_positions = []
    for i, name in enumerate(names):
        y = 2 * (len(names) - i - 1)
        label_positions.append(y)
        draw_secondary_structure(axis, y + 0.62, alignment[name], ss[i])
        for column, aa in enumerate(alignment[name]):
            color = (
                "#a7a7a7"
                if aa == "-" or not confident[i, column]
                else cmap(norm(probabilities[i, column, protein_channel]))
            )
            axis.text(
                column + 1,
                y,
                aa,
                ha="center",
                va="center",
                color=color,
                family="monospace",
                fontsize=7.5,
                fontweight="bold",
            )
    axis.set(
        xlim=(0.35, length + 0.65),
        ylim=(-0.7, 2 * len(names) + 0.25),
        xlabel="Pre-homeodomain multiple-sequence alignment column",
    )
    axis.set_yticks(label_positions, names, fontsize=6)
    ticks = [1, *range(10, length + 1, 10)]
    if length not in ticks and length - ticks[-1] >= 5:
        ticks.append(length)
    axis.set_xticks(ticks)
    axis.tick_params(axis="x", labelsize=7)
    axis.grid(axis="x", color="#eeeeee", linewidth=0.5)
    axis.set_axisbelow(True)
    handles = [Line2D([0], [0], color=STATE_COLORS[state], lw=2, label=state) for state in STATES]
    axis.legend(handles=handles, ncol=3, fontsize=8, loc="upper right", title="DSSP")
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axis,
        label="PeSTo protein-binding probability",
        fraction=0.025,
        pad=0.01,
    )
    axis.set_title(
        f"{group}: pre-homeodomain residue alignment\n"
        "letter color = protein-binding probability; gray = gap or pLDDT < "
        f"{config['plots']['min_plddt']:g}; "
        "DSSP includes low-pLDDT residues",
        fontsize=10,
    )
    save_figure(fig, output_stem, config)
    plt.close(fig)


def _ordered_rows(rows):
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["structure_id"]].append(row)
    for name in by_name:
        by_name[name].sort(key=lambda row: int(row["sequence_index"]))
        if [int(row["sequence_index"]) for row in by_name[name]] != list(
            range(1, len(by_name[name]) + 1)
        ):
            raise StructureAnnotationError(f"duplicate/missing sequence positions: {name}")
    return by_name


def _representatives(names, sequences, by_name, deduplicate):
    representatives = {}
    membership = []
    for name in sorted(
        names,
        key=lambda value: (
            -np.mean([float(row["mean_atom_plddt"]) for row in by_name[value]]),
            value,
        ),
    ):
        key = sequences[name] if deduplicate else name
        representative = representatives.setdefault(key, name)
        membership.append(
            dict(
                structure_id=name,
                representative=representative,
                included=name == representative,
            )
        )
    return sorted(set(representatives.values())), membership


def plot_groups(rows, config):
    by_name = _ordered_rows(rows)
    dssp = {}
    for row in read_tsv(config["inputs"]["dssp_table"]):
        key = residue_key(row, True)
        if key in dssp:
            raise StructureAnnotationError(f"duplicate DSSP residue: {key}")
        dssp[key] = row
    if any(not any(key[0] == name for key in dssp) for name in by_name):
        raise StructureAnnotationError(
            "DSSP annotations missing for one or more predicted proteins"
        )
    hd_starts = read_homeodomain_starts(config["inputs"]["homeodomain_predictions_tsv"], by_name)
    groups = defaultdict(list)
    for name in by_name:
        groups[hd_group(name)].append(name)
    options, paths = config["plots"], config["paths"]
    for group, group_names in sorted(groups.items()):
        alignment_directory = Path(paths["alignment_dir"]) / group
        group_table_directory = (
            Path(paths["table_dir"]) / "per_hd_type" / group
        )
        sequences = {
            name: "".join(row["amino_acid"] for row in by_name[name])
            for name in group_names
        }
        names, membership = _representatives(
            group_names, sequences, by_name, options["deduplicate_sequences"]
        )
        write_rows(alignment_directory / "membership.tsv", membership)
        alignment = align_sequences(
            {name: sequences[name] for name in names},
            alignment_directory,
            group,
            options["mafft_executable"],
        )
        probabilities, ss, present, confident, mapping = project_alignment(
            names, alignment, by_name, dssp, options["min_plddt"]
        )
        for row in mapping:
            row["homeodomain_start"] = hd_starts[row["structure_id"]]
            row["region"] = (
                "pre_homeodomain"
                if int(row["sequence_index"]) < row["homeodomain_start"]
                else "homeodomain_or_later"
            )
        write_rows(alignment_directory / "residue_mapping.tsv", mapping)
        write_column_summary(
            group_table_directory / "full_prediction_summary.tsv",
            probabilities, np.where(confident, ss, -1), present, options["min_coverage"],
        )
        pre_alignment, (
            pre_probabilities,
            pre_ss,
            pre_present,
            pre_confident,
        ) = crop_before_homeodomain(
            names,
            alignment,
            hd_starts,
            (probabilities, ss, present, confident),
        )
        write_column_summary(
            group_table_directory / "pre_homeodomain_summary.tsv",
            pre_probabilities,
            np.where(pre_confident, pre_ss, -1),
            pre_present,
            options["min_coverage"],
        )
        group_directory = Path(paths["plot_dir"]) / group
        plot_summary(
            group,
            "pre-homeodomain region",
            names,
            pre_probabilities,
            pre_ss,
            pre_present,
            pre_confident,
            group_directory / "summary_pre_homeodomain",
            config,
        )
        plot_residue_alignment(
            group,
            names,
            pre_alignment,
            pre_probabilities,
            pre_ss,
            pre_confident,
            group_directory / "residue_alignment_pre_homeodomain",
            config,
        )
        if options["generate_full_prediction_plots"]:
            plot_summary(
                group,
                "full modeled prediction",
                names,
                probabilities,
                ss,
                present,
                confident,
                group_directory / "summary_full_prediction",
                config,
            )
        # Remove figures from the former flat layout only after replacement
        # figures have been saved successfully in the per-group directory.
        for extension in options["formats"]:
            (Path(paths["plot_dir"]) / f"{group}.{extension}").unlink(missing_ok=True)
        for suffix in (
            "input.fasta",
            "aligned.fasta",
            "ids.tsv",
            "mafft.log",
            "membership.tsv",
            "residue_mapping.tsv",
        ):
            (Path(paths["alignment_dir"]) / f"{group}.{suffix}").unlink(
                missing_ok=True
            )
        for suffix in (
            "aligned_summary.tsv",
            "full_prediction_summary.tsv",
            "pre_homeodomain_summary.tsv",
        ):
            (Path(paths["table_dir"]) / f"{group}.{suffix}").unlink(
                missing_ok=True
            )
        LOGGER.info(
            "%s plots complete: representatives=%d full_columns=%d pre_hd_columns=%d full_plot=%s",
            group,
            len(names),
            probabilities.shape[1],
            pre_probabilities.shape[1],
            options["generate_full_prediction_plots"],
        )
