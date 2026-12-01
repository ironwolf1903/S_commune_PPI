#!/usr/bin/env python3
"""Blind pairwise comparison of curated Aβ protein sequences.

Membership comes only from the curated predicted FASTA and the main reference
FASTA under data/sequences. No clustering assignments, noise labels, embedding
analysis outputs, or singleton-reference sequences are read. The comparison can
use either the complete proteins or annotation-derived pre-homeodomain slices.
Alignment strings are never saved; the sole TSV contains compact statistics for
every unordered pair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTED = (
    REPO
    / "data/sequences/predicted/Schizophyllum_commune/matAb/mat_Ab.curated.faa"
)
DEFAULT_REFERENCE = (
    REPO
    / "data/sequences/reference/Schizophyllum_commune/matAb/mat_Ab_reference.faa"
)
DEFAULT_PREDICTED_PRE_HD = (
    REPO
    / "data/embeddings/prott5/Schizophyllum_commune/predicted/"
    "full_context_matAb/slices/pre_homeodomain/sequences.faa"
)
DEFAULT_REFERENCE_PRE_HD = (
    REPO
    / "data/embeddings/prott5/Schizophyllum_commune/reference/"
    "full_context_matAb/slices/pre_homeodomain/sequences.faa"
)
DEFAULT_OUTPUT_ROOT = REPO / "data/visualizations/sequences/matAb"

_SEQUENCES: dict[str, str] = {}
_ALIGNER: PairwiseAligner | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exhaustive blind identity/coverage comparison of curated "
            "Aβ proteins at full length or over their pre-homeodomain region."
        )
    )
    parser.add_argument("--predicted-fasta", type=Path, default=DEFAULT_PREDICTED)
    parser.add_argument("--reference-fasta", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument(
        "--sequence-scope",
        choices=("full_length", "pre_homeodomain"),
        default="full_length",
    )
    parser.add_argument(
        "--predicted-pre-hd-fasta", type=Path, default=DEFAULT_PREDICTED_PRE_HD
    )
    parser.add_argument(
        "--reference-pre-hd-fasta", type=Path, default=DEFAULT_REFERENCE_PRE_HD
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Output directory. The default encodes sequence scope and, when "
            "needed, alignment mode so unlike runs do not collide."
        ),
    )
    parser.add_argument("--hd-types", nargs="+", default=["AbHD1", "AbHD2"])
    parser.add_argument(
        "--alignment-mode",
        choices=("global", "local"),
        default="global",
        help=(
            "Pairwise alignment mode. Local plus high shorter-sequence coverage "
            "most closely reflects the intended MMseqs clustering screen."
        ),
    )
    parser.add_argument("--substitution-matrix", default="BLOSUM62")
    parser.add_argument("--open-gap-score", type=float, default=-10.0)
    parser.add_argument("--extend-gap-score", type=float, default=-0.5)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))),
    )
    parser.add_argument("--chunksize", type=int, default=32)
    parser.add_argument("--identity-threshold", type=float, default=0.90)
    parser.add_argument("--shorter-coverage-threshold", type=float, default=0.95)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output_dir is None:
        if args.sequence_scope == "full_length" and args.alignment_mode == "global":
            output_name = "pairwise_full_length"
        else:
            output_name = f"pairwise_{args.sequence_scope}_{args.alignment_mode}"
        args.output_dir = DEFAULT_OUTPUT_ROOT / output_name
    return args


def validate_args(args: argparse.Namespace) -> None:
    required = [args.predicted_fasta, args.reference_fasta]
    if args.sequence_scope == "pre_homeodomain":
        required.extend((args.predicted_pre_hd_fasta, args.reference_pre_hd_fasta))
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required FASTA is missing or empty: {path}")
    if args.workers < 1 or args.chunksize < 1:
        raise ValueError("--workers and --chunksize must be positive")
    for name in ("identity_threshold", "shorter_coverage_threshold"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, list[str]] = {}
    current: str | None = None
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                current = line[1:].split()[0]
                if current in records:
                    raise ValueError(f"Duplicate FASTA identifier {current!r} in {path}")
                records[current] = []
            elif current is None:
                raise ValueError(f"Sequence before first FASTA header in {path}")
            else:
                records[current].append(line)
    return {name: "".join(parts).upper().rstrip("*") for name, parts in records.items()}


def normalize_sequence(sequence: str) -> str:
    allowed = set("ARNDCQEGHILKMFPSTWYVBZX")
    return "".join(residue if residue in allowed else "X" for residue in sequence)


def parse_hd_class(protein_id: str) -> str:
    match = re.search(r"_(HD[12])(?=[._])", protein_id)
    if match is None:
        raise ValueError(f"Cannot determine HD1/HD2 class from {protein_id!r}")
    return f"Ab{match.group(1)}"


def parse_reference_label(protein_id: str) -> str:
    matches = re.findall(r"(?:^|_)([QRSTUV]\d+)(?=_|\.|$)", protein_id)
    return matches[-1] if matches else protein_id


def build_catalog(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, str]]:
    full_predicted = read_fasta(args.predicted_fasta)
    full_reference = read_fasta(args.reference_fasta)
    overlap = sorted(set(full_predicted) & set(full_reference))
    if overlap:
        raise ValueError(f"Predicted/reference identifiers overlap; first: {overlap[0]}")

    if args.sequence_scope == "pre_homeodomain":
        selected_predicted = read_fasta(args.predicted_pre_hd_fasta)
        selected_reference = read_fasta(args.reference_pre_hd_fasta)
    else:
        selected_predicted = full_predicted
        selected_reference = full_reference

    rows: list[dict[str, Any]] = []
    sequences: dict[str, str] = {}
    for role, path, full_records, selected_records in (
        (
            "predicted",
            args.predicted_fasta,
            full_predicted,
            selected_predicted,
        ),
        (
            "reference",
            args.reference_fasta,
            full_reference,
            selected_reference,
        ),
    ):
        for protein_id in sorted(full_records):
            hd_type = parse_hd_class(protein_id)
            if hd_type not in args.hd_types:
                continue
            if protein_id not in selected_records:
                raise ValueError(
                    f"{args.sequence_scope} sequence missing for curated {role} "
                    f"protein {protein_id!r}"
                )
            full_sequence = normalize_sequence(full_records[protein_id])
            sequence = normalize_sequence(selected_records[protein_id])
            if not sequence:
                raise ValueError(f"Empty selected sequence for {protein_id!r}")
            if args.sequence_scope == "pre_homeodomain" and not full_sequence.startswith(
                sequence
            ):
                raise ValueError(
                    f"Pre-homeodomain slice is not an exact N-terminal prefix for "
                    f"{protein_id!r}"
                )
            sequences[protein_id] = sequence
            rows.append(
                {
                    "protein_id": protein_id,
                    "hd_type": hd_type,
                    "role": role,
                    "reference_label": (
                        parse_reference_label(protein_id) if role == "reference" else ""
                    ),
                    "source_fasta": str(path.resolve()),
                    "full_sequence_length": len(full_sequence),
                    "sequence_length": len(sequence),
                }
            )
    catalog = pd.DataFrame(rows)
    if catalog.empty:
        raise ValueError("No requested Aβ proteins were found in the source FASTAs")
    if catalog["protein_id"].duplicated().any():
        duplicate = catalog.loc[catalog["protein_id"].duplicated(), "protein_id"].iloc[0]
        raise ValueError(f"Duplicate protein identifier in selected input: {duplicate}")
    return catalog.sort_values(["hd_type", "role", "protein_id"]).reset_index(drop=True), sequences


def init_worker(
    sequences: dict[str, str],
    alignment_mode: str,
    substitution_matrix: str,
    open_gap_score: float,
    extend_gap_score: float,
) -> None:
    global _SEQUENCES, _ALIGNER
    _SEQUENCES = sequences
    aligner = PairwiseAligner()
    aligner.mode = alignment_mode
    aligner.substitution_matrix = substitution_matrices.load(substitution_matrix)
    aligner.open_gap_score = open_gap_score
    aligner.extend_gap_score = extend_gap_score
    _ALIGNER = aligner


PAIR_COLUMNS = [
    "protein_a",
    "protein_b",
    "length_a",
    "length_b",
    "alignment_score",
    "identical_residues",
    "mismatched_residues",
    "gap_residues",
    "alignment_columns",
    "paired_residue_columns",
    "alignment_identity",
    "residue_paired_coverage_a",
    "residue_paired_coverage_b",
    "shorter_protein_paired_coverage",
    "longer_protein_paired_coverage",
    "length_ratio_shorter_over_longer",
]


def alignment_summary(pair: tuple[str, str]) -> tuple[Any, ...]:
    protein_a, protein_b = pair
    sequence_a, sequence_b = _SEQUENCES[protein_a], _SEQUENCES[protein_b]
    assert _ALIGNER is not None
    alignment = next(iter(_ALIGNER.align(sequence_a, sequence_b)), None)
    if alignment is None:
        return (protein_a, protein_b, len(sequence_a), len(sequence_b), *([0] * 12))

    coordinates = np.asarray(alignment.coordinates, dtype=int)
    matches = paired_residues = gap_residues = alignment_columns = 0
    for index in range(coordinates.shape[1] - 1):
        start_a, end_a = coordinates[0, index : index + 2]
        start_b, end_b = coordinates[1, index : index + 2]
        delta_a, delta_b = int(end_a - start_a), int(end_b - start_b)
        if delta_a and delta_b:
            if delta_a != delta_b:
                raise RuntimeError("Unexpected unequal diagonal alignment segment")
            segment_a = sequence_a[start_a:end_a]
            segment_b = sequence_b[start_b:end_b]
            matches += sum(left == right for left, right in zip(segment_a, segment_b))
            paired_residues += delta_a
            alignment_columns += delta_a
        else:
            gap = max(delta_a, delta_b)
            gap_residues += gap
            alignment_columns += gap

    mismatches = paired_residues - matches
    identity = matches / alignment_columns if alignment_columns else 0.0
    coverage_a = paired_residues / len(sequence_a) if sequence_a else 0.0
    coverage_b = paired_residues / len(sequence_b) if sequence_b else 0.0
    if len(sequence_a) <= len(sequence_b):
        shorter_coverage, longer_coverage = coverage_a, coverage_b
        length_ratio = len(sequence_a) / len(sequence_b) if sequence_b else 0.0
    else:
        shorter_coverage, longer_coverage = coverage_b, coverage_a
        length_ratio = len(sequence_b) / len(sequence_a) if sequence_a else 0.0
    return (
        protein_a,
        protein_b,
        len(sequence_a),
        len(sequence_b),
        float(alignment.score),
        matches,
        mismatches,
        gap_residues,
        alignment_columns,
        paired_residues,
        identity,
        coverage_a,
        coverage_b,
        shorter_coverage,
        longer_coverage,
        length_ratio,
    )


def compare_hd_type(
    args: argparse.Namespace,
    hd_type: str,
    catalog: pd.DataFrame,
    sequences: dict[str, str],
) -> pd.DataFrame:
    subset = catalog.loc[catalog["hd_type"] == hd_type].copy()
    protein_ids = sorted(subset["protein_id"])
    pairs = list(combinations(protein_ids, 2))
    expected = len(protein_ids) * (len(protein_ids) - 1) // 2
    if len(pairs) != expected:
        raise AssertionError("Pair enumeration is incomplete")
    print(f"{hd_type}: aligning {len(protein_ids):,} proteins ({len(pairs):,} pairs)", flush=True)
    selected_sequences = {protein_id: sequences[protein_id] for protein_id in protein_ids}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(
            selected_sequences,
            args.alignment_mode,
            args.substitution_matrix,
            args.open_gap_score,
            args.extend_gap_score,
        ),
    ) as executor:
        rows = list(executor.map(alignment_summary, pairs, chunksize=args.chunksize))
    frame = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    frame.insert(0, "hd_type", hd_type)
    frame.insert(1, "sequence_scope", args.sequence_scope)
    frame.insert(2, "alignment_mode", args.alignment_mode)

    metadata = subset.set_index("protein_id")
    for suffix in ("a", "b"):
        protein_column = f"protein_{suffix}"
        frame[f"role_{suffix}"] = frame[protein_column].map(metadata["role"])
        frame[f"reference_label_{suffix}"] = frame[protein_column].map(
            metadata["reference_label"]
        )
    both_reference = (frame["role_a"] == "reference") & (frame["role_b"] == "reference")
    frame["different_reference_pair"] = both_reference & (
        frame["reference_label_a"] != frame["reference_label_b"]
    )
    frame["reference_pair_label"] = np.where(
        frame["different_reference_pair"],
        frame["reference_label_a"] + "–" + frame["reference_label_b"],
        "",
    )
    frame["passes_operational_threshold"] = (
        (frame["alignment_identity"] >= args.identity_threshold)
        & (
            frame["shorter_protein_paired_coverage"]
            >= args.shorter_coverage_threshold
        )
    )
    return frame


def plot_pairs(pairs: pd.DataFrame, args: argparse.Namespace, output: Path) -> None:
    hd_types = [hd_type for hd_type in args.hd_types if hd_type in set(pairs["hd_type"])]
    fig, axes = plt.subplots(
        1,
        len(hd_types),
        figsize=(8.2 * len(hd_types), 7.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    if len(hd_types) == 1:
        axes = [axes]
    for ax, hd_type in zip(axes, hd_types):
        data = pairs.loc[pairs["hd_type"] == hd_type]
        background = data.loc[~data["different_reference_pair"]]
        references = data.loc[data["different_reference_pair"]]
        ax.scatter(
            background["alignment_identity"] * 100.0,
            background["shorter_protein_paired_coverage"] * 100.0,
            s=10,
            color="#377EB8",
            alpha=0.23,
            linewidths=0,
            rasterized=True,
            label=f"all other pairs (n={len(background):,})",
        )
        ax.scatter(
            references["alignment_identity"] * 100.0,
            references["shorter_protein_paired_coverage"] * 100.0,
            s=44,
            color="#E41A1C",
            alpha=0.95,
            marker="D",
            edgecolor="black",
            linewidth=0.55,
            zorder=5,
            label=f"different reference labels (n={len(references):,})",
        )
        ax.axvline(
            args.identity_threshold * 100.0,
            color="#222222",
            linestyle="--",
            linewidth=0.9,
            alpha=0.75,
        )
        ax.axhline(
            args.shorter_coverage_threshold * 100.0,
            color="#222222",
            linestyle="--",
            linewidth=0.9,
            alpha=0.75,
            label=(
                f"operational cutoff: identity ≥{args.identity_threshold:.0%}, "
                f"shorter coverage ≥{args.shorter_coverage_threshold:.0%}"
            ),
        )
        proteins = sorted(set(data["protein_a"]) | set(data["protein_b"]))
        reference_ids = set(data.loc[data["role_a"] == "reference", "protein_a"]) | set(
            data.loc[data["role_b"] == "reference", "protein_b"]
        )
        ax.set_title(
            f"{hd_type}: n={len(proteins):,} proteins ({len(reference_ids)} references); "
            f"{len(data):,} pairs"
        )
        ax.set_xlabel(f"{args.alignment_mode.capitalize()} sequence identity (%)")
        ax.set_xlim(0.0, 101.0)
        ax.set_ylim(0.0, 101.0)
        ax.grid(alpha=0.16)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    scope_label = (
        "full-length protein"
        if args.sequence_scope == "full_length"
        else "pre-homeodomain sequence"
    )
    axes[0].set_ylabel("Shorter-sequence coverage (%)")
    fig.suptitle(
        f"Blind Aβ {args.alignment_mode} pairwise comparison: {scope_label}s\n"
        "pairs between different reference labels are highlighted",
        fontsize=15,
    )
    fig.savefig(output, dpi=300)
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; use --overwrite: {args.output_dir}")
        shutil.rmtree(args.output_dir)
    table_dir = args.output_dir / "tables"
    plot_dir = args.output_dir / "plots"
    metadata_dir = args.output_dir / "metadata"
    table_dir.mkdir(parents=True)
    plot_dir.mkdir()
    metadata_dir.mkdir()

    catalog, sequences = build_catalog(args)
    pairs = pd.concat(
        [
            compare_hd_type(args, hd_type, catalog, sequences)
            for hd_type in args.hd_types
            if hd_type in set(catalog["hd_type"])
        ],
        ignore_index=True,
    )
    file_scope = "full_length" if args.sequence_scope == "full_length" else "pre_hd"
    pair_path = (
        table_dir
        / f"ab_{file_scope}_{args.alignment_mode}_identity_coverage.tsv"
    )
    pairs.to_csv(pair_path, sep="\t", index=False, float_format="%.8g")
    plot_path = (
        plot_dir
        / f"ab_{file_scope}_{args.alignment_mode}_identity_vs_coverage.png"
    )
    plot_pairs(pairs, args, plot_path)

    provenance = {
        "membership_source": {
            "predicted_fasta": str(args.predicted_fasta.resolve()),
            "predicted_fasta_sha256": sha256(args.predicted_fasta),
            "reference_fasta": str(args.reference_fasta.resolve()),
            "reference_fasta_sha256": sha256(args.reference_fasta),
            "singleton_reference_fasta_used": False,
        },
        "sequence_scope": args.sequence_scope,
        "selected_sequence_sources": (
            {
                "predicted_pre_homeodomain_fasta": str(
                    args.predicted_pre_hd_fasta.resolve()
                ),
                "predicted_pre_homeodomain_fasta_sha256": sha256(
                    args.predicted_pre_hd_fasta
                ),
                "reference_pre_homeodomain_fasta": str(
                    args.reference_pre_hd_fasta.resolve()
                ),
                "reference_pre_homeodomain_fasta_sha256": sha256(
                    args.reference_pre_hd_fasta
                ),
            }
            if args.sequence_scope == "pre_homeodomain"
            else {
                "predicted_full_length_fasta": str(args.predicted_fasta.resolve()),
                "reference_full_length_fasta": str(args.reference_fasta.resolve()),
            }
        ),
        "hd_types": args.hd_types,
        "proteins_by_hd_type_and_role": {
            hd_type: {
                role: int(count)
                for role, count in group.groupby("role").size().items()
            }
            for hd_type, group in catalog.groupby("hd_type")
        },
        "alignment": {
            "mode": args.alignment_mode,
            "implementation": "Bio.Align.PairwiseAligner",
            "substitution_matrix": args.substitution_matrix,
            "open_gap_score": args.open_gap_score,
            "extend_gap_score": args.extend_gap_score,
            "identity_definition": (
                "identical residues / reported alignment columns, including "
                "internal gap columns; local mode excludes unaligned terminal residues"
            ),
            "coverage_definition": (
                "residue-residue paired columns / selected sequence length; plot uses the shorter sequence"
            ),
            "alignment_strings_saved": False,
        },
        "operational_threshold": {
            "minimum_identity": args.identity_threshold,
            "minimum_shorter_sequence_paired_coverage": (
                args.shorter_coverage_threshold
            ),
            "pairs_passing_by_hd_type": {
                hd_type: int(group["passes_operational_threshold"].sum())
                for hd_type, group in pairs.groupby("hd_type")
            },
            "different_reference_pairs_passing_by_hd_type": {
                hd_type: int(
                    (
                        group["passes_operational_threshold"]
                        & group["different_reference_pair"]
                    ).sum()
                )
                for hd_type, group in pairs.groupby("hd_type")
            },
            "note": "Recorded and drawn for interpretation; pairs are not filtered.",
        },
        "clustering_inputs_used": False,
        "noise_labels_used": False,
        "pairwise_tsv": str(pair_path.resolve()),
        "pairwise_tsv_sha256": sha256(pair_path),
        "total_pairs": int(len(pairs)),
    }
    (metadata_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"Wrote {len(pairs):,} blind {args.sequence_scope} "
        f"{args.alignment_mode} pair summaries "
        f"to {pair_path}"
    )
    print(f"Wrote blind {args.alignment_mode} comparison plot to {plot_path}")


if __name__ == "__main__":
    main()
