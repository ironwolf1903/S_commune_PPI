#!/usr/bin/env python3
"""Audit sequence-supported divisions, merges, and expansions of HDBSCAN clusters.

This is deliberately a standalone exploratory utility.  It does not alter the
embedding-analysis assignments.  MMseqs2 supplies local alignments; this script
then applies identity and shorter-sequence coverage thresholds exactly and
projects passing links onto the existing HDBSCAN clusters. Disconnected
within-cluster components provide division support; links between two cluster
cores are potential merges; links from a core to an HDBSCAN noise protein are
potential expansions. Original assignments are never edited.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import networkx as nx
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
DEFAULT_SHARDS = (
    REPO
    / "data/embeddings/analysis/prott5/pooled_native/shards"
)
DEFAULT_OUTPUT = (
    REPO
    / "data/embeddings/analysis/prott5"
    / "mmseqs_hdbscan_merge_audit"
)
DEFAULT_MMSEQS = Path(
    "/dss/dsshome1/04/ra28fib/miniconda3/envs/hd-reference-expansion-v2/bin/mmseqs"
)
FIELDS = [
    "query",
    "target",
    "pident",
    "alnlen",
    "qlen",
    "tlen",
    "qcov",
    "tcov",
    "evalue",
    "bits",
]


class UnionFind:
    def __init__(self, values: Iterable[int]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            nxt = self.parent[value]
            self.parent[value] = root
            value = nxt
        return root

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay stringent MMseqs links on existing HDBSCAN clusters."
    )
    parser.add_argument("--shards-root", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hd-types", nargs="+", default=["AbHD1", "AbHD2"])
    parser.add_argument("--mmseqs", type=Path, default=DEFAULT_MMSEQS)
    parser.add_argument("--min-identity", type=float, default=0.95)
    parser.add_argument("--min-shorter-coverage", type=float, default=0.95)
    parser.add_argument(
        "--min-linked-members-per-side",
        type=int,
        default=1,
        help="Minimum distinct members supported in each HDBSCAN cluster.",
    )
    parser.add_argument(
        "--min-linked-fraction-per-side",
        type=float,
        default=0.0,
        help="Optional reciprocal member-support fraction required for a merge edge.",
    )
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    )
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument(
        "--prefilter-mode",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help=(
            "MMseqs prefilter mode. Mode 2 disables prefiltering and aligns all "
            "pairs; appropriate for these small, short-protein datasets."
        ),
    )
    parser.add_argument(
        "--division-audit",
        action="store_true",
        help=(
            "Also export and display disconnected within-HDBSCAN MMseqs "
            "components. Disabled by default; merge/expansion remains primary."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in ("min_identity", "min_shorter_coverage", "min_linked_fraction_per_side"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.min_linked_members_per_side < 1:
        raise ValueError("--min-linked-members-per-side must be at least 1")
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if not args.mmseqs.is_file() or args.mmseqs.stat().st_size == 0:
        raise FileNotFoundError(f"MMseqs executable is missing or empty: {args.mmseqs}")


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
                raise ValueError(f"Sequence before first header in {path}")
            else:
                records[current].append(line)
    return {name: "".join(parts) for name, parts in records.items()}


def write_selected_fasta(assignments: pd.DataFrame, output: Path) -> None:
    wanted = set(assignments["protein_id"].astype(str))
    found: dict[str, str] = {}
    for fasta_text in sorted(assignments["input_fasta"].dropna().astype(str).unique()):
        fasta = Path(fasta_text)
        if not fasta.is_file():
            raise FileNotFoundError(f"Sequence FASTA recorded in assignments is missing: {fasta}")
        for protein_id, sequence in read_fasta(fasta).items():
            if protein_id in wanted:
                if protein_id in found and found[protein_id] != sequence:
                    raise ValueError(f"Conflicting sequences found for {protein_id}")
                found[protein_id] = sequence
    missing = sorted(wanted - set(found))
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Could not recover {len(missing)} assigned sequences; first: {preview}")
    with output.open("w") as handle:
        for protein_id in assignments["protein_id"].astype(str):
            sequence = found[protein_id]
            handle.write(f">{protein_id}\n")
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def run_mmseqs(args: argparse.Namespace, fasta: Path, raw_tsv: Path, tmp: Path) -> None:
    command = [
        str(args.mmseqs),
        "easy-search",
        str(fasta),
        str(fasta),
        str(raw_tsv),
        str(tmp),
        "--min-seq-id",
        str(args.min_identity),
        "--alignment-mode",
        "3",
        "--max-seqs",
        "10000",
        "--prefilter-mode",
        str(args.prefilter_mode),
        "-s",
        str(args.sensitivity),
        "--threads",
        str(args.threads),
        "--format-output",
        ",".join(FIELDS),
    ]
    subprocess.run(command, check=True)


def load_unique_alignments(raw_tsv: Path) -> pd.DataFrame:
    if not raw_tsv.is_file() or raw_tsv.stat().st_size == 0:
        return pd.DataFrame(columns=FIELDS + ["shorter_coverage"])
    frame = pd.read_csv(raw_tsv, sep="\t", names=FIELDS)
    for column in FIELDS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = frame.loc[frame["query"] != frame["target"]].copy()
    if frame.empty:
        frame["shorter_coverage"] = pd.Series(dtype=float)
        return frame
    # MMseqs pident is written as a percentage; retain a defensive conversion.
    if float(frame["pident"].max()) <= 1.0:
        frame["pident"] *= 100.0
    # alnlen includes alignment gaps and can therefore slightly exceed the raw
    # shorter sequence length.  Select MMseqs' own bounded coverage for whichever
    # member is shorter instead of deriving coverage from gap-inclusive alnlen.
    frame["shorter_coverage"] = np.where(
        frame["qlen"] <= frame["tlen"], frame["qcov"], frame["tcov"]
    )
    frame["pair_left"] = frame[["query", "target"]].min(axis=1)
    frame["pair_right"] = frame[["query", "target"]].max(axis=1)
    frame = frame.sort_values(
        ["pair_left", "pair_right", "pident", "shorter_coverage", "bits"],
        ascending=[True, True, False, False, False],
    ).drop_duplicates(["pair_left", "pair_right"], keep="first")
    return frame.reset_index(drop=True)


def cluster_display(label: int) -> str:
    return f"C{label + 1:02d}"


def balanced_member_support(fraction_a: float, fraction_b: float) -> float:
    """Harmonic mean of reciprocal linked-member fractions.

    A high value therefore requires broad support in both clusters; a single
    linked member cannot look strong merely because it has many passing pairs.
    """
    denominator = fraction_a + fraction_b
    return 0.0 if denominator == 0.0 else 2.0 * fraction_a * fraction_b / denominator


def classify_pair_relations(
    alignments: pd.DataFrame, assignments: pd.DataFrame
) -> pd.DataFrame:
    """Label pair roles without changing the original HDBSCAN assignments."""
    metadata = assignments.set_index("protein_id")[["cluster_label", "is_noise"]]
    result = alignments.copy()
    for side in ("left", "right"):
        result[f"{side}_cluster"] = result[f"pair_{side}"].map(
            metadata["cluster_label"].astype(int)
        )
        result[f"{side}_is_noise"] = result[f"pair_{side}"].map(
            metadata["is_noise"].astype(bool)
        )
    left_noise = result["left_is_noise"]
    right_noise = result["right_is_noise"]
    same_core = (
        ~left_noise
        & ~right_noise
        & (result["left_cluster"] == result["right_cluster"])
    )
    result["pair_relation"] = np.select(
        [
            left_noise & right_noise,
            left_noise ^ right_noise,
            same_core,
        ],
        [
            "noise_to_noise",
            "cluster_expansion",
            "within_cluster",
        ],
        default="cluster_merge",
    )
    result["same_hdbscan_cluster"] = result["pair_relation"] == "within_cluster"
    return result


def build_mmseqs_subclusters(
    passing: pd.DataFrame,
    core_assignments: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each HDBSCAN core into MMseqs-connected components.

    Only passing within-cluster MMseqs pairs are used.  Consequently, a
    sequence bridge through another HDBSCAN cluster or through noise cannot
    reconnect two otherwise disconnected parts of the parent cluster.  The
    components are an audit overlay; they never replace the HDBSCAN labels.
    """
    within = passing.loc[passing["pair_relation"] == "within_cluster"].copy()
    detail_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    cluster_rows: list[dict[str, object]] = []

    for cluster_label, members_frame in core_assignments.groupby(
        "cluster_label", sort=True
    ):
        cluster_label = int(cluster_label)
        members = sorted(members_frame["protein_id"].astype(str))
        graph = nx.Graph()
        graph.add_nodes_from(members)
        member_set = set(members)
        cluster_pairs = within.loc[
            within["pair_left"].isin(member_set)
            & within["pair_right"].isin(member_set)
        ]
        graph.add_edges_from(
            cluster_pairs[["pair_left", "pair_right"]].itertuples(
                index=False, name=None
            )
        )
        components = [sorted(component) for component in nx.connected_components(graph)]
        components.sort(key=lambda component: (-len(component), component[0]))
        component_sizes = [len(component) for component in components]
        cluster_name = cluster_display(cluster_label)
        divided = len(components) > 1

        cluster_rows.append(
            {
                "cluster_label": cluster_label,
                "cluster_name": cluster_name,
                "hdbscan_cluster_size": len(members),
                "mmseqs_subclusters": len(components),
                "subcluster_sizes": ";".join(map(str, component_sizes)),
                "division_supported": divided,
                "passing_within_cluster_pairs": int(len(cluster_pairs)),
                "possible_within_cluster_pairs": len(members) * (len(members) - 1) // 2,
            }
        )

        for component_index, component in enumerate(components, start=1):
            component_id = f"{cluster_name}.S{component_index}"
            component_set = set(component)
            component_pairs = cluster_pairs.loc[
                cluster_pairs["pair_left"].isin(component_set)
                & cluster_pairs["pair_right"].isin(component_set)
            ]
            possible_pairs = len(component) * (len(component) - 1) // 2
            component_rows.append(
                {
                    "cluster_label": cluster_label,
                    "cluster_name": cluster_name,
                    "hdbscan_cluster_size": len(members),
                    "mmseqs_subcluster": component_id,
                    "subcluster_index": component_index,
                    "subcluster_size": len(component),
                    "subclusters_in_hdbscan_cluster": len(components),
                    "division_supported": divided,
                    "passing_pairs_within_subcluster": int(len(component_pairs)),
                    "possible_pairs_within_subcluster": possible_pairs,
                    "pair_density_within_subcluster": (
                        len(component_pairs) / possible_pairs if possible_pairs else 0.0
                    ),
                }
            )
            for protein_id in component:
                detail_rows.append(
                    {
                        "protein_id": protein_id,
                        "cluster_label": cluster_label,
                        "cluster_name": cluster_name,
                        "hdbscan_cluster_size": len(members),
                        "mmseqs_subcluster": component_id,
                        "subcluster_index": component_index,
                        "subcluster_size": len(component),
                        "subclusters_in_hdbscan_cluster": len(components),
                        "division_supported": divided,
                    }
                )

    detail = pd.DataFrame(detail_rows).sort_values(
        ["cluster_label", "subcluster_index", "protein_id"]
    )
    component_summary = pd.DataFrame(component_rows).sort_values(
        ["cluster_label", "subcluster_index"]
    )
    cluster_summary = pd.DataFrame(cluster_rows).sort_values("cluster_label")
    return detail, component_summary, cluster_summary


def summarise_cluster_pairs(
    passing: pd.DataFrame,
    assignments: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    core = assignments.loc[~assignments["is_noise"].astype(bool)].copy()
    sizes = core.groupby("cluster_label").size().astype(int).to_dict()
    cross = passing.loc[passing["pair_relation"] == "cluster_merge"].copy()
    if cross.empty:
        return pd.DataFrame(
            columns=[
                "cluster_a", "cluster_b", "cluster_a_name", "cluster_b_name",
                "size_a", "size_b", "possible_pairs", "passing_pairs",
                "pair_density", "mean_passing_partners_per_member_a",
                "mean_passing_partners_per_member_b", "linked_members_a",
                "linked_members_b", "linked_fraction_a", "linked_fraction_b",
                "balanced_member_support",
                "mean_identity", "max_identity", "mean_shorter_coverage",
                "min_shorter_coverage", "candidate_merge",
            ]
        )
    rows: list[dict[str, object]] = []
    for _, row in cross.iterrows():
        left_cluster = int(row["left_cluster"])
        right_cluster = int(row["right_cluster"])
        if left_cluster <= right_cluster:
            row_a, row_b = left_cluster, right_cluster
            member_a, member_b = row["pair_left"], row["pair_right"]
        else:
            row_a, row_b = right_cluster, left_cluster
            member_a, member_b = row["pair_right"], row["pair_left"]
        rows.append(
            {
                "cluster_a": row_a,
                "cluster_b": row_b,
                "member_a": member_a,
                "member_b": member_b,
                "pident": float(row["pident"]),
                "shorter_coverage": float(row["shorter_coverage"]),
            }
        )
    links = pd.DataFrame(rows)
    summaries: list[dict[str, object]] = []
    for (cluster_a, cluster_b), group in links.groupby(["cluster_a", "cluster_b"], sort=True):
        linked_a = int(group["member_a"].nunique())
        linked_b = int(group["member_b"].nunique())
        size_a, size_b = int(sizes[cluster_a]), int(sizes[cluster_b])
        fraction_a, fraction_b = linked_a / size_a, linked_b / size_b
        passing_pairs = int(len(group))
        possible_pairs = size_a * size_b
        candidate = (
            linked_a >= args.min_linked_members_per_side
            and linked_b >= args.min_linked_members_per_side
            and fraction_a >= args.min_linked_fraction_per_side
            and fraction_b >= args.min_linked_fraction_per_side
        )
        summaries.append(
            {
                "cluster_a": cluster_a,
                "cluster_b": cluster_b,
                "cluster_a_name": cluster_display(cluster_a),
                "cluster_b_name": cluster_display(cluster_b),
                "size_a": size_a,
                "size_b": size_b,
                "possible_pairs": possible_pairs,
                "passing_pairs": passing_pairs,
                "pair_density": passing_pairs / possible_pairs,
                "mean_passing_partners_per_member_a": passing_pairs / size_a,
                "mean_passing_partners_per_member_b": passing_pairs / size_b,
                "linked_members_a": linked_a,
                "linked_members_b": linked_b,
                "linked_fraction_a": fraction_a,
                "linked_fraction_b": fraction_b,
                "balanced_member_support": balanced_member_support(
                    fraction_a, fraction_b
                ),
                "mean_identity": float(group["pident"].mean()),
                "max_identity": float(group["pident"].max()),
                "mean_shorter_coverage": float(group["shorter_coverage"].mean()),
                "min_shorter_coverage": float(group["shorter_coverage"].min()),
                "candidate_merge": bool(candidate),
            }
        )
    return pd.DataFrame(summaries)


def summarise_noise_expansions(
    passing: pd.DataFrame,
    assignments: pd.DataFrame,
    mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize core-to-noise links and distinguish unique from ambiguous expansion."""
    metadata = assignments.set_index("protein_id")[["cluster_label", "is_noise"]]
    cluster_to_group = mapping.set_index("cluster_label")["mmseqs_merge_group"].to_dict()
    expansion_pairs = passing.loc[
        passing["pair_relation"] == "cluster_expansion"
    ].copy()
    oriented: list[dict[str, object]] = []
    for row in expansion_pairs.itertuples():
        left_noise = bool(metadata.at[row.pair_left, "is_noise"])
        noise_id = row.pair_left if left_noise else row.pair_right
        core_id = row.pair_right if left_noise else row.pair_left
        core_cluster = int(metadata.at[core_id, "cluster_label"])
        oriented.append(
            {
                "noise_protein_id": noise_id,
                "core_protein_id": core_id,
                "core_cluster_label": core_cluster,
                "core_cluster_name": cluster_display(core_cluster),
                "target_merge_group": cluster_to_group[core_cluster],
                "pident": float(row.pident),
                "shorter_coverage": float(row.shorter_coverage),
                "bits": float(row.bits),
            }
        )
    detail_columns = [
        "noise_protein_id", "core_cluster_label", "core_cluster_name",
        "target_merge_group", "core_cluster_size", "passing_pairs",
        "linked_core_members", "linked_core_fraction",
        "mean_identity", "maximum_identity", "mean_shorter_coverage",
        "minimum_shorter_coverage",
    ]
    if oriented:
        oriented_frame = pd.DataFrame(oriented)
        details: list[dict[str, object]] = []
        for (noise_id, core_cluster), group in oriented_frame.groupby(
            ["noise_protein_id", "core_cluster_label"], sort=True
        ):
            core_cluster_size = int(
                (
                    (~assignments["is_noise"].astype(bool))
                    & (assignments["cluster_label"].astype(int) == int(core_cluster))
                ).sum()
            )
            linked_core_members = int(group["core_protein_id"].nunique())
            details.append(
                {
                    "noise_protein_id": noise_id,
                    "core_cluster_label": int(core_cluster),
                    "core_cluster_name": cluster_display(int(core_cluster)),
                    "target_merge_group": cluster_to_group[int(core_cluster)],
                    "core_cluster_size": core_cluster_size,
                    "passing_pairs": int(len(group)),
                    "linked_core_members": linked_core_members,
                    "linked_core_fraction": linked_core_members / core_cluster_size,
                    "mean_identity": float(group["pident"].mean()),
                    "maximum_identity": float(group["pident"].max()),
                    "mean_shorter_coverage": float(group["shorter_coverage"].mean()),
                    "minimum_shorter_coverage": float(group["shorter_coverage"].min()),
                }
            )
        support = pd.DataFrame(details, columns=detail_columns)
    else:
        support = pd.DataFrame(columns=detail_columns)

    noise_ids = sorted(
        assignments.loc[assignments["is_noise"].astype(bool), "protein_id"].astype(str)
    )
    node_names = {protein_id: f"N{index:02d}" for index, protein_id in enumerate(noise_ids, 1)}
    summaries: list[dict[str, object]] = []
    for protein_id in noise_ids:
        linked = support.loc[support["noise_protein_id"] == protein_id]
        clusters = sorted(linked["core_cluster_name"].astype(str).unique())
        groups = sorted(linked["target_merge_group"].astype(str).unique())
        if len(groups) == 1:
            status = "unique_expansion"
            assigned_group = groups[0]
        elif len(groups) > 1:
            status = "ambiguous_expansion"
            assigned_group = ""
        else:
            status = "unlinked_noise"
            assigned_group = ""
        summaries.append(
            {
                "noise_node": node_names[protein_id],
                "noise_protein_id": protein_id,
                "expansion_status": status,
                "linked_core_clusters": ";".join(clusters),
                "linked_merge_groups": ";".join(groups),
                "assigned_merge_group": assigned_group,
                "passing_core_pairs": int(linked["passing_pairs"].sum()) if len(linked) else 0,
                "linked_core_members": int(linked["linked_core_members"].sum()) if len(linked) else 0,
            }
        )
    return support, pd.DataFrame(summaries)


def make_merge_mapping(
    assignments: pd.DataFrame, pair_summary: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = sorted(assignments["cluster_label"].astype(int).unique())
    union_find = UnionFind(labels)
    if not pair_summary.empty:
        for row in pair_summary.loc[pair_summary["candidate_merge"]].itertuples():
            union_find.union(int(row.cluster_a), int(row.cluster_b))
    components: dict[int, list[int]] = defaultdict(list)
    for label in labels:
        components[union_find.find(label)].append(label)
    ordered_components = sorted(components.values(), key=lambda values: (min(values), values))
    old_to_group: dict[int, str] = {}
    rows: list[dict[str, object]] = []
    for index, members in enumerate(ordered_components, start=1):
        group = f"M{index:02d}"
        component_size = int(assignments["cluster_label"].isin(members).sum())
        for label in members:
            old_to_group[label] = group
            rows.append(
                {
                    "cluster_label": label,
                    "cluster_name": cluster_display(label),
                    "mmseqs_merge_group": group,
                    "clusters_in_group": len(members),
                    "proteins_in_group": component_size,
                }
            )
    mapping = pd.DataFrame(rows)
    merged = assignments.copy()
    merged["hdbscan_cluster_name"] = merged["cluster_label"].astype(int).map(cluster_display)
    merged["mmseqs_merge_group"] = merged["cluster_label"].astype(int).map(old_to_group)
    return mapping, merged


def plot_pair_scatter(
    alignments: pd.DataFrame,
    args: argparse.Namespace,
    hd_type: str,
    path: Path,
) -> None:
    data = alignments.copy()
    fig, ax = plt.subplots(figsize=(9.5, 7.0), constrained_layout=True)
    styles = {
        "within_cluster": ("#2878B5", "o", "within HDBSCAN cluster"),
        "cluster_merge": ("#D55E00", "s", "between cluster cores: potential merge"),
        "cluster_expansion": ("#009E73", "^", "cluster core to noise: potential expansion"),
        "noise_to_noise": ("#777777", "x", "between noise proteins"),
    }
    for relation, (color, marker, label) in styles.items():
        subset = data.loc[data["pair_relation"] == relation]
        if subset.empty:
            continue
        ax.scatter(
            subset["shorter_coverage"] * 100.0,
            subset["pident"],
            s=18 if relation == "within_cluster" else 30,
            alpha=0.42 if relation == "within_cluster" else 0.78,
            color=color,
            marker=marker,
            edgecolor="black" if marker not in {"x", "+"} else None,
            linewidth=0.35 if marker not in {"x", "+"} else 0.8,
            label=f"{label} (n={len(subset):,})",
        )
    ax.axvline(args.min_shorter_coverage * 100.0, color="#333333", linestyle="--", linewidth=1.3)
    ax.axhline(args.min_identity * 100.0, color="#333333", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Aligned coverage of shorter protein (%)")
    ax.set_ylabel("MMseqs sequence identity (%)")
    ax.set_title(f"{hd_type}: all unique MMseqs matches (n={len(data):,})")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_merge_matrix(
    assignments: pd.DataFrame,
    pair_summary: pd.DataFrame,
    hd_type: str,
    path: Path,
) -> None:
    labels = sorted(assignments["cluster_label"].astype(int).unique())
    lookup = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    candidates: set[tuple[int, int]] = set()
    for row in pair_summary.itertuples():
        left, right = lookup[int(row.cluster_a)], lookup[int(row.cluster_b)]
        matrix[left, right] = matrix[right, left] = int(row.passing_pairs)
        if bool(row.candidate_merge):
            candidates.add((min(left, right), max(left, right)))
    masked = np.ma.masked_where(matrix == 0, matrix)
    size = max(9.0, 0.52 * len(labels) + 3.0)
    fig, ax = plt.subplots(figsize=(size, size), constrained_layout=True)
    image = ax.imshow(masked, cmap="YlOrRd", interpolation="none")
    ticks = [cluster_display(label) for label in labels]
    ax.set_xticks(range(len(labels)), ticks, rotation=90)
    ax.set_yticks(range(len(labels)), ticks)
    ax.set_xlabel("HDBSCAN cluster")
    ax.set_ylabel("HDBSCAN cluster")
    ax.set_title(
        f"{hd_type}: passing cross-cluster sequence pairs\n"
        "bold boxes are exploratory merge links"
    )
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            count = matrix[left, right]
            if count:
                ax.text(right, left, str(count), ha="center", va="center", fontsize=8)
                ax.text(left, right, str(count), ha="center", va="center", fontsize=8)
            if (left, right) in candidates:
                for x, y in ((right, left), (left, right)):
                    ax.add_patch(
                        plt.Rectangle(
                            (x - 0.5, y - 0.5), 1, 1, fill=False,
                            edgecolor="#2C3E50", linewidth=2.0,
                        )
                    )
    if matrix.max() > 0:
        fig.colorbar(image, ax=ax, shrink=0.72, label="Passing protein pairs")
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_merge_overview(
    core_assignments: pd.DataFrame,
    pair_summary: pd.DataFrame,
    mapping: pd.DataFrame,
    merged_core: pd.DataFrame,
    expansion_support: pd.DataFrame,
    noise_summary: pd.DataFrame,
    subcluster_summary: pd.DataFrame,
    args: argparse.Namespace,
    hd_type: str,
    path: Path,
) -> None:
    labels = sorted(core_assignments["cluster_label"].astype(int).unique())
    sizes = core_assignments.groupby("cluster_label").size().reindex(labels).astype(int)
    graph = nx.Graph()
    for label in labels:
        graph.add_node(f"cluster_{label}", size=int(sizes[label]), node_kind="cluster")
    for row in pair_summary.itertuples():
        graph.add_edge(
            f"cluster_{int(row.cluster_a)}",
            f"cluster_{int(row.cluster_b)}",
            raw_pairs=int(row.passing_pairs),
            normalized_support=float(row.balanced_member_support),
            pair_density=float(row.pair_density),
            linked_a=int(row.linked_members_a),
            linked_b=int(row.linked_members_b),
            size_a=int(row.size_a),
            size_b=int(row.size_b),
            edge_kind="merge" if bool(row.candidate_merge) else "weak_merge",
        )
    noise_to_node = noise_summary.set_index("noise_protein_id")["noise_node"].to_dict()
    noise_to_status = noise_summary.set_index("noise_protein_id")["expansion_status"].to_dict()
    for row in noise_summary.itertuples():
        graph.add_node(row.noise_node, size=1, node_kind="noise")
    for row in expansion_support.itertuples():
        graph.add_edge(
            noise_to_node[row.noise_protein_id],
            f"cluster_{int(row.core_cluster_label)}",
            raw_pairs=int(row.passing_pairs),
            normalized_support=float(row.linked_core_fraction),
            linked_core_members=int(row.linked_core_members),
            core_cluster_size=int(row.core_cluster_size),
            edge_kind=noise_to_status[row.noise_protein_id],
        )
    divided_subclusters = subcluster_summary.loc[
        subcluster_summary["subclusters_in_hdbscan_cluster"].astype(int) > 1
    ].copy()
    for row in divided_subclusters.itertuples():
        node = f"sub_{int(row.cluster_label)}_{int(row.subcluster_index)}"
        graph.add_node(
            node,
            size=int(row.subcluster_size),
            node_kind="subcluster",
            parent_cluster=int(row.cluster_label),
            subcluster_index=int(row.subcluster_index),
            subclusters_in_parent=int(row.subclusters_in_hdbscan_cluster),
        )
        graph.add_edge(
            f"cluster_{int(row.cluster_label)}",
            node,
            edge_kind="division",
        )
    fig = plt.figure(figsize=(21, 7.8), constrained_layout=True)
    axes = fig.subplots(1, 3, width_ratios=[1.1, 1.75, 1.0])

    names = [cluster_display(label) for label in labels]
    axes[0].bar(names, sizes.values, color="#4C78A8", edgecolor="black", linewidth=0.6)
    axes[0].tick_params(axis="x", rotation=90)
    axes[0].set_ylabel("Proteins")
    axes[0].set_title(f"Original HDBSCAN clusters (k={len(labels)})")
    axes[0].grid(axis="y", alpha=0.18)

    group_names = sorted(mapping["mmseqs_merge_group"].unique())
    palette = plt.get_cmap("tab20")
    group_to_color = {group: palette(index % 20) for index, group in enumerate(group_names)}
    old_to_group = mapping.set_index("cluster_label")["mmseqs_merge_group"].to_dict()
    cluster_nodes = [node for node, data in graph.nodes(data=True) if data["node_kind"] == "cluster"]
    subcluster_nodes = [
        node for node, data in graph.nodes(data=True)
        if data["node_kind"] == "subcluster"
    ]
    noise_nodes = [node for node, data in graph.nodes(data=True) if data["node_kind"] == "noise"]
    # Parents occupy the outer ring. Their MMseqs-connected components branch
    # radially inward, with a small deterministic angular spread when a parent
    # divides into multiple components. Noise remains outside the parent ring.
    positions: dict[str, np.ndarray] = {}
    label_angles: dict[int, float] = {}
    sector = 2.0 * math.pi / max(len(labels), 1)
    for index, label in enumerate(labels):
        angle = math.pi / 2.0 - index * sector
        label_angles[label] = angle
        positions[f"cluster_{label}"] = np.array(
            [1.03 * math.cos(angle), 1.03 * math.sin(angle)]
        )
        rows = divided_subclusters.loc[
            divided_subclusters["cluster_label"].astype(int) == label
        ].sort_values("subcluster_index")
        child_count = len(rows)
        if child_count == 0:
            continue
        # A broad inward fan keeps the labels of 3--4 small components legible.
        # Because only genuinely divided parents receive children, using most
        # of the parent's angular sector does not clutter unsplit neighbours.
        max_spread = min(0.75 * sector, 0.38)
        offsets = (
            np.linspace(-max_spread, max_spread, child_count)
            if child_count > 1
            else np.array([0.0])
        )
        for offset, row in zip(offsets, rows.itertuples()):
            child_angle = angle + float(offset)
            child = f"sub_{label}_{int(row.subcluster_index)}"
            positions[child] = np.array(
                [0.59 * math.cos(child_angle), 0.59 * math.sin(child_angle)]
            )
    if noise_nodes:
        noise_sector = 2.0 * math.pi / len(noise_nodes)
        for index, node in enumerate(sorted(noise_nodes)):
            angle = math.pi / 2.0 - (index + 0.5) * noise_sector
            positions[node] = np.array(
                [1.38 * math.cos(angle), 1.38 * math.sin(angle)]
            )
    division_edges = [
        (left, right)
        for left, right, data in graph.edges(data=True)
        if data["edge_kind"] == "division"
    ]
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=division_edges,
        ax=axes[1],
        width=1.25,
        edge_color="#355C7D",
        alpha=0.72,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=subcluster_nodes,
        ax=axes[1],
        node_size=[95 + 24 * graph.nodes[node]["size"] for node in subcluster_nodes],
        node_color=[
            group_to_color[old_to_group[graph.nodes[node]["parent_cluster"]]]
            for node in subcluster_nodes
        ],
        node_shape="o",
        edgecolors="#243447",
        linewidths=1.0,
        alpha=0.92,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=cluster_nodes,
        ax=axes[1],
        node_size=[260 + 20 * graph.nodes[node]["size"] for node in cluster_nodes],
        node_color=[
            group_to_color[old_to_group[int(node.split("_")[1])]]
            for node in cluster_nodes
        ],
        edgecolors="black",
        linewidths=0.8,
    )
    if noise_nodes:
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=noise_nodes,
            ax=axes[1],
            node_size=180,
            node_color="#BDBDBD",
            node_shape="D",
            edgecolors="black",
            linewidths=0.8,
        )
    edge_styles = {
        "merge": ("#D55E00", "solid"),
        "weak_merge": ("#7F8C8D", "dotted"),
        "unique_expansion": ("#009E73", "dashed"),
        "ambiguous_expansion": ("#CC79A7", "dotted"),
    }
    for edge_kind, (edge_color, edge_style) in edge_styles.items():
        selected_edges = [
            (left, right)
            for left, right, data in graph.edges(data=True)
            if data["edge_kind"] == edge_kind
        ]
        if not selected_edges:
            continue
        edge_support = [
            graph[left][right]["normalized_support"] for left, right in selected_edges
        ]
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=selected_edges,
            ax=axes[1],
            width=[0.9 + 3.1 * math.sqrt(support) for support in edge_support],
            edge_color=edge_color,
            style=edge_style,
            alpha=0.78,
        )
    # Place compact core-edge labels just off the line. A white text halo keeps
    # them legible without the opaque rectangular boxes that previously hid
    # neighbouring edges and nodes.
    for left, right, data in graph.edges(data=True):
        if data["edge_kind"] not in {"merge", "weak_merge"}:
            continue
        start, end = positions[left], positions[right]
        midpoint = (start + end) / 2.0
        delta = end - start
        length = float(np.linalg.norm(delta))
        normal = np.array([-delta[1], delta[0]]) / length if length else np.zeros(2)
        label_position = midpoint + 0.045 * normal
        axes[1].text(
            label_position[0],
            label_position[1],
            f"S={data['normalized_support']:.0%} · D={data['pair_density']:.1%}",
            ha="center",
            va="center",
            fontsize=7,
            color="#202020",
            zorder=10,
            path_effects=[
                path_effects.Stroke(linewidth=2.8, foreground="white"),
                path_effects.Normal(),
            ],
        )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={
            **{f"cluster_{label}": cluster_display(label) for label in labels},
            **{node: node for node in noise_nodes},
        },
        ax=axes[1],
        font_size=8,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={
            node: (
                f"S{graph.nodes[node]['subcluster_index']}\n"
                f"n={graph.nodes[node]['size']}"
            )
            for node in subcluster_nodes
        },
        ax=axes[1],
        font_size=6,
    )
    if args.division_audit:
        middle_title = (
            f"MMseqs-supported outcomes; inward branches = "
            f"{args.min_identity:.0%}/{args.min_shorter_coverage:.0%} subdivisions\n"
            "only divided parents branch; child-node area scales with proteins\n"
        )
    else:
        middle_title = "MMseqs-supported merge and expansion outcomes\n"
    axes[1].set_title(
        middle_title
        + "orange=merge; gray=weak bridge; green=unique expansion; magenta=ambiguous\n"
        + "Core edges show normalized member support (S) and pair density (D)"
    )
    axes[1].set_aspect("equal")
    axes[1].axis("off")

    merged_sizes = merged_core.groupby("mmseqs_merge_group").size().sort_index()
    unique_noise = noise_summary.loc[
        noise_summary["expansion_status"] == "unique_expansion"
    ].groupby("assigned_merge_group").size().reindex(merged_sizes.index, fill_value=0)
    axes[2].bar(
        merged_sizes.index, merged_sizes.values,
        color=[group_to_color[group] for group in merged_sizes.index],
        edgecolor="black",
        linewidth=0.6, label="cluster-core proteins",
    )
    axes[2].bar(
        merged_sizes.index, unique_noise.values, bottom=merged_sizes.values,
        color="#56B4E9", edgecolor="black", linewidth=0.6, hatch="//",
        label="uniquely supported noise expansion",
    )
    axes[2].tick_params(axis="x", rotation=90)
    axes[2].set_ylabel("Proteins")
    ambiguous = int((noise_summary["expansion_status"] == "ambiguous_expansion").sum())
    unlinked = int((noise_summary["expansion_status"] == "unlinked_noise").sum())
    axes[2].set_title(
        f"Exploratory groups after merge + expansion (k={len(merged_sizes)})\n"
        f"ambiguous noise={ambiguous}; unlinked noise={unlinked}"
    )
    axes[2].grid(axis="y", alpha=0.18)
    axes[2].legend(frameon=False, fontsize=8)
    audit_name = (
        "division/merge/expansion" if args.division_audit else "merge/expansion"
    )
    fig.suptitle(
        f"{hd_type} HDBSCAN-to-MMseqs {audit_name} audit "
        f"(core n={len(core_assignments)}, noise n={len(noise_summary)})\n"
        f"identity >= {args.min_identity:.0%}; shorter-protein coverage >= "
        f"{args.min_shorter_coverage:.0%}",
        fontsize=15,
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)


def process_hd_type(args: argparse.Namespace, hd_type: str) -> dict[str, object]:
    assignment_path = args.shards_root / hd_type / "clustering/cluster_assignments.tsv"
    if not assignment_path.is_file():
        raise FileNotFoundError(f"Missing HDBSCAN assignments for {hd_type}: {assignment_path}")
    all_assignments = pd.read_csv(assignment_path, sep="\t")
    required = {"protein_id", "input_fasta", "cluster_label", "is_noise"}
    missing_columns = required - set(all_assignments.columns)
    if missing_columns:
        raise ValueError(f"{assignment_path} lacks columns: {sorted(missing_columns)}")
    all_assignments["is_noise"] = all_assignments["is_noise"].astype(bool)
    all_assignments["cluster_label"] = pd.to_numeric(
        all_assignments["cluster_label"], errors="raise"
    ).astype(int)
    all_assignments = all_assignments.sort_values(
        ["is_noise", "cluster_label", "protein_id"]
    ).reset_index(drop=True)
    core_assignments = all_assignments.loc[~all_assignments["is_noise"]].copy()

    outdir = args.output_root / hd_type
    if outdir.exists() and args.overwrite:
        shutil.rmtree(outdir)
    if outdir.exists():
        raise FileExistsError(f"Output already exists (use --overwrite): {outdir}")
    outdir.mkdir(parents=True)
    input_dir, table_dir, plot_dir = outdir / "input", outdir / "tables", outdir / "plots"
    input_dir.mkdir()
    table_dir.mkdir()
    plot_dir.mkdir()

    selected_fasta = input_dir / f"{hd_type}.all_pre_homeodomain.faa"
    write_selected_fasta(all_assignments, selected_fasta)
    raw_tsv = table_dir / "mmseqs_raw_alignments.tsv"
    # DSS project storage is mounted noexec on compute nodes.  MMseqs writes and
    # executes a small workflow script in its scratch directory, so keep scratch
    # on node-local storage and copy only final tables into the project tree.
    scratch_parent = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")))
    scratch_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{hd_type}_mmseqs_", dir=scratch_parent) as scratch:
        run_mmseqs(args, selected_fasta, raw_tsv, Path(scratch))
    alignments = classify_pair_relations(
        load_unique_alignments(raw_tsv), all_assignments
    )
    passing = alignments.loc[
        (alignments["pident"] >= args.min_identity * 100.0)
        & (alignments["shorter_coverage"] >= args.min_shorter_coverage)
    ].copy()
    alignments.to_csv(table_dir / "mmseqs_unique_alignments.tsv", sep="\t", index=False)
    passing.to_csv(table_dir / "mmseqs_passing_pairs.tsv", sep="\t", index=False)

    if args.division_audit:
        subcluster_assignments, subcluster_summary, division_summary = (
            build_mmseqs_subclusters(passing, core_assignments)
        )
    else:
        subcluster_assignments = pd.DataFrame()
        subcluster_summary = pd.DataFrame(
            columns=[
                "cluster_label", "subcluster_index", "subcluster_size",
                "subclusters_in_hdbscan_cluster",
            ]
        )
        division_summary = pd.DataFrame(columns=["division_supported"])
    pair_summary = summarise_cluster_pairs(passing, all_assignments, args)
    mapping, merged_core = make_merge_mapping(core_assignments, pair_summary)
    expansion_support, noise_summary = summarise_noise_expansions(
        passing, all_assignments, mapping
    )
    augmented = all_assignments.copy()
    core_group = merged_core.set_index("protein_id")["mmseqs_merge_group"].to_dict()
    noise_group = noise_summary.set_index("noise_protein_id")[
        "assigned_merge_group"
    ].to_dict()
    noise_status = noise_summary.set_index("noise_protein_id")[
        "expansion_status"
    ].to_dict()
    augmented["hdbscan_cluster_name"] = np.where(
        augmented["is_noise"],
        "noise",
        augmented["cluster_label"].map(cluster_display),
    )
    augmented["mmseqs_merge_group"] = augmented["protein_id"].map(core_group).fillna(
        augmented["protein_id"].map(noise_group)
    )
    augmented["mmseqs_outcome"] = np.where(
        augmented["is_noise"],
        augmented["protein_id"].map(noise_status),
        "cluster_core",
    )
    if args.division_audit:
        subcluster_lookup = subcluster_assignments.set_index("protein_id")
        for column in (
            "mmseqs_subcluster",
            "subcluster_index",
            "subcluster_size",
            "subclusters_in_hdbscan_cluster",
            "division_supported",
        ):
            augmented[column] = augmented["protein_id"].map(subcluster_lookup[column])
    pair_summary.to_csv(table_dir / "hdbscan_cluster_pair_support.tsv", sep="\t", index=False)
    mapping.to_csv(table_dir / "hdbscan_to_mmseqs_merge_groups.tsv", sep="\t", index=False)
    expansion_support.to_csv(
        table_dir / "noise_to_cluster_expansion_support.tsv", sep="\t", index=False
    )
    noise_summary.to_csv(
        table_dir / "noise_expansion_outcomes.tsv", sep="\t", index=False
    )
    augmented.to_csv(
        table_dir / "protein_merge_expansion_audit.tsv", sep="\t", index=False
    )
    # Drop-in input for allele definition.  Core proteins use the deterministic
    # Mxx merge group; only uniquely supported noise expansions are promoted
    # into that group. Ambiguous and unlinked noise retain their original noise
    # label. Original HDBSCAN state remains in explicit provenance columns.
    allele_assignments = augmented.copy()
    allele_assignments["hdbscan_cluster_label"] = allele_assignments[
        "cluster_label"
    ]
    allele_assignments["hdbscan_is_noise"] = allele_assignments["is_noise"]
    promoted = allele_assignments["mmseqs_outcome"] == "unique_expansion"
    allele_eligible = ~allele_assignments["is_noise"].astype(bool) | promoted
    allele_assignments["cluster_label"] = np.where(
        allele_eligible,
        allele_assignments["mmseqs_merge_group"],
        allele_assignments["hdbscan_cluster_label"],
    )
    allele_assignments["is_noise"] = ~allele_eligible
    if allele_assignments.loc[allele_eligible, "cluster_label"].isna().any():
        missing = allele_assignments.loc[
            allele_eligible & allele_assignments["cluster_label"].isna(),
            "protein_id",
        ].astype(str).tolist()
        raise ValueError(
            "Allele-eligible proteins lack an MMseqs merge group: "
            + ", ".join(missing[:5])
        )
    allele_assignments.to_csv(
        table_dir / "allele_definition_cluster_assignments.tsv",
        sep="\t",
        index=False,
    )
    if args.division_audit:
        subcluster_assignments.to_csv(
            table_dir / "protein_mmseqs_subcluster_assignments.tsv", sep="\t", index=False
        )
        subcluster_summary.to_csv(
            table_dir / "hdbscan_mmseqs_subcluster_summary.tsv", sep="\t", index=False
        )
        division_summary.to_csv(
            table_dir / "hdbscan_cluster_division_summary.tsv", sep="\t", index=False
        )
    all_assignments.to_csv(
        table_dir / "all_input_assignments.tsv", sep="\t", index=False
    )

    plot_pair_scatter(
        alignments, args, hd_type, plot_dir / "identity_vs_shorter_coverage.png"
    )
    plot_merge_matrix(
        core_assignments, pair_summary, hd_type, plot_dir / "cross_cluster_pair_counts.png"
    )
    plot_merge_overview(
        core_assignments,
        pair_summary,
        mapping,
        merged_core,
        expansion_support,
        noise_summary,
        subcluster_summary,
        args,
        hd_type,
        plot_dir / "hdbscan_mmseqs_merge_overview.png",
    )
    summary = {
        "hd_type": hd_type,
        "input_assignment_path": str(assignment_path.resolve()),
        "total_proteins": int(len(all_assignments)),
        "cluster_core_proteins": int(len(core_assignments)),
        "hdbscan_noise_tested_for_expansion": int(all_assignments["is_noise"].sum()),
        "original_hdbscan_clusters": int(core_assignments["cluster_label"].nunique()),
        "division_audit_enabled": bool(args.division_audit),
        "unique_mmseqs_matches": int(len(alignments)),
        "passing_sequence_pairs": int(len(passing)),
        "passing_within_cluster_pairs": int(
            (passing["pair_relation"] == "within_cluster").sum()
        ),
        "passing_cluster_merge_pairs": int(
            (passing["pair_relation"] == "cluster_merge").sum()
        ),
        "passing_cluster_expansion_pairs": int(
            (passing["pair_relation"] == "cluster_expansion").sum()
        ),
        "passing_noise_to_noise_pairs": int(
            (passing["pair_relation"] == "noise_to_noise").sum()
        ),
        "candidate_cluster_links": int(pair_summary["candidate_merge"].sum())
        if not pair_summary.empty
        else 0,
        "exploratory_merge_groups": int(mapping["mmseqs_merge_group"].nunique()),
        "unique_noise_expansions": int(
            (noise_summary["expansion_status"] == "unique_expansion").sum()
        ),
        "ambiguous_noise_expansions": int(
            (noise_summary["expansion_status"] == "ambiguous_expansion").sum()
        ),
        "unlinked_noise": int(
            (noise_summary["expansion_status"] == "unlinked_noise").sum()
        ),
        "thresholds": {
            "minimum_sequence_identity": args.min_identity,
            "minimum_aligned_coverage_of_shorter_protein": args.min_shorter_coverage,
            "minimum_linked_members_per_side": args.min_linked_members_per_side,
            "minimum_linked_fraction_per_side": args.min_linked_fraction_per_side,
            "mmseqs_prefilter_mode": args.prefilter_mode,
            "mmseqs_sensitivity": args.sensitivity,
        },
        "interpretation": (
            "Exploratory audit on existing HDBSCAN assignments. Core-to-core "
            "links form single-linkage merge groups; core-to-noise links are "
            "reported separately as unique, ambiguous, or unlinked expansions. "
            + (
                "Within each HDBSCAN core, disconnected components of the passing "
                "MMseqs pair graph are reported as conservative division support. "
                if args.division_audit else
                "Within-cluster division auditing is disabled for this run. "
            )
            + "This is not a replacement allele assignment."
        ),
    }
    if args.division_audit:
        summary.update(
            {
                "hdbscan_clusters_with_supported_division": int(
                    division_summary["division_supported"].sum()
                ),
                "mmseqs_within_cluster_subclusters": int(len(subcluster_summary)),
            }
        )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = [process_hd_type(args, hd_type) for hd_type in args.hd_types]
    (args.output_root / "run_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    for summary in summaries:
        division_text = (
            f"{summary['hdbscan_clusters_with_supported_division']} divided clusters; "
            if summary["division_audit_enabled"] else ""
        )
        print(
            f"{summary['hd_type']}: {summary['original_hdbscan_clusters']} HDBSCAN clusters -> "
            f"{summary['exploratory_merge_groups']} exploratory groups; "
            f"{summary['candidate_cluster_links']} merge links; "
            f"{division_text}"
            f"{summary['unique_noise_expansions']} unique expansions; "
            f"{summary['ambiguous_noise_expansions']} ambiguous expansions"
        )


if __name__ == "__main__":
    main()
