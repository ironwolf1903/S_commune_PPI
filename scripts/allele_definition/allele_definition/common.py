"""Shared errors, sorting, and deterministic output routing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class AlleleDefinitionError(ValueError):
    """Indicate invalid configuration, input, or output state."""


class ValidationFailed(AlleleDefinitionError):
    """Indicate completed auditing with blocking validation findings."""


def natural_key(value: str) -> tuple[Any, ...]:
    """Return a deterministic human/numeric sorting key."""
    return tuple(
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", str(value))
    )


def output_path(root: Path, filename: str) -> Path:
    """Route every named artifact to a stable semantic destination."""
    if filename.endswith(".faa"):
        folder = "sequences"
    elif filename.endswith((".png", ".pdf")):
        if "allele_support" in filename:
            folder = "plots/support"
        elif any(token in filename for token in (
            "cluster_sharing_circle", "cluster_prevalence",
            "balanced_jaccard_heatmap", "allele_cluster_bipartite",
            "cluster_ego_subgraphs",
        )):
            folder = "plots/patterns"
        else:
            folder = "plots/distances"
    elif filename.startswith(("run_", "allele_distance_provenance")):
        folder = "provenance"
    elif filename.startswith(("reference_", "cluster_id_")):
        folder = "tables/references"
    elif filename in {
        "validation_issues.tsv", "allele_assignment_alerts.tsv",
        "excluded_proteins.tsv",
    }:
        folder = "tables/audits"
    elif filename == "shared_cluster_edges.tsv":
        folder = "tables/relationships"
    elif filename.startswith(("allele_distance_", "allele_centroid")):
        folder = "tables/distances"
    else:
        folder = "tables/assignments"
    return root / folder / filename
