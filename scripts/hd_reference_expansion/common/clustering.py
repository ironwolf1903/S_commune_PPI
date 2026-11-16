"""MMseqs clustering plus conservative direct-to-anchor label transfer."""

from __future__ import annotations

import csv
import logging
import subprocess
from collections import defaultdict
from pathlib import Path

from hd_gene_prediction.common.fasta import safe_identifier

from .io_utils import write_fasta_atomic
from .models import CandidateProtein, GENE_TO_LOCUS_HD, ReferenceProtein

LOGGER = logging.getLogger("hd_reference_expansion.mmseqs")

CLUSTER_COLUMNS = (
    "locus", "cluster_id", "representative_id", "member_id", "member_type",
    "accession", "gene_label", "hd_assignment", "anchor_gene_labels",
)

ANNOTATION_COLUMNS = (
    "locus", "accession", "cluster_id", "anchor_gene_labels",
    "best_anchor_id", "best_anchor_gene", "identity", "query_coverage",
    "reference_coverage", "evalue", "bit_score", "hd_assignment",
    "annotation_status", "assigned_gene_label",
)


def _candidate_id(candidate: CandidateProtein) -> str:
    return "candidate__" + candidate.sequence_sha256[:20]


def _reference_id(reference: ReferenceProtein) -> str:
    return "reference__" + safe_identifier(reference.query_id)


def build_easy_cluster_command(
    executable: str, input_fasta: Path, prefix: Path, temporary: Path,
    rules: dict, cpus: int,
) -> list[str]:
    return [
        executable, "easy-cluster", str(input_fasta), str(prefix), str(temporary),
        "--min-seq-id", str(rules["minimum_sequence_identity"]),
        "-c", str(rules["coverage"]),
        "--cov-mode", str(rules["coverage_mode"]),
        "--cluster-mode", str(rules["cluster_mode"]),
        "-e", str(rules["evalue"]),
        "-s", str(rules["sensitivity"]),
        "--alignment-mode", "3",
        "--threads", str(cpus),
        "-v", "1",
    ]


def build_easy_search_command(
    executable: str, query_fasta: Path, reference_fasta: Path, output: Path,
    temporary: Path, rules: dict, cpus: int,
) -> list[str]:
    return [
        executable, "easy-search", str(query_fasta), str(reference_fasta),
        str(output), str(temporary),
        "--min-seq-id", str(rules["minimum_sequence_identity"]),
        "-c", str(rules["coverage"]),
        "--cov-mode", str(rules["coverage_mode"]),
        "-e", str(rules["evalue"]),
        "-s", str(rules["sensitivity"]),
        "--alignment-mode", "3",
        "--max-seqs", "1000",
        "--threads", str(cpus),
        "--format-output", "query,target,fident,qcov,tcov,evalue,bits",
        "-v", "1",
    ]


def _read_cluster_tsv(path: Path, expected: set[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_number}: malformed MMseqs cluster row")
            groups[fields[0]].append(fields[1])
    observed = [member for members in groups.values() for member in members]
    if set(observed) != expected or len(observed) != len(set(observed)):
        raise ValueError("MMseqs cluster output did not contain every input exactly once")
    return groups


def run_locus_clustering(
    locus: str, candidates: list[CandidateProtein], references: list[ReferenceProtein],
    executable: str, rules: dict, work_dir: Path, cpus: int,
) -> tuple[list[list[str]], list[dict[str, object]], list[dict[str, object]]]:
    """Cluster one locus and transfer a label only from a pure, direct anchor hit."""
    locus_dir = work_dir / locus
    locus_dir.mkdir(parents=True, exist_ok=True)
    candidate_by_id = {_candidate_id(item): item for item in candidates}
    reference_by_id = {_reference_id(item): item for item in references}
    all_fasta = locus_dir / "cluster_input.faa"
    candidate_fasta = locus_dir / "candidates.faa"
    reference_fasta = locus_dir / "references.faa"
    write_fasta_atomic(all_fasta, [
        *((identifier, "", item.sequence) for identifier, item in sorted(reference_by_id.items())),
        *((identifier, "", item.sequence) for identifier, item in sorted(candidate_by_id.items())),
    ])
    write_fasta_atomic(candidate_fasta, (
        (identifier, "", item.sequence) for identifier, item in sorted(candidate_by_id.items())
    ))
    write_fasta_atomic(reference_fasta, (
        (identifier, "", item.sequence) for identifier, item in sorted(reference_by_id.items())
    ))
    prefix = locus_dir / "clusters"
    cluster_command = build_easy_cluster_command(
        executable, all_fasta, prefix, locus_dir / "cluster_tmp", rules, cpus
    )
    subprocess.run(cluster_command, check=True)
    groups = _read_cluster_tsv(
        prefix.with_name(prefix.name + "_cluster.tsv"),
        set(candidate_by_id) | set(reference_by_id),
    )
    sorted_groups = sorted(groups.items(), key=lambda item: tuple(sorted(item[1])))
    cluster_rows: list[dict[str, object]] = []
    prefix_name = "AaC" if locus == "mat_Aa" else "AbC"
    for number, (representative, members) in enumerate(sorted_groups, 1):
        cluster_id = f"{prefix_name}{number:04d}"
        anchors = tuple(sorted({
            reference_by_id[member].gene_label for member in members if member in reference_by_id
        }))
        for member in sorted(members):
            if member in candidate_by_id:
                candidate = candidate_by_id[member]
                candidate.cluster_id = cluster_id
                candidate.anchor_gene_labels = anchors
                member_type, accession = "candidate", candidate.accession
                gene, hd_type = candidate.gene_label, candidate.hd_assignment
            else:
                reference = reference_by_id[member]
                member_type, accession = "reference", reference.query_id
                gene, hd_type = reference.gene_label, reference.hd_type
            cluster_rows.append({
                "locus": locus, "cluster_id": cluster_id,
                "representative_id": representative, "member_id": member,
                "member_type": member_type, "accession": accession,
                "gene_label": gene, "hd_assignment": hd_type,
                "anchor_gene_labels": ";".join(anchors),
            })
    if not candidate_by_id:
        return [cluster_command], cluster_rows, []
    search_output = locus_dir / "candidate_to_reference.tsv"
    search_command = build_easy_search_command(
        executable, candidate_fasta, reference_fasta, search_output,
        locus_dir / "search_tmp", rules, cpus,
    )
    subprocess.run(search_command, check=True)
    hits: dict[str, list[dict[str, object]]] = defaultdict(list)
    if search_output.is_file():
        with search_output.open(encoding="utf-8") as handle:
            for raw in handle:
                fields = raw.rstrip("\n").split("\t")
                if len(fields) != 7:
                    raise ValueError(f"Malformed MMseqs search row: {raw!r}")
                hits[fields[0]].append({
                    "target": fields[1], "identity": float(fields[2]),
                    "qcov": float(fields[3]), "tcov": float(fields[4]),
                    "evalue": float(fields[5]), "bits": float(fields[6]),
                })
    annotation_rows: list[dict[str, object]] = []
    for identifier, candidate in sorted(candidate_by_id.items()):
        qualified = [item for item in hits.get(identifier, ()) if (
            item["identity"] >= rules["minimum_sequence_identity"]
            and item["qcov"] >= rules["coverage"]
            and item["tcov"] >= rules["coverage"]
            and item["evalue"] <= rules["evalue"]
        )]
        qualified.sort(key=lambda item: (item["evalue"], -item["bits"], item["target"]))
        labels = tuple(sorted({reference_by_id[item["target"]].gene_label for item in qualified}))
        best = qualified[0] if qualified else None
        status = "no_direct_anchor_match"
        assigned = ""
        if len(labels) > 1:
            status = "conflicting_direct_anchor_labels"
        elif len(labels) == 1:
            label = labels[0]
            expected_locus, expected_hd = GENE_TO_LOCUS_HD[label]
            if expected_locus != locus:
                status = "anchor_locus_conflict"
            elif candidate.anchor_gene_labels != (label,):
                status = "cluster_not_single_anchor_label"
            elif candidate.hd_assignment != expected_hd:
                status = "full_length_hmm_conflict"
            else:
                status = "homology_inferred"
                assigned = label
                candidate.gene_label = label
        candidate.annotation_status = status
        annotation_rows.append({
            "locus": locus, "accession": candidate.accession,
            "cluster_id": candidate.cluster_id,
            "anchor_gene_labels": ";".join(candidate.anchor_gene_labels),
            "best_anchor_id": "" if best is None else reference_by_id[best["target"]].query_id,
            "best_anchor_gene": "" if best is None else reference_by_id[best["target"]].gene_label,
            "identity": "" if best is None else best["identity"],
            "query_coverage": "" if best is None else best["qcov"],
            "reference_coverage": "" if best is None else best["tcov"],
            "evalue": "" if best is None else best["evalue"],
            "bit_score": "" if best is None else best["bits"],
            "hd_assignment": candidate.hd_assignment,
            "annotation_status": status,
            "assigned_gene_label": assigned,
        })
    return [cluster_command, search_command], cluster_rows, annotation_rows


def finalize_library_eligibility(
    aa: list[CandidateProtein], ab: list[CandidateProtein], *,
    include_hd_only: bool, require_auxiliary: bool,
) -> None:
    by_hash: dict[str, list[CandidateProtein]] = defaultdict(list)
    for candidate in aa + ab:
        by_hash[candidate.sequence_sha256].append(candidate)
    for group in by_hash.values():
        labels = {item.gene_label for item in group if item.gene_label}
        for candidate in group:
            reasons: list[str] = []
            if not candidate.passes_similarity_filter:
                reasons.append("similarity_filter_failed")
            if candidate.hd_assignment == "HD_unk":
                reasons.append("hd_type_unresolved")
            if not candidate.gene_label and not include_hd_only:
                reasons.append("gene_label_unresolved")
            if len(labels) > 1:
                reasons.append("cross_locus_gene_label_conflict")
            elif len(group) > 1 and labels and candidate.gene_label not in labels:
                reasons.append("cross_locus_assigned_to_other_sublocus")
            elif len(group) > 1 and not labels:
                reasons.append("cross_locus_sublocus_unresolved")
            if require_auxiliary and candidate.auxiliary_status != "pass":
                reasons.append("expected_auxiliary_hmm_missing")
            candidate.library_exclusion_reasons = tuple(sorted(set(reasons)))
            candidate.library_eligible = not reasons
            if candidate.library_eligible:
                locus = "Aa" if candidate.locus == "mat_Aa" else "Ab"
                gene = candidate.gene_label or "gene_unk"
                candidate.renamed_id = safe_identifier(
                    f"Ext{locus}_{candidate.hd_assignment}_homology_inferred_{gene}_{candidate.accession}"
                )
