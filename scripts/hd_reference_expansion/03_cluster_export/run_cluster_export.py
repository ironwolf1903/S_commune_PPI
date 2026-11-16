#!/usr/bin/env python3
"""Stage 03: cluster by locus, transfer conservative labels, and export libraries."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json, atomic_write_text, configuration_hash, sha256_file, utc_timestamp,
)
from hd_reference_expansion.common.analysis import (  # noqa: E402
    AUDIT_COLUMNS, CROSS_COLUMNS, audit_row, mark_cross_locus, resolve_cross_locus_reviews,
)
from hd_reference_expansion.common.clustering import (  # noqa: E402
    ANNOTATION_COLUMNS, CLUSTER_COLUMNS, finalize_library_eligibility,
    run_locus_clustering,
)
from hd_reference_expansion.common.contracts import load_candidate_contract  # noqa: E402
from hd_reference_expansion.common.io_utils import (  # noqa: E402
    OutputLayout, read_references, write_fasta_atomic, write_tsv_atomic,
)
from hd_reference_expansion.common.models import CandidateProtein, ReferenceProtein  # noqa: E402
from hd_reference_expansion.common.plotting import plot_cluster_diagnostics  # noqa: E402
from hd_reference_expansion.common.stage_common import (  # noqa: E402
    PIPELINE_VERSION, cpu_count, create_stage_directories, file_entry,
    load_completed_manifest, public_config, resolve_executable, reusable_manifest,
    setup_logging, software_record, stage_has_artifacts, write_resolved,
)
from hd_reference_expansion.common.stage_config import LOCUS_NAMES, load_cluster_config  # noqa: E402

LOGGER = logging.getLogger("hd_reference_expansion.03_cluster_export")
STAGE = "03_cluster_export"
GUIDE = """# Stage 03: MMseqs annotation and library export

`tables/` contains the Aa/Ab clusters, direct curated-anchor searches, final
cross-locus review, and complete candidate manifest. `library/` contains both
additions-only and curated-plus-additions Miniprot FASTAs. `plots/` summarizes
cluster sizes and anchor composition. Stage-02 HMM results are never reranked.
"""
FINAL_COLUMNS = AUDIT_COLUMNS + (
    "hd_assignment", "full_hd1_score", "full_hd1_evalue", "full_hd1_valid",
    "full_hd2_score", "full_hd2_evalue", "full_hd2_valid", "cluster_id",
    "anchor_gene_labels", "gene_label", "annotation_status", "auxiliary_status",
    "auxiliary_flags", "library_eligible", "library_exclusion_reasons", "renamed_id",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    return result


def final_row(candidate: CandidateProtein) -> dict[str, object]:
    row = audit_row(candidate)
    row.update({
        "hd_assignment": candidate.hd_assignment,
        "full_hd1_score": "" if candidate.full_hd1_score is None else candidate.full_hd1_score,
        "full_hd1_evalue": "" if candidate.full_hd1_evalue is None else candidate.full_hd1_evalue,
        "full_hd1_valid": str(candidate.full_hd1_valid).lower(),
        "full_hd2_score": "" if candidate.full_hd2_score is None else candidate.full_hd2_score,
        "full_hd2_evalue": "" if candidate.full_hd2_evalue is None else candidate.full_hd2_evalue,
        "full_hd2_valid": str(candidate.full_hd2_valid).lower(),
        "cluster_id": candidate.cluster_id,
        "anchor_gene_labels": ";".join(candidate.anchor_gene_labels),
        "gene_label": candidate.gene_label,
        "annotation_status": candidate.annotation_status,
        "auxiliary_status": candidate.auxiliary_status,
        "auxiliary_flags": ";".join(candidate.auxiliary_flags),
        "library_eligible": str(candidate.library_eligible).lower(),
        "library_exclusion_reasons": ";".join(candidate.library_exclusion_reasons),
        "renamed_id": candidate.renamed_id,
    })
    return row


def library_records(
    references: Iterable[ReferenceProtein], candidates: Iterable[CandidateProtein],
):
    for reference in references:
        yield reference.query_id, "curated_reference=true", reference.sequence
    for candidate in sorted(candidates, key=lambda item: item.renamed_id):
        if candidate.library_eligible:
            yield (
                candidate.renamed_id,
                f"source_accession={candidate.accession} source_locus={candidate.locus} "
                f"gene={candidate.gene_label or 'unknown'} cluster={candidate.cluster_id} "
                "evidence=homology_inferred nonvoting_extended_reference=true",
                candidate.sequence,
            )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        config = load_cluster_config(config_path)
        upstream_path = Path(config["upstream"]["manifest"])
        upstream_manifest = load_completed_manifest(upstream_path, "02_filter_validate")
        upstream_root = upstream_path.parent
        contract_path = upstream_root / "candidate_contract.json"
        if not contract_path.is_file():
            raise FileNotFoundError(f"Stage-02 candidate contract is missing: {contract_path}")
        candidates_by_locus = load_candidate_contract(contract_path)
        stage_root = Path(config["output_root"]) / STAGE
        create_stage_directories(stage_root, ("tables", "plots", "library", "logs"))
        layout = OutputLayout(stage_root)
        log_path = setup_logging(config, stage_root, STAGE)
        resolved = stage_root / "config.resolved.yaml"
        guide = stage_root / "OUTPUTS.md"
        fingerprint = configuration_hash({
            "pipeline_version": PIPELINE_VERSION, "stage": STAGE,
            "config": public_config(config),
            "upstream_manifest_sha256": sha256_file(upstream_path),
            "candidate_contract_sha256": sha256_file(contract_path),
        })
        manifest_path = stage_root / "manifest.json"
        reused = reusable_manifest(manifest_path, fingerprint, config)
        if reused is not None:
            LOGGER.info("Reusing completed Stage 03: %s", manifest_path)
            return 0
        if stage_has_artifacts(
            stage_root,
            ("tables", "plots", "library", "config.resolved.yaml", "OUTPUTS.md"),
        ) and not config["execution"]["overwrite"]:
            raise FileExistsError(
                "Partial Stage-03 outputs exist without a reusable manifest; "
                "set execution.overwrite: true to replace them"
            )
        write_resolved(config, stage_root)
        atomic_write_text(guide, GUIDE)
        references = {
            locus: read_references(Path(config["inputs"][f"{locus}_references"]), locus)
            for locus in LOCUS_NAMES
        }
        cross_rows = mark_cross_locus(
            candidates_by_locus["mat_Aa"], candidates_by_locus["mat_Ab"]
        )
        mmseqs = resolve_executable(config["mmseqs"]["executable"], "mmseqs")
        config["mmseqs"]["executable"] = str(mmseqs)
        temporary_parent = os.environ.get("SLURM_TMPDIR")
        if temporary_parent and not Path(temporary_parent).is_dir():
            temporary_parent = None
        commands: list[list[str]] = []
        cluster_rows: list[dict[str, object]] = []
        annotation_rows: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory(prefix="hd_refexp_stage03_", dir=temporary_parent) as temporary:
            for locus in LOCUS_NAMES:
                filtered = [
                    item for item in candidates_by_locus[locus]
                    if item.passes_similarity_filter
                ]
                locus_commands, locus_clusters, locus_annotations = run_locus_clustering(
                    locus, filtered, references[locus], str(mmseqs),
                    config["mmseqs"][locus], Path(temporary), cpu_count(config),
                )
                commands.extend(locus_commands)
                cluster_rows.extend(locus_clusters)
                annotation_rows.extend(locus_annotations)
        finalize_library_eligibility(
            candidates_by_locus["mat_Aa"], candidates_by_locus["mat_Ab"],
            include_hd_only=config["library"]["include_hd_only_without_gene_label"],
            require_auxiliary=config["library"]["require_auxiliary_hmm_support"],
        )
        resolve_cross_locus_reviews(
            cross_rows, candidates_by_locus["mat_Aa"], candidates_by_locus["mat_Ab"]
        )
        lookup = {
            (item.locus, item.accession): item
            for locus in LOCUS_NAMES for item in candidates_by_locus[locus]
        }
        for row in cluster_rows:
            if row["member_type"] == "candidate":
                candidate = lookup[(str(row["locus"]), str(row["accession"]))]
                row["gene_label"] = candidate.gene_label
                row["hd_assignment"] = candidate.hd_assignment
        outputs: list[Path] = [resolved, guide]
        cluster_path = layout.tables / "mmseqs_clusters.tsv"
        annotation_path = layout.tables / "homology_annotations.tsv"
        cross_path = layout.tables / "cross_locus_review.tsv"
        final_path = layout.tables / "candidate_reference_manifest.tsv"
        commands_path = layout.tables / "commands.json"
        write_tsv_atomic(cluster_path, CLUSTER_COLUMNS, cluster_rows)
        write_tsv_atomic(annotation_path, ANNOTATION_COLUMNS, annotation_rows)
        write_tsv_atomic(cross_path, CROSS_COLUMNS, cross_rows)
        write_tsv_atomic(final_path, FINAL_COLUMNS, (
            final_row(item)
            for locus in LOCUS_NAMES for item in candidates_by_locus[locus]
        ))
        atomic_write_json(commands_path, commands)
        outputs.extend((cluster_path, annotation_path, cross_path, final_path, commands_path))
        outputs.extend(plot_cluster_diagnostics(
            cluster_rows, layout.plots / "mmseqs_cluster_diagnostics", config["plots"]
        ))
        for locus in LOCUS_NAMES:
            eligible = [item for item in candidates_by_locus[locus] if item.library_eligible]
            additions = layout.library / locus / "homology_inferred_additions.faa"
            extended = layout.library / locus / "extended_miniprot_library.faa"
            write_fasta_atomic(additions, library_records([], eligible))
            write_fasta_atomic(extended, library_records(references[locus], eligible))
            outputs.extend((additions, extended))
        combined = layout.library / "combined_extended_miniprot_library.faa"
        write_fasta_atomic(combined, library_records(
            [item for locus in LOCUS_NAMES for item in references[locus]],
            [item for locus in LOCUS_NAMES for item in candidates_by_locus[locus]],
        ))
        outputs.append(combined)
        filtered_all = [
            item for locus in LOCUS_NAMES for item in candidates_by_locus[locus]
            if item.passes_similarity_filter
        ]
        summary = {
            "similarity_filtered_proteins": len(filtered_all),
            "homology_inferred_gene_labels": sum(bool(item.gene_label) for item in filtered_all),
            "library_additions": sum(item.library_eligible for item in filtered_all),
            "cross_locus_exact_sequences": len(cross_rows), "work_units_failed": 0,
        }
        manifest = {
            "pipeline": "hd_reference_expansion", "version": PIPELINE_VERSION,
            "stage": STAGE, "status": "completed", "completed_at": utc_timestamp(),
            "fingerprint": fingerprint, "config_path": str(config_path),
            "upstream_manifest": str(upstream_path),
            "upstream_manifest_sha256": sha256_file(upstream_path),
            "upstream_summary": upstream_manifest.get("summary", {}),
            "software": software_record(
                SCRIPT_DIR.parents[2], mmseqs=(mmseqs, ("version",))
            ),
            "summary": summary,
            "outputs": [file_entry(path, stage_root) for path in sorted(set(outputs))],
        }
        atomic_write_json(manifest_path, manifest)
        LOGGER.info("Stage 03 complete: summary=%s manifest=%s log=%s", summary, manifest_path, log_path)
        return 0
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Stage 03 failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
