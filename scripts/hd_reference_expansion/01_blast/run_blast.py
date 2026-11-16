#!/usr/bin/env python3
"""Stage 01: retrieve taxon-limited Aa/Ab BLAST evidence and initial plots."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json, atomic_write_text, configuration_hash, sha256_file, utc_timestamp,
)
from hd_reference_expansion.common.analysis import (  # noqa: E402
    CLEANUP_COLUMNS, CROSS_COLUMNS, build_candidates, cleanup_row, mark_cross_locus,
)
from hd_reference_expansion.common.blast import (  # noqa: E402
    aggregate_hsps, fetch_proteins, load_downloads, parse_blast_tsv,
    run_remote_blast, write_downloads,
)
from hd_reference_expansion.common.contracts import write_candidate_contract  # noqa: E402
from hd_reference_expansion.common.io_utils import (  # noqa: E402
    OutputLayout, read_references, write_fasta_atomic, write_tsv_atomic,
)
from hd_reference_expansion.common.models import CandidateProtein  # noqa: E402
from hd_reference_expansion.common.plotting import (  # noqa: E402
    plot_blast_overview, plot_cross_locus_overlap,
)
from hd_reference_expansion.common.stage_common import (  # noqa: E402
    PIPELINE_VERSION, create_stage_directories, file_entry, public_config,
    resolve_executable, reusable_manifest, setup_logging, software_record,
    stage_has_artifacts, write_resolved,
)
from hd_reference_expansion.common.stage_config import LOCUS_NAMES, load_blast_config  # noqa: E402

LOGGER = logging.getLogger("hd_reference_expansion.01_blast")
STAGE = "01_blast"
GUIDE = """# Stage 01: NCBI BLAST retrieval

`raw/mat_Aa` and `raw/mat_Ab` contain the complete query-hit tables, compact
downloaded proteins, and NCBI metadata. `tables/`, `cleaned/`, and
`cleanup_contract.json` record reference/self-hit removal and exact-sequence
deduplication before plotting. Circles identify hits unique to one reference
query and diamonds identify exact sequences shared by multiple queries.
Stage 02 applies the biological similarity filters and HMM validation.
"""


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    return result


def cleaned_records(candidates: list[CandidateProtein]):
    for candidate in sorted(candidates, key=lambda item: item.accession):
        if not candidate.self_hit_reasons:
            yield (
                candidate.accession,
                f"source_locus={candidate.locus} all_accessions={','.join(candidate.all_accessions)} "
                f"query_count={candidate.query_count}",
                candidate.sequence,
            )


def validate_reused_retrieval(
    locus: str, references, hsps, proteins,
) -> None:
    """Reject stale or incomplete raw evidence before skipping remote BLAST."""
    reference_lengths = {item.query_id: len(item.sequence) for item in references}
    observed_queries = {item.query_id for item in hsps}
    if observed_queries != set(reference_lengths):
        missing = sorted(set(reference_lengths) - observed_queries)
        unexpected = sorted(observed_queries - set(reference_lengths))
        raise ValueError(
            f"Cannot reuse {locus} retrieval: query IDs differ; "
            f"missing={missing[:10]} unexpected={unexpected[:10]}"
        )
    for hsp in hsps:
        if hsp.query_length != reference_lengths[hsp.query_id]:
            raise ValueError(
                f"Cannot reuse {locus} retrieval: query length changed for {hsp.query_id}"
            )
    missing_accessions = sorted({item.accession for item in hsps} - set(proteins))
    if missing_accessions:
        raise ValueError(
            f"Cannot reuse {locus} retrieval: downloaded proteins missing "
            + ", ".join(missing_accessions[:20])
        )


def validate_retrieval_manifest(manifest_path: Path, layout: OutputLayout) -> None:
    """Verify only immutable retrieval files, allowing cleanup artifacts to change."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Cannot reuse retrieval without a completed Stage-01 manifest: {manifest_path}"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("stage") != STAGE or payload.get("status") != "completed":
        raise ValueError(f"Cannot reuse retrieval from an incomplete manifest: {manifest_path}")
    entries = {
        str(entry.get("path")): entry
        for entry in payload.get("outputs", [])
        if isinstance(entry, dict)
    }
    required = [
        path for locus in LOCUS_NAMES
        for path in (
            layout.blast_table(locus), layout.downloaded_fasta(locus),
            layout.downloaded_metadata(locus),
        )
    ]
    for path in required:
        relative = path.resolve().relative_to(layout.root.resolve()).as_posix()
        entry = entries.get(relative)
        if (
            entry is None or not path.is_file()
            or sha256_file(path) != entry.get("sha256")
        ):
            raise ValueError(f"Cannot reuse changed or untracked retrieval file: {path}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        config = load_blast_config(config_path)
        stage_root = Path(config["output_root"]) / STAGE
        create_stage_directories(stage_root, ("raw", "cleaned", "tables", "plots", "logs"))
        log_path = setup_logging(config, stage_root, STAGE)
        layout = OutputLayout(stage_root)
        resolved = stage_root / "config.resolved.yaml"
        guide = stage_root / "OUTPUTS.md"
        references = {
            locus: read_references(Path(config["inputs"][f"{locus}_references"]), locus)
            for locus in LOCUS_NAMES
        }
        fingerprint = configuration_hash({
            "pipeline_version": PIPELINE_VERSION,
            "stage": STAGE,
            "config": public_config(config),
            "reference_sha256": {
                locus: sha256_file(Path(config["inputs"][f"{locus}_references"]))
                for locus in LOCUS_NAMES
            },
        })
        manifest_path = stage_root / "manifest.json"
        reused = reusable_manifest(manifest_path, fingerprint, config)
        if reused is not None:
            LOGGER.info("Reusing completed Stage 01: %s", manifest_path)
            return 0
        reuse_retrieval = config["blast"]["reuse_existing_retrieval"]
        source_manifest_sha256 = ""
        if reuse_retrieval:
            validate_retrieval_manifest(manifest_path, layout)
            source_manifest_sha256 = sha256_file(manifest_path)
        targets = [
            path for locus in LOCUS_NAMES
            for path in (
                layout.blast_table(locus), layout.downloaded_fasta(locus),
                layout.downloaded_metadata(locus),
            )
        ]
        if (
            any(path.exists() for path in targets)
            or stage_has_artifacts(
                stage_root, ("cleaned", "tables", "plots", "cleanup_contract.json")
            )
        ) and not config["execution"]["overwrite"]:
            raise FileExistsError(
                "Partial Stage-01 outputs exist without a reusable manifest; "
                "set execution.overwrite: true to replace them"
            )
        write_resolved(config, stage_root)
        atomic_write_text(guide, GUIDE)
        blastp = resolve_executable(config["blast"]["executable"], "blastp")
        commands: list[list[str]] = []
        outputs: list[Path] = [resolved, guide]
        total_hsps = 0
        total_accessions = 0
        matches_by_locus = {}
        proteins_by_locus = {}
        for locus in LOCUS_NAMES:
            query = Path(config["inputs"][f"{locus}_references"])
            if reuse_retrieval:
                hsps = parse_blast_tsv(layout.blast_table(locus), locus)
                proteins = load_downloads(
                    layout.downloaded_fasta(locus), layout.downloaded_metadata(locus)
                )
                validate_reused_retrieval(locus, references[locus], hsps, proteins)
                LOGGER.info(
                    "Reusing verified %s retrieval: HSPs=%d accessions=%d",
                    locus, len(hsps), len(proteins),
                )
            else:
                commands.append(run_remote_blast(
                    str(blastp), query, layout.blast_table(locus), config["blast"]
                ))
                hsps = parse_blast_tsv(layout.blast_table(locus), locus)
                proteins = fetch_proteins(
                    {item.accession for item in hsps},
                    email=config["ncbi"]["email"],
                    api_key=os.environ.get(config["ncbi"]["api_key_environment"]),
                )
                write_downloads(
                    proteins, layout.downloaded_fasta(locus), layout.downloaded_metadata(locus)
                )
            matches_by_locus[locus] = aggregate_hsps(hsps)
            proteins_by_locus[locus] = proteins
            outputs.extend((
                layout.blast_table(locus), layout.downloaded_fasta(locus),
                layout.downloaded_metadata(locus),
            ))
            total_hsps += len(hsps)
            total_accessions += len(proteins)
        all_references = [item for locus in LOCUS_NAMES for item in references[locus]]
        candidates_by_locus = {
            locus: build_candidates(
                locus, matches_by_locus[locus], proteins_by_locus[locus], all_references,
            )
            for locus in LOCUS_NAMES
        }
        cleaned_aa = [
            item for item in candidates_by_locus["mat_Aa"] if not item.self_hit_reasons
        ]
        cleaned_ab = [
            item for item in candidates_by_locus["mat_Ab"] if not item.self_hit_reasons
        ]
        cross_rows = mark_cross_locus(cleaned_aa, cleaned_ab)
        for locus in LOCUS_NAMES:
            cleanup_path = layout.tables / locus / "initial_cleanup.tsv"
            cleaned_path = layout.cleaned / locus / "cleaned_unique.faa"
            write_tsv_atomic(
                cleanup_path, CLEANUP_COLUMNS,
                (cleanup_row(item) for item in candidates_by_locus[locus]),
            )
            write_fasta_atomic(cleaned_path, cleaned_records(candidates_by_locus[locus]))
            plot_paths = plot_blast_overview(
                locus, matches_by_locus[locus], references[locus],
                candidates_by_locus[locus],
                layout.plots / locus / "blast_hits_overview", config["plots"],
            )
            outputs.extend((cleanup_path, cleaned_path, *plot_paths))
            LOGGER.info(
                "%s cleanup complete: sequence_groups=%d retained=%d shared=%d plot=%s",
                locus, len(candidates_by_locus[locus]),
                sum(not item.self_hit_reasons for item in candidates_by_locus[locus]),
                sum(not item.self_hit_reasons and item.query_count > 1
                    for item in candidates_by_locus[locus]),
                plot_paths[0] if plot_paths else "none",
            )
        cross_path = layout.tables / "cross_locus_overlap_initial.tsv"
        write_tsv_atomic(cross_path, CROSS_COLUMNS, cross_rows)
        outputs.append(cross_path)
        outputs.extend(plot_cross_locus_overlap(
            cleaned_aa, cleaned_ab,
            layout.plots / "cross_locus_overlap_initial", config["plots"],
        ))
        contract_path = stage_root / "cleanup_contract.json"
        write_candidate_contract(
            contract_path,
            (item for locus in LOCUS_NAMES for item in candidates_by_locus[locus]),
        )
        outputs.append(contract_path)
        reference_sha256 = {
            locus: sha256_file(Path(config["inputs"][f"{locus}_references"]))
            for locus in LOCUS_NAMES
        }
        manifest = {
            "pipeline": "hd_reference_expansion", "version": PIPELINE_VERSION,
            "stage": STAGE, "status": "completed", "completed_at": utc_timestamp(),
            "fingerprint": fingerprint, "config_path": str(config_path),
            "commands": commands,
            "retrieval": {
                "reused_existing": reuse_retrieval,
                "source_manifest_sha256": source_manifest_sha256,
            },
            "reference_sha256": reference_sha256,
            "software": software_record(SCRIPT_DIR.parents[2], blastp=(blastp, ("-version",))),
            "summary": {
                "reference_queries": sum(len(values) for values in references.values()),
                "raw_hsps": total_hsps, "downloaded_accessions": total_accessions,
                "exact_sequence_groups": sum(
                    len(values) for values in candidates_by_locus.values()
                ),
                "self_hits_removed": sum(
                    bool(item.self_hit_reasons)
                    for values in candidates_by_locus.values() for item in values
                ),
                "cleaned_unique_proteins": len(cleaned_aa) + len(cleaned_ab),
                "shared_across_queries": sum(
                    item.query_count > 1 for item in cleaned_aa + cleaned_ab
                ),
                "cross_locus_exact_sequences": len(cross_rows),
                "work_units_failed": 0,
            },
            "outputs": [file_entry(path, stage_root) for path in sorted(set(outputs))],
        }
        atomic_write_json(manifest_path, manifest)
        LOGGER.info("Stage 01 complete: manifest=%s log=%s", manifest_path, log_path)
        return 0
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Stage 01 failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
