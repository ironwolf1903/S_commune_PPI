#!/usr/bin/env python3
"""Stage 02: clean, filter, deduplicate, and HMM-validate retrieved proteins."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json, atomic_write_text, configuration_hash, sha256_file, utc_timestamp,
)
from hd_reference_expansion.common.analysis import (  # noqa: E402
    AUDIT_COLUMNS, apply_similarity_filter, audit_row,
)
from hd_reference_expansion.common.blast import (  # noqa: E402
    aggregate_hsps, parse_blast_tsv,
)
from hd_reference_expansion.common.contracts import (  # noqa: E402
    load_candidate_contract, write_candidate_contract,
)
from hd_reference_expansion.common.hmm_validation import (  # noqa: E402
    AUXILIARY_COLUMNS, FULL_HMM_COLUMNS, full_hmm_row, run_auxiliary_hmms,
    run_full_hmms,
)
from hd_reference_expansion.common.io_utils import (  # noqa: E402
    OutputLayout, write_fasta_atomic, write_tsv_atomic,
)
from hd_reference_expansion.common.models import CandidateProtein  # noqa: E402
from hd_reference_expansion.common.plotting import (  # noqa: E402
    plot_hd_assignment_pies,
)
from hd_reference_expansion.common.stage_common import (  # noqa: E402
    PIPELINE_VERSION, cpu_count, create_stage_directories, file_entry,
    load_completed_manifest, public_config, resolve_executable, reusable_manifest,
    setup_logging, software_record, stage_has_artifacts, write_resolved,
)
from hd_reference_expansion.common.stage_config import LOCUS_NAMES, load_filter_config  # noqa: E402

LOGGER = logging.getLogger("hd_reference_expansion.02_filter_validate")
STAGE = "02_filter_validate"
GUIDE = """# Stage 02: cleanup, filtering, and HMM validation

Stage 01 has already removed reference/self hits and deduplicated exact
sequences. `tables/` records the biological identity, bidirectional-coverage,
score, full-length HD1/HD2, and component-HMM decisions. `filtered/` contains
the similarity-filtered unique proteins. `candidate_contract.json` is the
hashed Stage-03 input. Stage 02 never performs initial redundancy cleanup,
clusters proteins, or transfers Y/Z/Q/R/S/T/U/V labels.
"""


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    return result


def filtered_records(candidates: list[CandidateProtein]):
    for candidate in sorted(candidates, key=lambda item: item.accession):
        if candidate.passes_similarity_filter:
            yield (
                candidate.accession,
                f"source_locus={candidate.locus} all_accessions={','.join(candidate.all_accessions)} "
                f"query_count={candidate.query_count}",
                candidate.sequence,
            )


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        config = load_filter_config(config_path)
        upstream_path = Path(config["upstream"]["manifest"])
        upstream_manifest = load_completed_manifest(upstream_path, "01_blast")
        upstream_root = upstream_path.parent
        upstream_layout = OutputLayout(upstream_root)
        cleanup_contract_path = upstream_root / "cleanup_contract.json"
        if not cleanup_contract_path.is_file():
            raise FileNotFoundError(
                f"Stage-01 cleanup contract is missing: {cleanup_contract_path}"
            )
        candidates_by_locus = load_candidate_contract(cleanup_contract_path)
        stage_root = Path(config["output_root"]) / STAGE
        create_stage_directories(stage_root, ("filtered", "tables", "plots", "logs"))
        log_path = setup_logging(config, stage_root, STAGE)
        layout = OutputLayout(stage_root)
        resolved = stage_root / "config.resolved.yaml"
        guide = stage_root / "OUTPUTS.md"
        fingerprint = configuration_hash({
            "pipeline_version": PIPELINE_VERSION, "stage": STAGE,
            "config": public_config(config),
            "upstream_manifest_sha256": sha256_file(upstream_path),
            "cleanup_contract_sha256": sha256_file(cleanup_contract_path),
        })
        manifest_path = stage_root / "manifest.json"
        reused = reusable_manifest(manifest_path, fingerprint, config)
        if reused is not None:
            LOGGER.info("Reusing completed Stage 02: %s", manifest_path)
            return 0
        if stage_has_artifacts(
            stage_root,
            ("filtered", "tables", "plots", "candidate_contract.json", "config.resolved.yaml", "OUTPUTS.md"),
        ) and not config["execution"]["overwrite"]:
            raise FileExistsError(
                "Partial Stage-02 outputs exist without a reusable manifest; "
                "set execution.overwrite: true to replace them"
            )
        write_resolved(config, stage_root)
        atomic_write_text(guide, GUIDE)
        for locus in LOCUS_NAMES:
            matches = aggregate_hsps(parse_blast_tsv(upstream_layout.blast_table(locus), locus))
            apply_similarity_filter(
                candidates_by_locus[locus], matches, config["filter"][locus],
            )
        outputs: list[Path] = [resolved, guide]
        for locus in LOCUS_NAMES:
            audit_path = layout.tables / locus / "biological_filtering.tsv"
            write_tsv_atomic(
                audit_path, AUDIT_COLUMNS,
                (audit_row(item) for item in candidates_by_locus[locus]),
            )
            filtered_path = layout.filtered / locus / "filtered_unique.faa"
            write_fasta_atomic(filtered_path, filtered_records(candidates_by_locus[locus]))
            outputs.extend((audit_path, filtered_path))
        filtered_all = [
            item for locus in LOCUS_NAMES for item in candidates_by_locus[locus]
            if item.passes_similarity_filter
        ]
        hmmsearch = resolve_executable(config["hmmer"]["executable"], "hmmsearch")
        config["hmmer"]["executable"] = str(hmmsearch)
        temporary_parent = os.environ.get("SLURM_TMPDIR")
        if temporary_parent and not Path(temporary_parent).is_dir():
            temporary_parent = None
        commands: list[list[str]] = []
        auxiliary_rows: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory(prefix="hd_refexp_stage02_", dir=temporary_parent) as temporary:
            work = Path(temporary)
            commands.extend(run_full_hmms(
                filtered_all, config["hmmer"], work / "full_hmmer", cpu_count(config)
            ))
            auxiliary_commands, auxiliary_rows = run_auxiliary_hmms(
                filtered_all, config["hmmer"], work / "auxiliary_hmmer", cpu_count(config)
            )
            commands.extend(auxiliary_commands)
        full_path = layout.tables / "full_length_hmm_assignments.tsv"
        write_tsv_atomic(full_path, FULL_HMM_COLUMNS, (
            full_hmm_row(item, config["hmmer"]) for item in filtered_all
        ))
        auxiliary_path = layout.tables / "auxiliary_hmm_validation.tsv"
        write_tsv_atomic(auxiliary_path, AUXILIARY_COLUMNS, auxiliary_rows)
        contract_path = stage_root / "candidate_contract.json"
        write_candidate_contract(
            contract_path,
            (item for locus in LOCUS_NAMES for item in candidates_by_locus[locus]),
        )
        commands_path = layout.tables / "commands.json"
        atomic_write_json(commands_path, commands)
        outputs.extend((full_path, auxiliary_path, contract_path, commands_path))
        outputs.extend(plot_hd_assignment_pies(
            {
                locus: [item for item in candidates_by_locus[locus] if item.passes_similarity_filter]
                for locus in LOCUS_NAMES
            },
            layout.plots / "full_length_hmm_assignments", config["plots"],
        ))
        summary = {
            "cleaned_sequence_groups_received": sum(
                not item.self_hit_reasons
                for values in candidates_by_locus.values() for item in values
            ),
            "similarity_filtered_proteins": len(filtered_all),
            "HD1": sum(item.hd_assignment == "HD1" for item in filtered_all),
            "HD2": sum(item.hd_assignment == "HD2" for item in filtered_all),
            "HD_unk": sum(item.hd_assignment == "HD_unk" for item in filtered_all),
            "work_units_failed": 0,
        }
        manifest = {
            "pipeline": "hd_reference_expansion", "version": PIPELINE_VERSION,
            "stage": STAGE, "status": "completed", "completed_at": utc_timestamp(),
            "fingerprint": fingerprint, "config_path": str(config_path),
            "upstream_manifest": str(upstream_path),
            "upstream_manifest_sha256": sha256_file(upstream_path),
            "cleanup_contract": str(cleanup_contract_path),
            "cleanup_contract_sha256": sha256_file(cleanup_contract_path),
            "upstream_summary": upstream_manifest.get("summary", {}),
            "software": software_record(
                SCRIPT_DIR.parents[2], hmmsearch=(hmmsearch, ("-h",))
            ),
            "summary": summary,
            "outputs": [file_entry(path, stage_root) for path in sorted(set(outputs))],
        }
        atomic_write_json(manifest_path, manifest)
        LOGGER.info("Stage 02 complete: summary=%s manifest=%s log=%s", summary, manifest_path, log_path)
        return 0
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        LOGGER.exception("Stage 02 failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
