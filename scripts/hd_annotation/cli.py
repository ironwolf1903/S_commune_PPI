"""Command-line orchestration for the HPC homeodomain annotation pipeline."""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

LOGGER = logging.getLogger(__name__)


SUMMARY_COLUMNS = [
    # Identity
    "input_name",
    "protein_id",
    "original_header",
    "sublocus",
    "raw_header_hd_type",
    "normalized_hd_type",
    "analysis_group",
    "protein_length",
    "original_length",
    # HMM / selected biological candidate
    "has_homeodomain",
    "number_of_raw_hmm_hits",
    "number_of_hd_candidates",
    "selected_hmm",
    "selected_hmm_source",
    "selected_profile_ali_from",
    "selected_profile_ali_to",
    "selected_hd_start",
    "selected_hd_end",
    "selected_hd_length",
    "selected_alignment_length",
    "selected_hmm_model_length",
    "selected_hmm_alignment_start",
    "selected_hmm_alignment_end",
    "selected_hmm_fragment_count",
    "selected_hmm_coverage",
    "selected_domain_ievalue",
    "selected_domain_bitscore",
    "supporting_hmms",
    "number_of_supporting_hmms",
    "selected_env_from",
    "selected_env_to",
    "selected_env_length",
    "selected_env_minus_ali",
    "hmm_header_type_disagreement",
    # Topology / lengths
    "n_terminal_length_before_hd",
    "c_terminal_length_after_hd",
    # MobiDB-lite consensus and useful retained component annotations
    "mobidb_status",
    "disorder_regions",
    "disorder_regions_json",
    "disorder_fraction",
    "first_post_hd_disorder_start",
    "first_post_hd_disorder_end",
    "low_complexity_regions",
    "low_complexity_regions_json",
    "positive_polyelectrolyte_regions_json",
    "extended_regions_json",
    "structured_fraction",
    "low_complexity_fraction",
    "positive_polyelectrolyte_fraction",
    "extended_fraction",
    "num_disorder_regions",
    "longest_disorder_region",
    "n_terminal_disorder_fraction",
    "hd_region_disorder_fraction",
    "c_terminal_disorder_fraction",
    # Construct clipping
    "clipping_mode",
    "post_hd_residues",
    "clip_position",
    "clipped_length",
    "removed_length",
    "retained_fraction",
    "clipping_reason",
    # DeepLoc sequence-level predictions (no residue-level attention)
    "deeploc_status",
    "deeploc_localizations",
    "deeploc_signals",
    "deeploc_is_nuclear",
    "deeploc_has_nls_signal",
    "deeploc_nucleus_probability",
    # cNLS Mapper, kept independent from DeepLoc
    "cnls_monopartite_present",
    "cnls_monopartite_best_score",
    "cnls_monopartite_regions",
    "cnls_monopartite_hit_count",
    "cnls_bipartite_present",
    "cnls_bipartite_best_score",
    "cnls_bipartite_regions",
    "cnls_bipartite_hit_count",
    "cnls_category",
]


RAW_HIT_COLUMNS = [
    "input_name",
    "protein_id",
    "original_header",
    "analysis_group",
    "configured_hmm_id",
    "hmm_source",
    "hmm_name",
    "hmm_accession",
    "hmm_model_length",
    "hmm_from",
    "hmm_to",
    "hmm_alignment_length",
    "hmm_coverage",
    "ali_from",
    "ali_to",
    "sequence_alignment_length",
    "env_from",
    "env_to",
    "env_length",
    "env_minus_ali",
    "full_sequence_evalue",
    "full_sequence_bitscore",
    "full_sequence_bias",
    "domain_cevalue",
    "domain_ievalue",
    "domain_bitscore",
    "bias",
    "target_sequence_length",
    "domain_number",
    "domain_count",
    "accuracy",
    "target_description",
]


CANDIDATE_COLUMNS = [
    "input_name",
    "protein_id",
    "original_header",
    "analysis_group",
    "candidate_number",
    "is_selected_candidate",
    "representative_hmm",
    "representative_hmm_source",
    "selected_hd_start",
    "selected_hd_end",
    "selected_hd_length",
    "selected_hmm_fragment_count",
    "selected_hmm_coverage",
    "selected_domain_ievalue",
    "selected_domain_bitscore",
    "raw_hit_count",
    "number_of_supporting_hmms",
    "supporting_hmms",
    "support_intersection_start",
    "support_intersection_end",
    "support_union_start",
    "support_union_end",
]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(__version__)
        return 0
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    return args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.hd_annotation",
        description="Annotate fungal HD proteins and build configurable HD-anchored constructs.",
    )
    parser.add_argument("--version", action="store_true", help="Print package version and exit.")
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="Run the configured annotation pipeline.")
    run_parser.add_argument("--config", required=True, help="Path to the YAML pipeline config.")
    run_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    plotting = run_parser.add_mutually_exclusive_group()
    plotting.add_argument("--plots", action="store_true", help="Enable plots, overriding YAML.")
    plotting.add_argument("--no-plots", action="store_true", help="Disable plots, overriding YAML.")
    run_parser.set_defaults(handler=run_command)
    return parser


def run_command(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    plot_override = True if args.plots else False if args.no_plots else None
    try:
        return _run_pipeline(Path(args.config), plot_override=plot_override)
    except ImportError as exc:
        LOGGER.error("Missing Python dependency: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI reports a concise HPC-friendly failure
        LOGGER.error("%s", exc)
        LOGGER.debug("Full traceback:", exc_info=True)
        return 1


def _run_pipeline(config_path: Path, plot_override: bool | None = None) -> int:
    import pandas as pd

    from .clipping import choose_construct
    from .cnls_mapper import disabled_columns as disabled_cnls_columns
    from .cnls_mapper import no_hit_columns as no_hit_cnls_columns
    from .cnls_mapper import run_cnls_mapper
    from .config import load_config
    from .deeploc import disabled_columns as disabled_deeploc_columns
    from .deeploc import missing_prediction_columns as missing_deeploc_columns
    from .deeploc import parse_deeploc_table, run_deeploc
    from .fasta import (
        read_all_fastas,
        records_by_key,
        write_clipped_records_from_rows,
        write_combined_fasta,
        write_fasta,
        write_records_from_rows,
    )
    from .hd_types import parse_standard_header
    from .hmmer import cluster_hd_candidates, parse_domtblout, run_hmmsearch, select_best_candidate
    from .mobidb_lite import disabled_columns as disabled_mobidb_columns
    from .mobidb_lite import missing_prediction_columns as missing_mobidb_columns
    from .mobidb_lite import parse_mobidb_lite_output, run_mobidb_lite
    from .plotting import create_plots
    from .qc import build_qc_warnings
    from .summaries import (
        build_clipping_summary,
        build_group_statistics,
        build_nls_group_counts,
        build_nterminal_summary,
        build_short_nterminal_candidates,
    )

    config = load_config(config_path)
    if plot_override is not None:
        config = replace(config, plots=replace(config.plots, enabled=plot_override))
    _validate_input_files(config)

    outdir = config.output.outdir
    archived = _prepare_output_directory(config)
    if archived is not None:
        LOGGER.info("Archived previous output: %s", archived)
    summary_dir = outdir / "summary"
    fasta_dir = outdir / "fasta"
    intermediate_dir = outdir / "intermediate"
    hmmer_dir = intermediate_dir / "hmmer"
    mobidb_dir = intermediate_dir / "mobidb_lite"
    deeploc_dir = intermediate_dir / "deeploc"
    cnls_dir = intermediate_dir / "cnls_mapper"
    for directory in (summary_dir, fasta_dir, hmmer_dir, mobidb_dir, deeploc_dir, cnls_dir):
        directory.mkdir(parents=True, exist_ok=True)

    _log_hmm_configuration(config)
    resolved_hmms_df = pd.DataFrame(_resolved_hmm_configuration_rows(config))
    _write_tsv(resolved_hmms_df, summary_dir / "resolved_hmm_configuration.tsv")

    LOGGER.info("Reading FASTA inputs")
    protein_records = read_all_fastas(config.inputs)
    record_lookup = records_by_key(protein_records)
    header_by_key = {
        (record.input_name, record.protein_id): parse_standard_header(record.header)
        for record in protein_records
    }
    LOGGER.info("Loaded %s proteins across %s inputs", len(protein_records), len(config.inputs))

    all_hits = _run_routed_hmmer(config, protein_records, header_by_key, hmmer_dir, write_fasta)
    hits_by_key: dict[tuple[str, str], list[object]] = defaultdict(list)
    for hit in all_hits:
        hits_by_key[(hit.input_name, hit.protein_id)].append(hit)

    candidates_by_key: dict[tuple[str, str], list[object]] = {}
    selected_by_key: dict[tuple[str, str], object] = {}
    for key, hits in hits_by_key.items():
        candidates = cluster_hd_candidates(
            hits,
            overlap_fraction=config.hd_candidates.overlap_fraction,
            fragment_max_sequence_gap=config.hd_candidates.fragment_max_sequence_gap,
            fragment_max_sequence_overlap=config.hd_candidates.fragment_max_sequence_overlap,
        )
        candidates_by_key[key] = candidates
        selected = select_best_candidate(candidates)
        if selected is not None:
            selected_by_key[key] = selected

    profile_by_id = {profile.id: profile for profile in config.hmms}
    raw_hit_rows = _raw_hit_rows(all_hits, record_lookup, header_by_key)
    candidate_rows = _candidate_rows(candidates_by_key, selected_by_key, record_lookup, header_by_key)

    combined_fasta = intermediate_dir / "combined_proteins.fasta"
    write_combined_fasta(protein_records, combined_fasta)

    LOGGER.info("MobiDB-lite stage: %s", "enabled" if config.mobidb_lite.enabled else "disabled")
    mobidb_predictions: dict[str, object] = {}
    if config.mobidb_lite.enabled:
        protein_lengths = {record.protein_id: record.length for record in protein_records}
        mobidb_output = run_mobidb_lite(combined_fasta, config.mobidb_lite, mobidb_dir)
        mobidb_predictions = parse_mobidb_lite_output(mobidb_output, protein_lengths)

    LOGGER.info("DeepLoc stage: %s", "enabled" if config.deeploc.enabled else "disabled")
    deeploc_predictions: dict[str, object] = {}
    if config.deeploc.enabled:
        deeploc_table = run_deeploc(combined_fasta, config.deeploc, deeploc_dir)
        deeploc_predictions = parse_deeploc_table(
            deeploc_table,
            protein_ids=[record.protein_id for record in protein_records],
        )

    rows: list[dict[str, object]] = []
    for record in protein_records:
        key = (record.input_name, record.protein_id)
        annotation = header_by_key[key]
        row = _base_row(record, annotation, len(hits_by_key.get(key, [])), len(candidates_by_key.get(key, [])))
        selected = selected_by_key.get(key)
        if selected is not None:
            row.update(
                _selected_candidate_columns(
                    selected,
                    record.length,
                    profile_by_id,
                    annotation.normalized_hd_type,
                )
            )

        mobidb_prediction = mobidb_predictions.get(record.protein_id)
        if config.mobidb_lite.enabled:
            row.update(
                mobidb_prediction.to_columns(
                    record.length,
                    row.get("selected_hd_start"),
                    row.get("selected_hd_end"),
                    config.mobidb_lite.terminal_idr_tolerance,
                )
                if mobidb_prediction is not None
                else missing_mobidb_columns()
            )
        else:
            row.update(disabled_mobidb_columns())

        disorder_regions = mobidb_prediction.disorder_regions if mobidb_prediction is not None else ()
        decision = choose_construct(
            record.length,
            _optional_int(row.get("selected_hd_start")),
            _optional_int(row.get("selected_hd_end")),
            disorder_regions,
            mode=config.clipping.mode,
            post_hd_residues=config.clipping.post_hd_residues,
            selected_hd_envelope_start=_optional_int(row.get("selected_env_from")),
        )
        row.update(decision.to_columns())

        if config.deeploc.enabled:
            prediction = deeploc_predictions.get(record.protein_id)
            row.update(prediction.to_columns() if prediction is not None else missing_deeploc_columns())
        else:
            row.update(disabled_deeploc_columns())
        rows.append(row)

    if config.cnls_mapper.enabled:
        LOGGER.info("cNLS Mapper stage enabled (cached/precomputed results are preferred)")
        try:
            cnls_by_key = run_cnls_mapper(
                protein_records,
                config.cnls_mapper,
                cnls_dir / "html",
                cnls_dir,
            )
            cnls_default = no_hit_cnls_columns
        except Exception as exc:  # noqa: BLE001 - optional network stage must not corrupt core outputs
            failure_log = cnls_dir / "cnls_mapper_stage_failure.log"
            failure_log.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            LOGGER.error("cNLS Mapper stage failed; core annotations will still be written: %s", exc)
            cnls_by_key = {}
            cnls_default = disabled_cnls_columns
    else:
        cnls_by_key = {}
        cnls_default = disabled_cnls_columns
    for row in rows:
        key = (str(row["input_name"]), str(row["protein_id"]))
        row.update(cnls_by_key.get(key, cnls_default()))

    summary_df = pd.DataFrame(rows)
    summary_df = _ordered_frame(pd, summary_df, SUMMARY_COLUMNS)
    raw_hits_df = _ordered_frame(pd, pd.DataFrame(raw_hit_rows), RAW_HIT_COLUMNS)
    candidates_df = _ordered_frame(pd, pd.DataFrame(candidate_rows), CANDIDATE_COLUMNS)

    LOGGER.info("Writing annotation and QC tables")
    _write_tsv(summary_df, summary_dir / "protein_annotations.tsv")
    _write_tsv(raw_hits_df, summary_dir / "hmmer_raw_hits.tsv")
    _write_tsv(candidates_df, summary_dir / "hd_candidates.tsv")
    # Stable aliases for existing downstream consumers.
    _write_tsv(summary_df, summary_dir / "homeodomain_predictions.tsv")
    _write_tsv(raw_hits_df, summary_dir / "hmmer_domain_hits.tsv")

    nterminal_df = build_nterminal_summary(summary_df)
    short_nterminal_df = build_short_nterminal_candidates(summary_df)
    group_statistics_df = build_group_statistics(summary_df)
    nls_counts_df = build_nls_group_counts(summary_df)
    clipping_summary_df = build_clipping_summary(summary_df)
    _write_tsv(nterminal_df, summary_dir / "n_terminal_before_hd_summary.tsv")
    _write_tsv(short_nterminal_df, summary_dir / "short_n_terminal_candidates.tsv")
    _write_tsv(group_statistics_df, summary_dir / "group_statistics.tsv")
    _write_tsv(nls_counts_df, summary_dir / "nls_group_counts.tsv")
    _write_tsv(clipping_summary_df, summary_dir / "clipping_summary.tsv")

    warnings = build_qc_warnings(summary_df.to_dict("records"), config.qc)
    qc_df = pd.DataFrame([warning.to_dict() for warning in warnings])
    qc_df = _ordered_frame(pd, qc_df, ["input_name", "protein_id", "category", "message", "value"])
    _write_tsv(qc_df, summary_dir / "qc_warnings.tsv")
    _log_qc_counts(warnings)

    LOGGER.info(
        "Writing %s construct and QC FASTAs (post-HD margin: %s aa)",
        config.clipping.mode,
        config.clipping.post_hd_residues,
    )
    primary_df = summary_df[summary_df["has_homeodomain"].fillna(False)].copy()
    no_hd_df = summary_df[~summary_df["has_homeodomain"].fillna(False)].copy()
    clipping_qc_df = summary_df[
        summary_df["clipping_reason"] == "disorder_overlaps_hd_retain_through_hd"
    ].copy()
    primary_rows = primary_df.to_dict("records")
    write_clipped_records_from_rows(primary_rows, record_lookup, fasta_dir / "selected_constructs.fasta")
    for input_config in config.inputs:
        input_rows = [
            row for row in primary_rows
            if str(row.get("input_name", "")) == input_config.name
        ]
        write_clipped_records_from_rows(
            input_rows,
            record_lookup,
            fasta_dir / f"selected_constructs.{input_config.name}.fasta",
        )
    mode_filename = {
        "alphafold_disorder": "af3_structured_regions.fasta",
        "homeodomain_end": "nterm_through_homeodomain.fasta",
        "pre_homeodomain": "nterm_before_homeodomain.fasta",
    }[config.clipping.mode]
    write_clipped_records_from_rows(primary_rows, record_lookup, fasta_dir / mode_filename)
    write_records_from_rows(no_hd_df.to_dict("records"), record_lookup, fasta_dir / "proteins_without_hd.fasta")
    write_clipped_records_from_rows(
        clipping_qc_df.to_dict("records"),
        record_lookup,
        fasta_dir / "clipping_qc.fasta",
    )

    if config.plots.enabled:
        LOGGER.info("Creating optional headless plots")
        paths = create_plots(
            summary_df,
            config.plots,
            outdir / "plots",
            domain_hits_df=raw_hits_df,
            nls_counts_df=nls_counts_df,
        )
        LOGGER.info("Wrote %s plot files", len(paths))
    else:
        LOGGER.info("Plotting disabled; no plot directory or figures were created")

    LOGGER.info("Pipeline complete: %s", outdir)
    return 0


def _prepare_output_directory(config) -> Path | None:
    """Archive non-archive result children inside ``outdir/archive``."""

    outdir = config.output.outdir.resolve()
    if outdir.parent == outdir:
        raise RuntimeError(f"Refusing to use a filesystem root as output: {outdir}")
    protected = [config.config_path, *(item.fasta for item in config.inputs), *(item.hmm for item in config.hmms)]
    for path in protected:
        resolved = path.resolve()
        if resolved == outdir or outdir in resolved.parents:
            raise RuntimeError(f"Output directory contains a required input and cannot be archived safely: {resolved}")
    archive_root = outdir / "archive"
    contents = (
        [path for path in outdir.iterdir() if path != archive_root]
        if outdir.exists()
        else []
    )
    if not contents:
        return None
    if config.execution.existing_output == "reuse":
        LOGGER.info("Reusing existing output directory and completed intermediates: %s", outdir)
        return None
    if config.execution.existing_output == "error":
        raise RuntimeError(
            f"Output directory is not empty: {outdir}. Set `execution.existing_output` to `archive` "
            "to preserve it or `reuse` to resume from completed intermediates."
        )

    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = archive_root / f"{outdir.name}_{stamp}"
    suffix = 1
    while destination.exists():
        destination = archive_root / f"{outdir.name}_{stamp}_{suffix:02d}"
        suffix += 1
    destination.mkdir()
    for path in contents:
        shutil.move(str(path), str(destination / path.name))
    return destination


def _run_routed_hmmer(config, protein_records, header_by_key, hmmer_dir: Path, write_fasta):
    from .hmmer import parse_domtblout, run_hmmsearch

    profile_by_id = {profile.id: profile for profile in config.hmms}
    grouped: dict[tuple[str, str], list[object]] = defaultdict(list)
    for record in protein_records:
        group = header_by_key[(record.input_name, record.protein_id)].analysis_group
        if group:
            grouped[(record.input_name, group)].append(record)

    all_hits: list[object] = []
    group_dir = hmmer_dir / "groups"
    search_dir = hmmer_dir / "searches"
    for (input_name, group), records in sorted(grouped.items()):
        routed_ids = config.hmm_routing.get(group, ())
        if not routed_ids:
            LOGGER.warning("No HMM profiles are routed to %s; %s proteins will not be searched", group, len(records))
            continue
        group_fasta = group_dir / f"{_safe_filename(input_name)}__{group}.fasta"
        write_fasta(records, group_fasta)
        for profile_id in routed_ids:
            profile = profile_by_id[profile_id]
            domtblout = run_hmmsearch(
                fasta=group_fasta,
                domain=profile,
                hmmer=config.hmmer,
                output_dir=search_dir,
                input_name=input_name,
                output_label=f"{input_name}__{group}",
            )
            all_hits.extend(parse_domtblout(domtblout, input_name, profile))
    return all_hits


def _base_row(record, annotation, raw_hit_count: int, candidate_count: int) -> dict[str, object]:
    return {
        "input_name": record.input_name,
        "protein_id": record.protein_id,
        "original_header": record.header,
        "sublocus": annotation.sublocus,
        "raw_header_hd_type": annotation.raw_header_hd_type,
        "normalized_hd_type": annotation.normalized_hd_type,
        "analysis_group": annotation.analysis_group,
        "protein_length": record.length,
        "original_length": record.length,
        "has_homeodomain": candidate_count > 0,
        "number_of_raw_hmm_hits": raw_hit_count,
        "number_of_hd_candidates": candidate_count,
        "selected_hmm": "",
        "selected_hmm_source": "",
        "selected_profile_ali_from": None,
        "selected_profile_ali_to": None,
        "selected_hd_start": None,
        "selected_hd_end": None,
        "selected_hd_length": None,
        "selected_alignment_length": None,
        "selected_hmm_model_length": None,
        "selected_hmm_alignment_start": None,
        "selected_hmm_alignment_end": None,
        "selected_hmm_fragment_count": 0,
        "selected_hmm_coverage": None,
        "selected_domain_ievalue": None,
        "selected_domain_bitscore": None,
        "supporting_hmms": "",
        "number_of_supporting_hmms": 0,
        "selected_env_from": None,
        "selected_env_to": None,
        "selected_env_length": None,
        "selected_env_minus_ali": None,
        "hmm_header_type_disagreement": False,
        "n_terminal_length_before_hd": None,
        "c_terminal_length_after_hd": None,
    }


def _selected_candidate_columns(
    candidate,
    protein_length: int,
    profile_by_id,
    header_hd_type: str = "",
) -> dict[str, object]:
    hit = candidate.representative_hit
    fragments = candidate.representative_fragments
    profile = profile_by_id[hit.domain_id]
    expected = {str(value).upper() for value in profile.expected_hd_types}
    header_type = str(header_hd_type).upper()
    selected_start = candidate.support_union_start
    selected_end = candidate.support_union_end
    profile_ali_from = min(fragment.ali_from for fragment in fragments)
    profile_ali_to = max(fragment.ali_to for fragment in fragments)
    # The selected envelope must belong to the selected (representative) HMM.
    # A weaker supporting profile can have a much broader, uncertain envelope;
    # using it here moved pre-HD clipping well upstream of the selected domain.
    env_from = min(fragment.env_from for fragment in fragments)
    env_to = max(fragment.env_to for fragment in fragments)
    return {
        "selected_hmm": hit.domain_id,
        "selected_hmm_source": hit.hmm_source,
        "selected_profile_ali_from": profile_ali_from,
        "selected_profile_ali_to": profile_ali_to,
        "selected_hd_start": selected_start,
        "selected_hd_end": selected_end,
        "selected_hd_length": selected_end - selected_start + 1,
        "selected_alignment_length": selected_end - selected_start + 1,
        "selected_hmm_model_length": hit.hmm_model_length,
        "selected_hmm_alignment_start": min(fragment.hmm_from for fragment in fragments),
        "selected_hmm_alignment_end": max(fragment.hmm_to for fragment in fragments),
        "selected_hmm_fragment_count": candidate.selected_hmm_fragment_count,
        "selected_hmm_coverage": candidate.selected_hmm_coverage,
        "selected_domain_ievalue": hit.domain_ievalue,
        "selected_domain_bitscore": hit.domain_bitscore,
        "supporting_hmms": ";".join(candidate.supporting_hmms),
        "number_of_supporting_hmms": candidate.number_of_supporting_hmms,
        "selected_env_from": env_from,
        "selected_env_to": env_to,
        "selected_env_length": env_to - env_from + 1,
        "selected_env_minus_ali": (env_to - env_from + 1) - (profile_ali_to - profile_ali_from + 1),
        "hmm_header_type_disagreement": bool(expected and header_type and header_type not in expected),
        "n_terminal_length_before_hd": selected_start - 1,
        "c_terminal_length_after_hd": protein_length - selected_end,
    }


def _raw_hit_rows(all_hits, record_lookup, header_by_key) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for hit in all_hits:
        key = (hit.input_name, hit.protein_id)
        record = record_lookup.get(key)
        annotation = header_by_key.get(key)
        rows.append(
            {
                "input_name": hit.input_name,
                "protein_id": hit.protein_id,
                "original_header": record.header if record else "",
                "analysis_group": annotation.analysis_group if annotation else "",
                "configured_hmm_id": hit.domain_id,
                "hmm_source": hit.hmm_source,
                "hmm_name": hit.hmm_name,
                "hmm_accession": hit.hmm_accession,
                "hmm_model_length": hit.hmm_model_length,
                "hmm_from": hit.hmm_from,
                "hmm_to": hit.hmm_to,
                "hmm_alignment_length": hit.hmm_alignment_length,
                "hmm_coverage": hit.hmm_coverage,
                "ali_from": hit.ali_from,
                "ali_to": hit.ali_to,
                "sequence_alignment_length": hit.sequence_alignment_length,
                "env_from": hit.env_from,
                "env_to": hit.env_to,
                "env_length": hit.env_length,
                "env_minus_ali": hit.env_minus_ali,
                "full_sequence_evalue": hit.full_sequence_evalue,
                "full_sequence_bitscore": hit.full_sequence_bitscore,
                "full_sequence_bias": hit.full_sequence_bias,
                "domain_cevalue": hit.domain_cevalue,
                "domain_ievalue": hit.domain_ievalue,
                "domain_bitscore": hit.domain_bitscore,
                "bias": hit.bias,
                "target_sequence_length": hit.hmmer_target_length,
                "domain_number": hit.domain_number,
                "domain_count": hit.domain_count,
                "accuracy": hit.accuracy,
                "target_description": hit.target_description,
            }
        )
    return rows


def _candidate_rows(candidates_by_key, selected_by_key, record_lookup, header_by_key) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, candidates in sorted(candidates_by_key.items()):
        selected = selected_by_key.get(key)
        for candidate in candidates:
            row = candidate.to_dict(header_by_key[key].analysis_group)
            row["original_header"] = record_lookup[key].header
            row["is_selected_candidate"] = candidate is selected
            rows.append(row)
    return rows


def _validate_input_files(config) -> None:
    from .hmmer import validate_internal_threshold_metadata

    missing_inputs = [str(value.fasta) for value in config.inputs if not value.fasta.is_file()]
    missing_hmms = [str(value.hmm) for value in config.hmms if not value.hmm.is_file()]
    if missing_inputs:
        raise FileNotFoundError("Missing input FASTA file(s): " + ", ".join(missing_inputs))
    if missing_hmms:
        raise FileNotFoundError("Missing configured HMM file(s): " + ", ".join(missing_hmms))
    for profile in config.hmms:
        validate_internal_threshold_metadata(profile)


def _log_hmm_configuration(config) -> None:
    from .hmmer import describe_post_filter

    groups_by_hmm: dict[str, list[str]] = {profile.id: [] for profile in config.hmms}
    for group, ids in config.hmm_routing.items():
        for hmm_id in ids:
            groups_by_hmm[hmm_id].append(group)
    for profile in config.hmms:
        post_filter = describe_post_filter(profile.post_filter)
        LOGGER.info(
            "HMM: %s\nProfile: %s\nGroups: %s\nInternal threshold: %s\nPost-filter: %s",
            profile.id,
            profile.hmm,
            ", ".join(groups_by_hmm[profile.id]) or "none",
            profile.internal_threshold.mode,
            post_filter,
        )
        if profile.internal_threshold.mode != "default" and profile.post_filter.mode != "none":
            LOGGER.warning(
                "HMM %s uses two sequential filters (not merged): HMMER internal %s, then pipeline %s",
                profile.id,
                profile.internal_threshold.mode,
                post_filter,
            )


def _resolved_hmm_configuration_rows(config) -> list[dict[str, object]]:
    from .hmmer import describe_post_filter, read_hmm_metadata

    groups_by_hmm: dict[str, list[str]] = {profile.id: [] for profile in config.hmms}
    for group, ids in config.hmm_routing.items():
        for hmm_id in ids:
            groups_by_hmm[hmm_id].append(group)
    rows: list[dict[str, object]] = []
    for profile in config.hmms:
        row = {
            "hmm_id": profile.id,
            "profile": str(profile.hmm),
            "source": profile.source,
            "groups": ";".join(groups_by_hmm[profile.id]),
            "internal_threshold_mode": profile.internal_threshold.mode,
            "hmmsearch_flag": (
                "" if profile.internal_threshold.mode == "default" else f"--{profile.internal_threshold.mode}"
            ),
            "post_filter_mode": profile.post_filter.mode,
            "post_filter_value": profile.post_filter.value,
            "post_filter_description": describe_post_filter(profile.post_filter),
        }
        row.update(read_hmm_metadata(profile.hmm))
        rows.append(row)
    return rows


def _ordered_frame(pd, frame, columns: list[str]):
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[columns]


def _write_tsv(frame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)


def _optional_int(value: object) -> int | None:
    try:
        if value is None or str(value).lower() in {"", "nan", "none"}:
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unnamed"


def _log_qc_counts(warnings: Iterable[object]) -> None:
    for category, count in sorted(Counter(warning.category for warning in warnings).items()):
        LOGGER.warning("QC %s: %s", category, count)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
