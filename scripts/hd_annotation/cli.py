"""Command-line entry point for the homeodomain pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .hd_types import infer_hd_type

LOGGER = logging.getLogger(__name__)


SUMMARY_COLUMNS = [
    "input_name",
    "source",
    "protein_id",
    "query_protein_id",
    "protein_header",
    "protein_length",
    "has_homeodomain",
    "number_of_detected_hd_hits",
    "domain_id",
    "target_hmm_id",
    "hmm_name",
    "hmm_accession",
    "hmm_source",
    "domain_color",
    "full_sequence_evalue",
    "full_sequence_bitscore",
    "full_sequence_bias",
    "domain_cevalue",
    "domain_ievalue",
    "domain_bitscore",
    "bitscore",
    "bias",
    "ali_from",
    "ali_to",
    "env_from",
    "env_to",
    "ali_length",
    "env_length",
    "env_minus_ali",
    "selected_hd_start",
    "selected_hd_end",
    "selected_coordinate_source",
    "n_terminal_length_before_hd",
    "homeodomain_length",
    "c_terminal_length_after_hd",
    "hd_type",
    "mobidb_status",
    "disorder_regions",
    "disorder_regions_json",
    "low_complexity_regions",
    "low_complexity_regions_json",
    "positive_polyelectrolyte_regions_json",
    "extended_regions_json",
    "disorder_fraction",
    "structured_fraction",
    "low_complexity_fraction",
    "positive_polyelectrolyte_fraction",
    "extended_fraction",
    "num_disorder_regions",
    "longest_disorder_region",
    "terminal_idr_tolerance",
    "total_disorder_residues",
    "n_terminal_idr_residues",
    "hd_overlapping_idr_residues",
    "internal_linker_idr_residues",
    "c_terminal_idr_residues",
    "n_terminal_idr_fraction",
    "hd_overlapping_idr_fraction",
    "internal_linker_idr_fraction",
    "c_terminal_idr_fraction",
    "n_terminal_disorder_fraction",
    "hd_region_disorder_fraction",
    "c_terminal_disorder_fraction",
    "disorder_class_summary",
    "deeploc_status",
    "predicted_localizations",
    "predicted_sorting_signals",
    "deeploc_nucleus_probability",
    "nucleus_probability",
    "is_nuclear",
    "has_putative_localization_signal",
    "has_predicted_nls",
    "has_deeploc_attention",
    "deeploc_attention_regions",
    "deeploc_attention_regions_json",
    "deeploc_attention_threshold",
    "deeploc_attention_threshold_direction",
    "deeploc_attention_score_column",
    "nls_regions",
    "nls_regions_json",
    "has_classical_nls",
    "has_bipartite_nls",
    "has_monopartite_nls",
    "classical_nls_count_raw",
    "classical_nls_count_merged",
    "bipartite_nls_count_merged",
    "monopartite_nls_count_merged",
    "classical_nls_regions_json",
    "bipartite_nls_regions_json",
    "monopartite_nls_regions_json",
    "best_classical_nls_score",
]


DOMAIN_HIT_COLUMNS = [
    "input_name",
    "source",
    "protein_id",
    "query_protein_id",
    "protein_header",
    "protein_length",
    "domain_id",
    "target_hmm_id",
    "hmm_name",
    "hmm_accession",
    "hmm_source",
    "domain_color",
    "full_sequence_evalue",
    "full_sequence_bitscore",
    "full_sequence_bias",
    "domain_ievalue",
    "domain_cevalue",
    "domain_bitscore",
    "bitscore",
    "bias",
    "ali_from",
    "ali_to",
    "env_from",
    "env_to",
    "ali_length",
    "env_length",
    "env_minus_ali",
    "selected_hd_start",
    "selected_hd_end",
    "selected_coordinate_source",
    "n_terminal_length_before_hd",
    "homeodomain_length",
    "c_terminal_length_after_hd",
    "hmmer_target_length",
    "domain_number",
    "domain_count",
    "accuracy",
    "target_description",
    "hd_type",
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
        prog="python -m hd_pipeline",
        description="Detect fungal homeodomains and optional DeepLoc nuclear localization predictions.",
    )
    parser.add_argument("--version", action="store_true", help="Print package version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run the configured pipeline.")
    run_parser.add_argument("--config", required=True, help="Path to a YAML pipeline config.")
    run_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level.",
    )
    run_parser.set_defaults(handler=run_command)
    return parser


def run_command(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    try:
        return _run_pipeline(Path(args.config))
    except ImportError as exc:
        LOGGER.error("Missing Python dependency: %s", exc)
        LOGGER.error("Install dependencies listed in requirements-hd-pipeline.txt.")
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI should report cleanly
        LOGGER.error("%s", exc)
        LOGGER.debug("Full traceback:", exc_info=True)
        return 1


def _run_pipeline(config_path: Path) -> int:
    import pandas as pd

    from .cnls_mapper import (
        disabled_columns as disabled_cnls_columns,
        no_hit_columns as no_hit_cnls_columns,
        run_cnls_mapper,
    )
    from .config import load_config
    from .deeploc import (
        disabled_columns as disabled_deeploc_columns,
        missing_prediction_columns as missing_deeploc_prediction_columns,
        merge_attention_regions,
        parse_attention_csv_dir,
        parse_deeploc_table,
        run_deeploc,
    )
    from .fasta import (
        read_all_fastas,
        records_by_key,
        write_combined_fasta,
        write_nterm_plus_homeodomain,
        write_records_from_rows,
    )
    from .hmmer import parse_domtblout, run_hmmsearch, select_best_hit
    from .mobidb_lite import (
        disabled_columns as disabled_mobidb_columns,
        missing_prediction_columns as missing_mobidb_prediction_columns,
        parse_mobidb_lite_output,
        run_mobidb_lite,
    )
    from .plotting import create_plots
    from .qc import build_qc_warnings

    config = load_config(config_path)
    outdir = config.output.outdir
    summary_dir = outdir / "summary"
    fasta_dir = outdir / "fasta"
    plots_dir = outdir / "plots"
    hmmer_dir = outdir / "intermediate" / "hmmer"
    deeploc_dir = outdir / "intermediate" / "deeploc"
    mobidb_dir = outdir / "intermediate" / "mobidb_lite"
    for directory in (summary_dir, fasta_dir, plots_dir, hmmer_dir, deeploc_dir, mobidb_dir):
        directory.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Reading FASTA inputs")
    protein_records = read_all_fastas(config.inputs)
    record_lookup = records_by_key(protein_records)
    LOGGER.info("Loaded %s proteins across %s inputs", len(protein_records), len(config.inputs))

    LOGGER.info("Running and parsing HMMER searches")
    all_hits = []
    for input_config in config.inputs:
        for domain in config.domains:
            domtblout = run_hmmsearch(
                fasta=input_config.fasta,
                domain=domain,
                hmmer=config.hmmer,
                output_dir=hmmer_dir,
                input_name=input_config.name,
            )
            all_hits.extend(parse_domtblout(domtblout, input_config.name, domain, config.hmmer))

    hits_by_key: dict[tuple[str, str], list[object]] = defaultdict(list)
    for hit in all_hits:
        hits_by_key[(hit.input_name, hit.protein_id)].append(hit)

    LOGGER.info("Running DeepLoc: %s", "enabled" if config.deeploc.enabled else "disabled")
    deeploc_predictions_by_id: dict[str, object] = {}
    combined_deeploc_fasta: Path | None = None
    all_protein_ids = [record.protein_id for record in protein_records]
    if config.deeploc.enabled:
        combined_deeploc_fasta = deeploc_dir / "combined_deeploc_input.fasta"
        write_combined_fasta(protein_records, combined_deeploc_fasta)
        deeploc_table = run_deeploc(combined_deeploc_fasta, config.deeploc, deeploc_dir)
        deeploc_predictions_by_id = parse_deeploc_table(
            deeploc_table,
            protein_ids=all_protein_ids,
            nucleus_probability_threshold=config.deeploc.nucleus_probability_threshold,
        )
        attention_regions = parse_attention_csv_dir(
            config.deeploc.attention_csv_dir,
            protein_ids=all_protein_ids,
            deeploc=config.deeploc,
            deeploc_output_dir=deeploc_dir,
            prediction_table=deeploc_table,
        )
        deeploc_predictions_by_id = merge_attention_regions(
            deeploc_predictions_by_id,
            attention_regions,
            config.deeploc,
        )

    LOGGER.info("Running MobiDB-lite: %s", "enabled" if config.mobidb_lite.enabled else "disabled")
    mobidb_predictions_by_id: dict[str, object] = {}
    if config.mobidb_lite.enabled:
        mobidb_fasta = combined_deeploc_fasta or (mobidb_dir / "combined_mobidb_input.fasta")
        if not mobidb_fasta.exists():
            write_combined_fasta(protein_records, mobidb_fasta)
        protein_lengths = {record.protein_id: record.length for record in protein_records}
        mobidb_output = run_mobidb_lite(mobidb_fasta, config.mobidb_lite, mobidb_dir)
        mobidb_predictions_by_id = parse_mobidb_lite_output(mobidb_output, protein_lengths)

    rows = []
    for record in protein_records:
        key = (record.input_name, record.protein_id)
        protein_hits = hits_by_key.get(key, [])
        best_hit = select_best_hit(protein_hits, config.hmmer.filter_mode)
        row = _base_row(record, len(protein_hits))
        if best_hit is not None:
            row.update(_hit_columns(best_hit, record.length))
        row["hd_type"] = infer_hd_type(row, config.plots.hd_type_patterns)

        if config.mobidb_lite.enabled:
            mobidb_prediction = mobidb_predictions_by_id.get(record.protein_id)
            row.update(
                mobidb_prediction.to_columns(
                    record.length,
                    row.get("selected_hd_start"),
                    row.get("selected_hd_end"),
                    config.mobidb_lite.terminal_idr_tolerance,
                )
                if mobidb_prediction is not None
                else missing_mobidb_prediction_columns()
            )
        else:
            row.update(disabled_mobidb_columns())

        if config.deeploc.enabled:
            prediction = deeploc_predictions_by_id.get(record.protein_id)
            row.update(prediction.to_columns() if prediction is not None else missing_deeploc_prediction_columns())
        else:
            row.update(disabled_deeploc_columns())
        rows.append(row)

    if config.cnls_mapper.enabled:
        LOGGER.info("Running cNLS Mapper web-client")
        cnls_columns_by_key = run_cnls_mapper(
            protein_records,
            config.cnls_mapper,
            outdir / "raw" / "cnls_mapper_html",
            summary_dir,
        )
        default_cnls_columns = no_hit_cnls_columns
    else:
        cnls_columns_by_key = {}
        default_cnls_columns = disabled_cnls_columns

    for row in rows:
        key = (str(row["input_name"]), str(row["protein_id"]))
        row.update(cnls_columns_by_key.get(key, default_cnls_columns()))

    domain_hit_rows = [
        _domain_hit_row(hit, record_lookup.get((hit.input_name, hit.protein_id)), config.plots.hd_type_patterns)
        for hit in all_hits
    ]
    domain_hits_df = pd.DataFrame(domain_hit_rows)
    for column in DOMAIN_HIT_COLUMNS:
        if column not in domain_hits_df.columns:
            domain_hits_df[column] = None
    domain_hits_df = domain_hits_df[DOMAIN_HIT_COLUMNS]

    summary_df = pd.DataFrame(rows)
    for column in SUMMARY_COLUMNS:
        if column not in summary_df.columns:
            summary_df[column] = None
    summary_df = summary_df[SUMMARY_COLUMNS]

    LOGGER.info("Writing summary tables")
    summary_tsv = summary_dir / "homeodomain_predictions.tsv"
    summary_csv = summary_dir / "homeodomain_predictions.csv"
    summary_df.to_csv(summary_tsv, sep="\t", index=False)
    summary_df.to_csv(summary_csv, index=False)
    domain_hits_df.to_csv(summary_dir / "hmmer_domain_hits.tsv", sep="\t", index=False)
    domain_hits_df.to_csv(summary_dir / "hmmer_domain_hits.csv", index=False)

    no_hd_df = summary_df[~summary_df["has_homeodomain"].fillna(False)].copy()
    if config.deeploc.enabled:
        no_nls_mask = ~summary_df["has_putative_localization_signal"].fillna(False)
        no_attention_mask = ~summary_df["has_deeploc_attention"].fillna(False)
    else:
        no_nls_mask = pd.Series(False, index=summary_df.index)
        no_attention_mask = pd.Series(False, index=summary_df.index)
    no_nls_df = summary_df[no_nls_mask].copy()
    no_attention_df = summary_df[no_attention_mask].copy()
    no_hd_and_no_nls_df = summary_df[(~summary_df["has_homeodomain"].fillna(False)) & no_nls_mask].copy()
    multiple_hd_df = summary_df[summary_df["number_of_detected_hd_hits"].fillna(0).astype(int) > 1].copy()

    _write_tsv(no_hd_df, summary_dir / "proteins_without_hd.tsv")
    _write_tsv(no_nls_df, summary_dir / "proteins_without_nls.tsv")
    _write_tsv(no_attention_df, summary_dir / "proteins_without_deeploc_attention.tsv")
    _write_tsv(no_hd_and_no_nls_df, summary_dir / "proteins_without_hd_and_nls.tsv")
    _write_tsv(multiple_hd_df, summary_dir / "proteins_with_multiple_hd_hits.tsv")

    qc_warnings = build_qc_warnings(
        summary_df.to_dict("records"),
        qc_config=config.qc,
        deeploc_enabled=config.deeploc.enabled,
    )
    qc_df = pd.DataFrame([warning.to_dict() for warning in qc_warnings])
    if qc_df.empty:
        qc_df = pd.DataFrame(columns=["input_name", "protein_id", "category", "message", "value"])
    qc_df.to_csv(summary_dir / "qc_warnings.tsv", sep="\t", index=False)
    _log_qc_counts(qc_warnings)

    LOGGER.info("Writing FASTA extracts")
    summary_rows = summary_df.to_dict("records")
    write_nterm_plus_homeodomain(
        summary_rows,
        record_lookup,
        fasta_dir / "nterm_plus_homeodomain.fasta",
    )
    write_records_from_rows(
        no_hd_df.to_dict("records"),
        record_lookup,
        fasta_dir / "proteins_without_hd.fasta",
    )
    write_records_from_rows(
        no_nls_df.to_dict("records"),
        record_lookup,
        fasta_dir / "proteins_without_nls.fasta",
    )
    write_records_from_rows(
        no_attention_df.to_dict("records"),
        record_lookup,
        fasta_dir / "proteins_without_deeploc_attention.fasta",
    )
    write_records_from_rows(
        no_hd_and_no_nls_df.to_dict("records"),
        record_lookup,
        fasta_dir / "proteins_without_hd_and_nls.fasta",
    )

    if config.plots.enabled:
        LOGGER.info("Creating plots")
        plot_paths = create_plots(summary_df, config.plots, plots_dir, domain_hits_df=domain_hits_df)
        LOGGER.info("Wrote %s plot files", len(plot_paths))

    LOGGER.info("Pipeline complete: %s", outdir)
    return 0


def _base_row(record, hit_count: int) -> dict[str, object]:
    return {
        "input_name": record.input_name,
        "source": record.input_name,
        "protein_id": record.protein_id,
        "query_protein_id": record.protein_id,
        "protein_header": record.header,
        "protein_length": record.length,
        "has_homeodomain": hit_count > 0,
        "number_of_detected_hd_hits": hit_count,
        "domain_id": "",
        "target_hmm_id": "",
        "hmm_name": "",
        "hmm_accession": "",
        "hmm_source": "",
        "domain_color": "",
        "full_sequence_evalue": None,
        "full_sequence_bitscore": None,
        "full_sequence_bias": None,
        "domain_cevalue": None,
        "domain_ievalue": None,
        "domain_bitscore": None,
        "bitscore": None,
        "bias": None,
        "ali_from": None,
        "ali_to": None,
        "env_from": None,
        "env_to": None,
        "ali_length": None,
        "env_length": None,
        "env_minus_ali": None,
        "selected_hd_start": None,
        "selected_hd_end": None,
        "selected_coordinate_source": "",
        "n_terminal_length_before_hd": None,
        "homeodomain_length": None,
        "c_terminal_length_after_hd": None,
        "hd_type": "",
    }


def _hit_columns(hit, protein_length: int) -> dict[str, object]:
    hd_length = hit.selected_hd_end - hit.selected_hd_start + 1
    return {
        "domain_id": hit.domain_id,
        "target_hmm_id": hit.target_hmm_id,
        "hmm_name": hit.hmm_name,
        "hmm_accession": hit.hmm_accession,
        "hmm_source": hit.hmm_source,
        "domain_color": hit.domain_color,
        "full_sequence_evalue": hit.full_sequence_evalue,
        "full_sequence_bitscore": hit.full_sequence_bitscore,
        "full_sequence_bias": hit.full_sequence_bias,
        "domain_cevalue": hit.domain_cevalue,
        "domain_ievalue": hit.domain_ievalue,
        "domain_bitscore": hit.domain_bitscore,
        "bitscore": hit.bitscore,
        "bias": hit.bias,
        "ali_from": hit.ali_from,
        "ali_to": hit.ali_to,
        "env_from": hit.env_from,
        "env_to": hit.env_to,
        "ali_length": hit.ali_length,
        "env_length": hit.env_length,
        "env_minus_ali": hit.env_minus_ali,
        "selected_hd_start": hit.selected_hd_start,
        "selected_hd_end": hit.selected_hd_end,
        "selected_coordinate_source": hit.selected_coordinate_source,
        "n_terminal_length_before_hd": hit.selected_hd_start - 1,
        "homeodomain_length": hd_length,
        "c_terminal_length_after_hd": protein_length - hit.selected_hd_end,
    }


def _domain_hit_row(hit, record, hd_type_patterns: dict[str, str]) -> dict[str, object]:
    protein_length = record.length if record is not None else hit.hmmer_target_length
    hd_length = hit.selected_hd_end - hit.selected_hd_start + 1
    row = {
        "input_name": hit.input_name,
        "source": hit.input_name,
        "protein_id": hit.protein_id,
        "query_protein_id": hit.query_protein_id,
        "protein_header": record.header if record is not None else "",
        "protein_length": protein_length,
        "domain_id": hit.domain_id,
        "target_hmm_id": hit.target_hmm_id,
        "hmm_name": hit.hmm_name,
        "hmm_accession": hit.hmm_accession,
        "hmm_source": hit.hmm_source,
        "domain_color": hit.domain_color,
        "full_sequence_evalue": hit.full_sequence_evalue,
        "full_sequence_bitscore": hit.full_sequence_bitscore,
        "full_sequence_bias": hit.full_sequence_bias,
        "domain_ievalue": hit.domain_ievalue,
        "domain_cevalue": hit.domain_cevalue,
        "domain_bitscore": hit.domain_bitscore,
        "bitscore": hit.bitscore,
        "bias": hit.bias,
        "ali_from": hit.ali_from,
        "ali_to": hit.ali_to,
        "env_from": hit.env_from,
        "env_to": hit.env_to,
        "ali_length": hit.ali_length,
        "env_length": hit.env_length,
        "env_minus_ali": hit.env_minus_ali,
        "selected_hd_start": hit.selected_hd_start,
        "selected_hd_end": hit.selected_hd_end,
        "selected_coordinate_source": hit.selected_coordinate_source,
        "n_terminal_length_before_hd": hit.selected_hd_start - 1,
        "homeodomain_length": hd_length,
        "c_terminal_length_after_hd": protein_length - hit.selected_hd_end,
        "hmmer_target_length": hit.hmmer_target_length,
        "domain_number": hit.domain_number,
        "domain_count": hit.domain_count,
        "accuracy": hit.accuracy,
        "target_description": hit.target_description,
    }
    row["hd_type"] = infer_hd_type(row, hd_type_patterns)
    return row


def _write_tsv(frame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False)


def _log_qc_counts(warnings: Iterable[object]) -> None:
    counts = Counter(warning.category for warning in warnings)
    for category, count in sorted(counts.items()):
        LOGGER.warning("QC %s: %s", category, count)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

