"""Reuse Stage-04 HD assignment semantics for candidate reference proteins."""

from __future__ import annotations

import logging
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .io_utils import write_fasta_atomic
from .models import CandidateProtein

PREDICTION_DIR = Path(__file__).resolve().parents[2] / "hd_gene_prediction" / "04_prediction"
if str(PREDICTION_DIR) not in sys.path:
    sys.path.insert(0, str(PREDICTION_DIR))

from hmmer import (  # noqa: E402
    HmmModel,
    auxiliary_evidence,
    build_hmmsearch_command,
    discover_homeodomain_models,
    full_sequence_metrics,
    parse_domtblout,
)
from validation import FullLengthThresholds, assign_hd_type  # noqa: E402

LOGGER = logging.getLogger("hd_reference_expansion.hmmer")

FULL_HMM_COLUMNS = (
    "locus", "accession", "sequence_sha256", "hd_assignment",
    "full_hd1_score", "full_hd1_evalue", "full_hd1_threshold", "full_hd1_valid",
    "full_hd2_score", "full_hd2_evalue", "full_hd2_threshold", "full_hd2_valid",
    "threshold_metric", "ranking_metric",
)

AUXILIARY_COLUMNS = (
    "locus", "accession", "gene_label", "hd_assignment", "model_key",
    "hmm_name", "score", "best_domain_evalue", "threshold_metric",
    "threshold", "valid", "regions",
)


def _candidate_id(candidate: CandidateProtein) -> str:
    return "cand_" + candidate.sequence_sha256[:20]


def _write_unique_candidates(path: Path, candidates: Iterable[CandidateProtein]) -> dict[str, list[CandidateProtein]]:
    by_id: dict[str, list[CandidateProtein]] = defaultdict(list)
    for candidate in candidates:
        by_id[_candidate_id(candidate)].append(candidate)
    write_fasta_atomic(path, (
        (identifier, "", values[0].sequence)
        for identifier, values in sorted(by_id.items())
    ))
    return by_id


def _run_model(executable: Path, model: HmmModel, fasta: Path, work_dir: Path, cpus: int):
    domtblout = work_dir / f"{model.key}.domtblout"
    command = build_hmmsearch_command(executable, model, fasta, domtblout, cpus)
    stdout = work_dir / f"{model.key}.stdout.txt"
    stderr = work_dir / f"{model.key}.stderr.txt"
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        subprocess.run(command, stdout=out, stderr=err, check=True)
    return command, parse_domtblout(domtblout, model.key)


def _threshold_metric(block: dict) -> str:
    return "evalue" if block.get("maximum_evalue") is not None else "bit_score"


def _threshold_value(block: dict) -> float:
    key = "maximum_evalue" if _threshold_metric(block) == "evalue" else "minimum_score"
    return float(block[key])


def _configured_model(key: str, block: dict) -> HmmModel:
    if _threshold_metric(block) == "evalue":
        return HmmModel(
            key, Path(block["path"]), minimum_score=0.0,
            maximum_domain_evalue=float(block["maximum_evalue"]),
        )
    return HmmModel(key, Path(block["path"]), float(block["minimum_score"]))


def run_full_hmms(
    candidates: list[CandidateProtein], config: dict, work_dir: Path, cpus: int,
) -> list[list[str]]:
    if not candidates:
        return []
    fasta = work_dir / "filtered_candidates.faa"
    by_id = _write_unique_candidates(fasta, candidates)
    executable = Path(config["executable"])
    models = {
        key: _configured_model(key, config[key])
        for key in ("full_hd1", "full_hd2")
    }
    commands: list[list[str]] = []
    hits_by_model = {}
    for key in ("full_hd1", "full_hd2"):
        command, hits = _run_model(executable, models[key], fasta, work_dir, cpus)
        commands.append(command)
        grouped: dict[str, list] = defaultdict(list)
        for hit in hits:
            grouped[hit.protein_id].append(hit)
        hits_by_model[key] = grouped
    threshold_metric = _threshold_metric(config["full_hd1"])
    thresholds = FullLengthThresholds(
        _threshold_value(config["full_hd1"]),
        _threshold_value(config["full_hd2"]),
        metric=threshold_metric,
    )
    for identifier, values in by_id.items():
        hd1_score, hd1_evalue = full_sequence_metrics(hits_by_model["full_hd1"].get(identifier, ()))
        hd2_score, hd2_evalue = full_sequence_metrics(hits_by_model["full_hd2"].get(identifier, ()))
        assignment = assign_hd_type(
            hd1_score, hd2_score, thresholds,
            ranking_metric=config["ranking_metric"],
            hd1_evalue=hd1_evalue, hd2_evalue=hd2_evalue,
        )
        for candidate in values:
            candidate.hd_assignment = assignment.assignment
            candidate.full_hd1_score = assignment.hd1_score
            candidate.full_hd1_evalue = assignment.hd1_evalue
            candidate.full_hd1_valid = assignment.hd1_valid
            candidate.full_hd2_score = assignment.hd2_score
            candidate.full_hd2_evalue = assignment.hd2_evalue
            candidate.full_hd2_valid = assignment.hd2_valid
    return commands


def full_hmm_row(candidate: CandidateProtein, config: dict) -> dict[str, object]:
    return {
        "locus": candidate.locus, "accession": candidate.accession,
        "sequence_sha256": candidate.sequence_sha256,
        "hd_assignment": candidate.hd_assignment,
        "full_hd1_score": "" if candidate.full_hd1_score is None else candidate.full_hd1_score,
        "full_hd1_evalue": "" if candidate.full_hd1_evalue is None else candidate.full_hd1_evalue,
        "full_hd1_threshold": _threshold_value(config["full_hd1"]),
        "full_hd1_valid": str(candidate.full_hd1_valid).lower(),
        "full_hd2_score": "" if candidate.full_hd2_score is None else candidate.full_hd2_score,
        "full_hd2_evalue": "" if candidate.full_hd2_evalue is None else candidate.full_hd2_evalue,
        "full_hd2_threshold": _threshold_value(config["full_hd2"]),
        "full_hd2_valid": str(candidate.full_hd2_valid).lower(),
        "threshold_metric": _threshold_metric(config["full_hd1"]),
        "ranking_metric": config["ranking_metric"],
    }


def _relevant_model_keys(candidate: CandidateProtein, homeodomain_models: dict[str, HmmModel]) -> tuple[str, ...]:
    general = tuple(sorted(set(homeodomain_models) - {"degenerate_hd1_homeodomain", "homeodomain_kn"}))
    if candidate.locus == "mat_Aa" and candidate.hd_assignment == "HD1":
        return ("aa_hd1_nterm", "degenerate_hd1_homeodomain")
    if candidate.locus == "mat_Aa" and candidate.hd_assignment == "HD2":
        return ("aa_hd2_nterm",) + general
    if candidate.locus == "mat_Ab" and candidate.hd_assignment in {"HD1", "HD2"}:
        return tuple(sorted(set(homeodomain_models) - {"degenerate_hd1_homeodomain"}))
    return ()


def run_auxiliary_hmms(
    candidates: list[CandidateProtein], config: dict, work_dir: Path, cpus: int,
) -> tuple[list[list[str]], list[dict[str, object]]]:
    auxiliary = config["auxiliary"]
    if not auxiliary["enabled"]:
        return [], []
    homeodomains = discover_homeodomain_models(Path(auxiliary["homeodomain_directory"]))
    models = dict(homeodomains)
    models["aa_hd1_nterm"] = _configured_model(
        "aa_hd1_nterm", auxiliary["aa_hd1_nterm"]
    )
    models["aa_hd2_nterm"] = _configured_model(
        "aa_hd2_nterm", auxiliary["aa_hd2_nterm"]
    )
    model_candidates: dict[str, list[CandidateProtein]] = defaultdict(list)
    for candidate in candidates:
        for key in _relevant_model_keys(candidate, homeodomains):
            model_candidates[key].append(candidate)
    commands: list[list[str]] = []
    rows: list[dict[str, object]] = []
    valid_by_candidate: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for key in sorted(model_candidates):
        subset = model_candidates[key]
        fasta = work_dir / f"aux_{key}.faa"
        by_id = _write_unique_candidates(fasta, subset)
        command, hits = _run_model(Path(config["executable"]), models[key], fasta, work_dir, cpus)
        commands.append(command)
        grouped: dict[str, list] = defaultdict(list)
        for hit in hits:
            grouped[hit.protein_id].append(hit)
        for identifier, values in by_id.items():
            evidence = auxiliary_evidence(
                models[key], grouped.get(identifier, ()),
                merge_fragments=(key == "degenerate_hd1_homeodomain"),
                maximum_domain_evalue=models[key].maximum_domain_evalue,
            )
            regions = ";".join(
                f"{region.start}-{region.end}:{region.score:g}" for region in evidence.regions
            )
            best_domain_evalue = min(
                (region.best_evalue for region in evidence.regions
                 if region.best_evalue is not None),
                default=None,
            )
            threshold_metric = (
                "evalue" if models[key].maximum_domain_evalue is not None else "bit_score"
            )
            threshold = (
                models[key].maximum_domain_evalue
                if threshold_metric == "evalue" else models[key].minimum_score
            )
            for candidate in values:
                valid_by_candidate[(candidate.locus, candidate.accession)].append(evidence.valid)
                rows.append({
                    "locus": candidate.locus, "accession": candidate.accession,
                    "gene_label": candidate.gene_label,
                    "hd_assignment": candidate.hd_assignment,
                    "model_key": key, "hmm_name": evidence.hmm_name,
                    "score": "" if evidence.score is None else evidence.score,
                    "best_domain_evalue": (
                        "" if best_domain_evalue is None else best_domain_evalue
                    ),
                    "threshold_metric": threshold_metric,
                    "threshold": threshold,
                    "valid": str(evidence.valid).lower(), "regions": regions,
                })
    for candidate in candidates:
        checks = valid_by_candidate.get((candidate.locus, candidate.accession), [])
        if not checks:
            candidate.auxiliary_status = "not_applicable"
        elif all(checks):
            candidate.auxiliary_status = "pass"
        else:
            candidate.auxiliary_status = "warnings"
            candidate.auxiliary_flags = ("one_or_more_expected_component_hmms_missing",)
    return commands, rows
