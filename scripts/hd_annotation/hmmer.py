"""HMMER execution and domtblout parsing."""

from __future__ import annotations

import logging
import re
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import DomainConfig, HmmerConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class HmmerHit:
    input_name: str
    protein_id: str
    domain_id: str
    hmm_name: str
    hmm_accession: str
    hmm_source: str
    domain_color: str
    query_protein_id: str
    target_hmm_id: str
    full_sequence_evalue: float
    full_sequence_bitscore: float
    full_sequence_bias: float
    domain_cevalue: float
    domain_ievalue: float
    domain_bitscore: float
    bitscore: float
    bias: float
    hmm_from: int
    hmm_to: int
    ali_from: int
    ali_to: int
    env_from: int
    env_to: int
    ali_length: int
    env_length: int
    env_minus_ali: int
    selected_hd_start: int
    selected_hd_end: int
    selected_coordinate_source: str
    hmmer_target_length: int
    domain_number: int
    domain_count: int
    accuracy: float | None
    target_description: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_hmmsearch_command(
    executable: str,
    domtblout: Path,
    domain_hmm: Path,
    fasta: Path,
    hmmer: HmmerConfig,
) -> list[str]:
    """Build the local hmmsearch command from config options."""

    command = [executable, "--domtblout", str(domtblout)]

    if hmmer.use_cut_ga:
        command.append("--cut_ga")
    if hmmer.use_cut_tc:
        command.append("--cut_tc")
    if hmmer.use_cut_nc:
        command.append("--cut_nc")

    _append_hmmer_option(command, "-E", hmmer.report_seq_evalue)
    _append_hmmer_option(command, "--domE", hmmer.report_dom_evalue)
    _append_hmmer_option(command, "--incE", hmmer.include_seq_evalue)
    _append_hmmer_option(command, "--incdomE", hmmer.include_dom_evalue)
    _append_hmmer_option(command, "-T", hmmer.report_seq_bitscore)
    _append_hmmer_option(command, "--domT", hmmer.report_dom_bitscore)
    _append_hmmer_option(command, "--incT", hmmer.include_seq_bitscore)
    _append_hmmer_option(command, "--incdomT", hmmer.include_dom_bitscore)

    _append_hmmer_option(command, "-Z", hmmer.database_size)
    _append_hmmer_option(command, "--domZ", hmmer.domain_database_size)
    _append_hmmer_option(command, "--cpu", hmmer.cpu)

    command.extend(hmmer.extra_args)
    command.extend([str(domain_hmm), str(fasta)])
    return command


def run_hmmsearch(
    fasta: Path,
    domain: DomainConfig,
    hmmer: HmmerConfig,
    output_dir: Path,
    input_name: str,
) -> Path:
    """Run hmmsearch and return the domtblout path."""

    executable = shutil.which(hmmer.executable)
    if executable is None:
        raise RuntimeError(
            f"HMMER executable not found: {hmmer.executable}. "
            "Install HMMER or set hmmer.executable in the config."
        )
    if not fasta.exists():
        raise FileNotFoundError(f"Input FASTA does not exist: {fasta}")
    if not domain.hmm.exists():
        raise FileNotFoundError(f"HMM file does not exist: {domain.hmm}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_safe_filename(input_name)}__{_safe_filename(domain.id)}"
    domtblout = output_dir / f"{stem}.domtblout"
    log_path = output_dir / f"{stem}.hmmsearch.log"

    command = build_hmmsearch_command(executable, domtblout, domain.hmm, fasta, hmmer)
    command_text = shlex.join(command)

    LOGGER.info("Running HMMER: %s", command_text)
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(f"$ {command_text}\n\n{completed.stdout or ''}", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"hmmsearch failed for input `{input_name}` and domain `{domain.id}` "
            f"with exit code {completed.returncode}. See {log_path}"
        )
    return domtblout


def parse_domtblout(
    domtblout: Path,
    input_name: str,
    domain: DomainConfig,
    hmmer: HmmerConfig,
) -> list[HmmerHit]:
    """Parse a HMMER --domtblout file, retaining hits that pass configured thresholds."""

    hits: list[HmmerHit] = []
    selected_source = "envelope" if hmmer.use_envelope_coordinates else "alignment"

    with domtblout.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split(maxsplit=22)
            if len(fields) < 22:
                LOGGER.warning("Skipping malformed domtblout line %s in %s", line_number, domtblout)
                continue

            full_evalue = _parse_float(fields[6])
            full_sequence_bitscore = _parse_float(fields[7])
            domain_cevalue = _parse_float(fields[11])
            domain_ievalue = _parse_float(fields[12])
            domain_bitscore = _parse_float(fields[13])
            if not passes_hmmer_filter(
                hmmer,
                full_sequence_evalue=full_evalue,
                domain_ievalue=domain_ievalue,
                domain_cevalue=domain_cevalue,
                full_sequence_bitscore=full_sequence_bitscore,
                domain_bitscore=domain_bitscore,
            ):
                continue

            ali_from = _parse_int(fields[17])
            ali_to = _parse_int(fields[18])
            env_from = _parse_int(fields[19])
            env_to = _parse_int(fields[20])
            ali_length = ali_to - ali_from + 1
            env_length = env_to - env_from + 1
            env_minus_ali = env_length - ali_length
            if hmmer.use_envelope_coordinates:
                selected_start, selected_end = env_from, env_to
            else:
                selected_start, selected_end = ali_from, ali_to

            target_description = fields[22] if len(fields) >= 23 else ""
            hits.append(
                HmmerHit(
                    input_name=input_name,
                    protein_id=fields[0],
                    domain_id=domain.id,
                    hmm_name=fields[3],
                    hmm_accession=fields[4],
                    hmm_source=domain.source,
                    domain_color=domain.color,
                    query_protein_id=fields[0],
                    target_hmm_id=fields[3],
                    full_sequence_evalue=full_evalue,
                    full_sequence_bitscore=full_sequence_bitscore,
                    full_sequence_bias=_parse_float(fields[8]),
                    domain_cevalue=domain_cevalue,
                    domain_ievalue=domain_ievalue,
                    domain_bitscore=domain_bitscore,
                    bitscore=domain_bitscore,
                    bias=_parse_float(fields[14]),
                    hmm_from=_parse_int(fields[15]),
                    hmm_to=_parse_int(fields[16]),
                    ali_from=ali_from,
                    ali_to=ali_to,
                    env_from=env_from,
                    env_to=env_to,
                    ali_length=ali_length,
                    env_length=env_length,
                    env_minus_ali=env_minus_ali,
                    selected_hd_start=selected_start,
                    selected_hd_end=selected_end,
                    selected_coordinate_source=selected_source,
                    hmmer_target_length=_parse_int(fields[2]),
                    domain_number=_parse_int(fields[9]),
                    domain_count=_parse_int(fields[10]),
                    accuracy=_parse_optional_float(fields[21]),
                    target_description=target_description,
                )
            )

    LOGGER.info("Parsed %s passing HMMER hits from %s", len(hits), domtblout)
    return hits


def passes_hmmer_filter(
    hmmer: HmmerConfig,
    *,
    full_sequence_evalue: float,
    domain_ievalue: float,
    domain_cevalue: float,
    full_sequence_bitscore: float,
    domain_bitscore: float,
) -> bool:
    """Return whether parsed HMMER metrics pass the configured filter mode."""

    mode = hmmer.filter_mode.lower()
    if mode == "none":
        return True
    if mode == "evalue":
        checks: list[bool] = []
        if hmmer.seq_evalue is not None:
            checks.append(full_sequence_evalue <= hmmer.seq_evalue)
        if hmmer.domain_ievalue is not None:
            checks.append(domain_ievalue <= hmmer.domain_ievalue)
        if hmmer.domain_cevalue is not None:
            checks.append(domain_cevalue <= hmmer.domain_cevalue)
        if not checks:
            raise ValueError(
                "HMMER evalue filtering requires seq_evalue, domain_ievalue, or domain_cevalue."
            )
        return all(checks)
    if mode == "bitscore":
        checks = []
        if hmmer.seq_bitscore is not None:
            checks.append(full_sequence_bitscore >= hmmer.seq_bitscore)
        if hmmer.dom_bitscore is not None:
            checks.append(domain_bitscore >= hmmer.dom_bitscore)
        if not checks:
            raise ValueError("HMMER bitscore filtering requires seq_bitscore or dom_bitscore.")
        return all(checks)
    raise ValueError(f"Unsupported HMMER filter mode: {hmmer.filter_mode}")


def select_best_hit(hits: Iterable[HmmerHit], filter_mode: str = "evalue") -> HmmerHit | None:
    """Select the best passing hit using the active filtering mode's primary score."""

    hit_list = list(hits)
    if not hit_list:
        return None
    mode = str(filter_mode or "evalue").lower()
    if mode == "bitscore":
        return sorted(
            hit_list,
            key=lambda hit: (-hit.domain_bitscore, hit.domain_ievalue, hit.selected_hd_start),
        )[0]
    return sorted(
        hit_list,
        key=lambda hit: (hit.domain_ievalue, -hit.domain_bitscore, hit.selected_hd_start),
    )[0]


def _append_hmmer_option(command: list[str], option: str, value: float | int | None) -> None:
    if value is None:
        return
    command.extend([option, _format_hmmer_cli_value(value)])


def _format_hmmer_cli_value(value: float | int) -> str:
    if isinstance(value, float):
        return f"{value:.15g}"
    return str(value)


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Could not parse HMMER float value `{value}`") from exc


def _parse_optional_float(value: str) -> float | None:
    if value in {"-", ""}:
        return None
    return _parse_float(value)


def _parse_int(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Could not parse HMMER integer value `{value}`") from exc


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unnamed"

