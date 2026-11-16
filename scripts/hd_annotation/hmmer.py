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

from .config import DomainConfig, HmmerConfig, PostFilterConfig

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
    hmm_model_length: int
    hmm_alignment_length: int
    hmm_coverage: float
    ali_from: int
    ali_to: int
    sequence_alignment_length: int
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


@dataclass(frozen=True)
class HdCandidate:
    """One biological HD candidate supported by one or more profile hits."""

    input_name: str
    protein_id: str
    candidate_number: int
    representative_hit: HmmerHit
    raw_hit_count: int
    supporting_hmms: tuple[str, ...]
    support_intersection_start: int | None
    support_intersection_end: int | None
    support_union_start: int
    support_union_end: int
    component_hits: tuple[HmmerHit, ...]

    @property
    def number_of_supporting_hmms(self) -> int:
        return len(self.supporting_hmms)

    @property
    def representative_fragments(self) -> tuple[HmmerHit, ...]:
        """Fragments belonging to the selected profile within this candidate."""

        representative = self.representative_hit
        return tuple(
            hit for hit in self.component_hits
            if hit.domain_id == representative.domain_id
            and hit.hmm_name == representative.hmm_name
            and hit.hmm_accession == representative.hmm_accession
        )

    @property
    def selected_hmm_fragment_count(self) -> int:
        return len(self.representative_fragments)

    @property
    def selected_hmm_coverage(self) -> float:
        fragments = self.representative_fragments
        covered = _interval_union_length((hit.hmm_from, hit.hmm_to) for hit in fragments)
        return covered / self.representative_hit.hmm_model_length

    def to_dict(self, analysis_group: str = "") -> dict[str, object]:
        hit = self.representative_hit
        return {
            "input_name": self.input_name,
            "protein_id": self.protein_id,
            "analysis_group": analysis_group,
            "candidate_number": self.candidate_number,
            "representative_hmm": hit.domain_id,
            "representative_hmm_source": hit.hmm_source,
            "selected_hd_start": self.support_union_start,
            "selected_hd_end": self.support_union_end,
            "selected_hd_length": self.support_union_end - self.support_union_start + 1,
            "selected_hmm_fragment_count": self.selected_hmm_fragment_count,
            "selected_hmm_coverage": self.selected_hmm_coverage,
            "selected_domain_ievalue": hit.domain_ievalue,
            "selected_domain_bitscore": hit.domain_bitscore,
            "raw_hit_count": self.raw_hit_count,
            "number_of_supporting_hmms": self.number_of_supporting_hmms,
            "supporting_hmms": ";".join(self.supporting_hmms),
            "support_intersection_start": self.support_intersection_start,
            "support_intersection_end": self.support_intersection_end,
            "support_union_start": self.support_union_start,
            "support_union_end": self.support_union_end,
        }


def build_hmmsearch_command(
    executable: str,
    domtblout: Path,
    domain: DomainConfig,
    fasta: Path,
    hmmer: HmmerConfig,
) -> list[str]:
    """Build ``hmmsearch`` arguments using only the profile's internal cutoff."""

    command = [executable, "--domtblout", str(domtblout)]
    mode = domain.internal_threshold.mode
    if mode != "default":
        command.append(f"--{mode}")
    if hmmer.cpus is not None:
        command.extend(["--cpu", str(hmmer.cpus)])
    command.extend([str(domain.hmm), str(fasta)])
    return command


def run_hmmsearch(
    fasta: Path,
    domain: DomainConfig,
    hmmer: HmmerConfig,
    output_dir: Path,
    input_name: str,
    output_label: str | None = None,
) -> Path:
    """Run hmmsearch and return the domtblout path."""

    if not domain.hmm.exists():
        raise FileNotFoundError(f"HMM file does not exist: {domain.hmm}")
    validate_internal_threshold_metadata(domain)
    executable = shutil.which(hmmer.executable)
    if executable is None:
        raise RuntimeError(
            f"HMMER executable not found: {hmmer.executable}. "
            "Install HMMER or set hmmer.executable in the config."
        )
    if not fasta.exists():
        raise FileNotFoundError(f"Input FASTA does not exist: {fasta}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_safe_filename(output_label or input_name)}__{_safe_filename(domain.id)}"
    domtblout = output_dir / f"{stem}.domtblout"
    log_path = output_dir / f"{stem}.hmmsearch.log"

    command = build_hmmsearch_command(executable, domtblout, domain, fasta, hmmer)
    command_text = shlex.join(command)

    inputs_older_than_output = (
        domtblout.exists()
        and domtblout.stat().st_mtime >= fasta.stat().st_mtime
        and domtblout.stat().st_mtime >= domain.hmm.stat().st_mtime
    )
    if hmmer.reuse_existing and inputs_older_than_output and log_path.exists():
        first_log_line = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        if first_log_line == [f"$ {command_text}"]:
            LOGGER.info("Reusing existing HMMER domtblout with matching command: %s", domtblout)
            return domtblout
        LOGGER.info("HMMER command changed; regenerating %s", domtblout)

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
) -> list[HmmerHit]:
    """Parse domtblout and apply this profile's explicit pipeline post-filter."""

    hits: list[HmmerHit] = []
    selected_source = "alignment"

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
            if not passes_post_filter(
                domain.post_filter,
                full_sequence_evalue=full_evalue,
                domain_ievalue=domain_ievalue,
                full_sequence_bitscore=full_sequence_bitscore,
                domain_bitscore=domain_bitscore,
            ):
                continue

            ali_from = _parse_int(fields[17])
            ali_to = _parse_int(fields[18])
            env_from = _parse_int(fields[19])
            env_to = _parse_int(fields[20])
            hmm_from = _parse_int(fields[15])
            hmm_to = _parse_int(fields[16])
            hmm_model_length = _parse_int(fields[5])
            hmm_alignment_length = hmm_to - hmm_from + 1
            ali_length = ali_to - ali_from + 1
            env_length = env_to - env_from + 1
            env_minus_ali = env_length - ali_length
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
                    hmm_from=hmm_from,
                    hmm_to=hmm_to,
                    hmm_model_length=hmm_model_length,
                    hmm_alignment_length=hmm_alignment_length,
                    hmm_coverage=(hmm_alignment_length / hmm_model_length),
                    ali_from=ali_from,
                    ali_to=ali_to,
                    sequence_alignment_length=ali_length,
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


def passes_post_filter(
    post_filter: PostFilterConfig,
    *,
    full_sequence_evalue: float,
    domain_ievalue: float,
    full_sequence_bitscore: float,
    domain_bitscore: float,
) -> bool:
    """Return whether metrics pass the pipeline layer after domtblout parsing."""

    mode = post_filter.mode
    value = post_filter.value
    if mode == "none":
        return True
    if value is None:
        raise ValueError(f"Post-filter mode `{mode}` requires a threshold value.")
    if mode == "domain_evalue":
        return domain_ievalue <= value
    if mode == "domain_bitscore":
        return domain_bitscore >= value
    if mode == "sequence_evalue":
        return full_sequence_evalue <= value
    if mode == "sequence_bitscore":
        return full_sequence_bitscore >= value
    raise ValueError(f"Unsupported pipeline post-filter mode: {mode}")


def select_best_hit(hits: Iterable[HmmerHit]) -> HmmerHit | None:
    """Select by domain i-E-value, bitscore, coverage, then coordinates."""

    hit_list = list(hits)
    if not hit_list:
        return None
    return min(hit_list, key=_hit_rank)


def cluster_hd_candidates(
    hits: Iterable[HmmerHit],
    overlap_fraction: float = 0.5,
    fragment_max_sequence_gap: int = 100,
    fragment_max_sequence_overlap: int = 20,
) -> list[HdCandidate]:
    """Cluster overlapping profiles and collinear fragments into HD candidates."""

    hit_list = sorted(
        hits,
        key=lambda hit: (hit.ali_from, hit.ali_to, hit.domain_id, hit.hmm_name),
    )
    if not hit_list:
        return []
    if not 0 < overlap_fraction <= 1:
        raise ValueError("Candidate overlap fraction must be greater than 0 and at most 1.")
    if fragment_max_sequence_gap < 0 or fragment_max_sequence_overlap < 0:
        raise ValueError("Fragment sequence gap and overlap limits must be non-negative.")

    parents = list(range(len(hit_list)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for left in range(len(hit_list)):
        for right in range(left + 1, len(hit_list)):
            if (
                _overlap_relative_to_shorter(hit_list[left], hit_list[right]) >= overlap_fraction
                or _are_collinear_fragments(
                    hit_list[left],
                    hit_list[right],
                    fragment_max_sequence_gap,
                    fragment_max_sequence_overlap,
                )
            ):
                union(left, right)

    components: dict[int, list[HmmerHit]] = {}
    for index, hit in enumerate(hit_list):
        components.setdefault(find(index), []).append(hit)
    ordered = sorted(
        components.values(),
        key=lambda component: (min(hit.ali_from for hit in component), max(hit.ali_to for hit in component)),
    )

    candidates: list[HdCandidate] = []
    for candidate_number, component in enumerate(ordered, start=1):
        representative = select_best_hit(component)
        assert representative is not None
        intersection_start = max(hit.ali_from for hit in component)
        intersection_end = min(hit.ali_to for hit in component)
        if intersection_start > intersection_end:
            intersection_start = None
            intersection_end = None
        candidates.append(
            HdCandidate(
                input_name=representative.input_name,
                protein_id=representative.protein_id,
                candidate_number=candidate_number,
                representative_hit=representative,
                raw_hit_count=len(component),
                supporting_hmms=tuple(sorted({hit.domain_id for hit in component})),
                support_intersection_start=intersection_start,
                support_intersection_end=intersection_end,
                support_union_start=min(hit.ali_from for hit in component),
                support_union_end=max(hit.ali_to for hit in component),
                component_hits=tuple(component),
            )
        )
    return candidates


def _are_collinear_fragments(
    first: HmmerHit,
    second: HmmerHit,
    max_sequence_gap: int,
    max_sequence_overlap: int,
) -> bool:
    """Return whether two passing hits are ordered pieces of one HMM domain.

    A genuine tandem repeat restarts at the beginning of the HMM and therefore
    fails the strictly increasing, non-overlapping model-coordinate test.
    """

    if (
        first.input_name != second.input_name
        or first.protein_id != second.protein_id
        or first.domain_id != second.domain_id
        or first.hmm_name != second.hmm_name
        or first.hmm_accession != second.hmm_accession
    ):
        return False
    left, right = sorted((first, second), key=lambda hit: (hit.hmm_from, hit.hmm_to))
    if right.hmm_from <= left.hmm_to or right.ali_from < left.ali_from:
        return False
    sequence_gap = right.ali_from - left.ali_to - 1
    return -max_sequence_overlap <= sequence_gap <= max_sequence_gap


def _interval_union_length(intervals: Iterable[tuple[int, int]]) -> int:
    ordered = sorted((min(start, end), max(start, end)) for start, end in intervals)
    if not ordered:
        return 0
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end + 1:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start + 1
            current_start, current_end = start, end
    return total + current_end - current_start + 1


def select_best_candidate(
    candidates: Iterable[HdCandidate],
) -> HdCandidate | None:
    """Select the strongest biological candidate without combining its coordinates."""

    values = list(candidates)
    if not values:
        return None
    return min(values, key=lambda candidate: _hit_rank(candidate.representative_hit))


def _hit_rank(hit: HmmerHit) -> tuple[object, ...]:
    deterministic = (
        -hit.hmm_coverage,
        hit.ali_from,
        hit.ali_to,
        hit.domain_id,
        hit.hmm_name,
        hit.domain_number,
    )
    return (hit.domain_ievalue, -hit.domain_bitscore, *deterministic)


def validate_internal_threshold_metadata(domain: DomainConfig) -> None:
    """Fail before execution when a requested GA/TC/NC line is unavailable."""

    mode = domain.internal_threshold.mode
    if mode == "default":
        return
    metadata = {"cut_ga": "GA", "cut_tc": "TC", "cut_nc": "NC"}[mode]
    text = domain.hmm.read_text(encoding="utf-8", errors="replace")
    model_blocks = [block for block in text.split("//") if re.search(r"(?m)^HMM\s", block)]
    if not model_blocks:
        model_blocks = [text]
    missing = [index for index, block in enumerate(model_blocks, start=1) if not re.search(rf"(?m)^{metadata}\s+", block)]
    if missing:
        detail = f"model block(s) {', '.join(map(str, missing))}" if len(model_blocks) > 1 else "the profile"
        raise RuntimeError(
            f"HMM `{domain.id}` requests internal_threshold.mode `{mode}`, but {detail} in "
            f"{domain.hmm} lacks {metadata} cutoff metadata required by hmmsearch --{mode}."
        )


def read_hmm_metadata(path: Path) -> dict[str, object]:
    """Read provenance fields from the first profile in an HMMER file.

    Pfam's distributed HMMs record their build command in ``BM``.  Exposing
    that line in the resolved configuration makes it explicit whether the
    official profile was trained from SEED.ann without changing how searches
    are performed.
    """

    fields: dict[str, str] = {}
    wanted = {"NAME", "ACC", "DESC", "LENG", "NSEQ", "DATE", "BM"}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("HMM "):
                break
            key, _, value = line.partition(" ")
            if key in wanted and key not in fields:
                fields[key] = value.strip()
    return {
        "hmm_name": fields.get("NAME", ""),
        "hmm_accession": fields.get("ACC", ""),
        "hmm_description": fields.get("DESC", ""),
        "hmm_model_length": _parse_optional_header_int(fields.get("LENG")),
        "hmm_training_sequence_count": _parse_optional_header_int(fields.get("NSEQ")),
        "hmm_build_date": fields.get("DATE", ""),
        "hmm_build_command": fields.get("BM", ""),
    }


def describe_post_filter(post_filter: PostFilterConfig) -> str:
    """Return an unambiguous human-readable post-filter description."""

    if post_filter.mode == "none":
        return "none"
    comparator = "<=" if post_filter.mode.endswith("evalue") else ">="
    return f"{post_filter.mode} {comparator} {_format_hmmer_cli_value(post_filter.value)}"


def _overlap_relative_to_shorter(left: HmmerHit, right: HmmerHit) -> float:
    overlap = min(left.ali_to, right.ali_to) - max(left.ali_from, right.ali_from) + 1
    if overlap <= 0:
        return 0.0
    shorter = min(left.ali_length, right.ali_length)
    return overlap / shorter if shorter > 0 else 0.0


def _format_hmmer_cli_value(value: float | int | None) -> str:
    if value is None:
        return ""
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


def _parse_optional_header_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unnamed"
