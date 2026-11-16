#!/usr/bin/env python3
"""Resolve genomic Aa/Ab instances, then rename and export final proteins.

Stage 05 reads exactly one authoritative Stage-04 final protein FASTA,
joins its candidate IDs to the selected Stage-02 genomic neighborhoods, and
collapses all sibling proteins into candidate-neighborhood instances before
deciding whether a sample is complex. Complex samples receive deterministic
``tiN`` labels for genomically inferable Aa/Ab pairs and ``aiN`` labels for
remaining unresolved pairs or singletons. Stage 05 then resolves strain names
and writes separate Aa and Ab FASTA files plus group/protein audit tables. It
does not infer alleles, classify proteins, or perform biological filtering.

Strain normalization removes all whitespace, prepends ``Sc`` when absent, and
then replaces characters outside ``A-Za-z0-9._-`` with underscores. For a
mapped or unresolved accession, the final token is retained in the identifier;
when ``sample=`` already supplies a strain name, that duplicate sample token is
omitted rather than inventing an accession.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hd_gene_prediction.common.fasta import iter_raw_fasta  # noqa: E402
from hd_gene_prediction.common.config import (  # noqa: E402
    ConfigurationError,
    load_merged_config,
    resolve_path,
    write_resolved_config,
)
from hd_gene_prediction.common.logging import configure_stage_logging  # noqa: E402
from hd_gene_prediction.common.paths import (  # noqa: E402
    LAYOUT_VERSION,
    SCHEMA_VERSION,
    PipelinePaths,
)
from hd_gene_prediction.common.provenance import (  # noqa: E402
    atomic_write_json,
    git_commit,
    relative_path,
    sha256_file,
    utc_timestamp,
)

LOGGER = logging.getLogger("hd_gene_prediction.05_rename_and_save")
STAGE_NAME = "05_rename_and_save"
STAGE_VERSION = "2.0"

DEFAULT_CONFIG: dict[str, Any] = {
    "input": {"fasta": None, "candidates_manifest": None},
    "lookup": {
        "table": None,
        "strain_column": "Strain_name",
        "accession_column": "sample_accession",
    },
    "output": {"repository": None},
    "execution": {"overwrite": False},
    "logging": {"level": "INFO"},
}

REQUIRED_HEADER_FIELDS = (
    "source", "sample", "locus", "inferred_sublocus", "hd_type", "strand",
    "gene_id", "candidate_ids",
)
REPORT_COLUMNS = (
    "old_protein_id", "old_gene_id", "sample_input", "lookup_status",
    "lookup_strain_raw", "strain_normalized", "locus", "hd_type", "source",
    "strand", "strand_code", "short_gene_id", "short_protein_id", "new_id",
    "input_fasta", "output_fasta", "warning", "contig", "work_unit_id",
    "transcript_id", "record_key", "candidate_ids", "original_sublocus",
    "inferred_sublocus", "reassigned",
    "genomic_group_id", "canonical_contig", "neighborhood_id",
    "genomic_start", "genomic_end", "n_Aa_instances_for_sample",
    "n_Ab_instances_for_sample", "sample_is_complex", "instance_type",
    "instance_number", "instance_label", "paired_genomic_group_id",
    "pairing_basis", "final_strain_token",
)
INSTANCE_COLUMNS = (
    "sample", "strain_name", "inferred_sublocus", "genomic_group_id",
    "canonical_contig", "neighborhood_id", "candidate_ids", "genomic_start",
    "genomic_end", "proteins_in_group", "n_Aa_instances_for_sample",
    "n_Ab_instances_for_sample", "sample_is_complex", "instance_type",
    "instance_number", "instance_label", "paired_genomic_group_id",
    "pairing_basis", "final_strain_token",
)
ACCESSION_PATTERN = re.compile(
    r"^(?:GC[AF]_\d+(?:\.\d+)?|SAM[NDE]\d+)$", re.IGNORECASE
)


class RenameStageError(ConfigurationError):
    """Indicate malformed configuration, input, or identifier collisions."""


@dataclass(frozen=True)
class LookupTable:
    """Validated accession-to-strain mapping and input-row statistics."""

    accession_to_strain: dict[str, str]
    rows_loaded: int
    identical_duplicate_rows: int


@dataclass(frozen=True)
class Stage04Protein:
    """One validated final Stage-04 protein FASTA record."""

    protein_id: str
    header: str
    sequence: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class CandidateProvenance:
    """Authoritative Stage-02 candidate and selected-neighborhood metadata."""

    candidate_id: str
    sample: str
    inferred_sublocus: str
    canonical_contig: str
    record_key: str
    start: int
    end: int
    neighborhood_id: str


@dataclass
class GenomicInstance:
    """One selected genomic neighborhood, potentially producing many proteins."""

    sample: str
    inferred_sublocus: str
    canonical_contig: str
    neighborhood_id: str
    candidate_ids: set[str] = field(default_factory=set)
    starts: list[int] = field(default_factory=list)
    ends: list[int] = field(default_factory=list)
    proteins: list[Stage04Protein] = field(default_factory=list)
    instance_type: str = ""
    instance_number: int = 0
    instance_label: str = ""
    paired_genomic_group_id: str = ""
    pairing_basis: str = ""
    n_aa_instances: int = 0
    n_ab_instances: int = 0
    sample_is_complex: bool = False
    normalized_strain_name: str = ""
    final_strain_token: str = ""

    @property
    def genomic_group_id(self) -> str:
        """Return the stable group identifier used by both audit tables."""
        return "|".join((
            self.sample, self.inferred_sublocus, self.canonical_contig,
            self.neighborhood_id,
        ))

    @property
    def start(self) -> int:
        """Return the minimum candidate start, or zero for metadata fallback."""
        return min(self.starts) if self.starts else 0

    @property
    def end(self) -> int:
        """Return the maximum candidate end, or zero for metadata fallback."""
        return max(self.ends) if self.ends else 0

    @property
    def sort_key(self) -> tuple[str, int, int, str, str]:
        """Return deterministic genomic ordering within one sample/locus."""
        return (
            self.canonical_contig, self.start, self.end,
            self.neighborhood_id, self.genomic_group_id,
        )


@dataclass(frozen=True)
class RenamedProtein:
    """One validated output record and its report row."""

    new_id: str
    sequence: str
    locus: str
    report: dict[str, str]
    emit: bool = True


@dataclass
class RunSummary:
    """Counters logged after a successful atomic export."""

    samples_processed: int = 0
    genomic_instances_processed: int = 0
    fasta_records_read: int = 0
    aa_records_written: int = 0
    ab_records_written: int = 0
    lookup_rows_loaded: int = 0
    unique_accessions_loaded: int = 0
    lookup_accessions_used: int = 0
    lookup_accessions_unused: int = 0
    records_resolved_from_accession: int = 0
    records_using_supplied_strain_name: int = 0
    unresolved_accession_fallback_records: int = 0
    identical_lookup_duplicates_skipped: int = 0
    warnings: int = 0
    used_accessions: set[str] = field(default_factory=set, repr=False)


def load_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate the small Stage-05 YAML configuration.

    Args:
        path: Configuration YAML path.

    Returns:
        Validated configuration with absolute input/output paths.

    Raises:
        FileNotFoundError: If the YAML or configured inputs do not exist.
        RenameStageError: If the YAML schema or values are invalid.
    """
    try:
        config = load_merged_config(path, DEFAULT_CONFIG)
    except ConfigurationError as exc:
        raise RenameStageError(str(exc)) from exc
    config_path = path.expanduser().resolve()
    for section, key in (
        ("input", "fasta"), ("input", "candidates_manifest"),
        ("lookup", "table"),
        ("output", "repository"),
    ):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise RenameStageError(f"{section}.{key} is required")
        config[section][key] = str(resolve_path(value, config_path))
    for key in ("strain_column", "accession_column"):
        value = config["lookup"][key]
        if not isinstance(value, str) or not value.strip():
            raise RenameStageError(f"lookup.{key} must be a non-empty string")
    if not isinstance(config["execution"]["overwrite"], bool):
        raise RenameStageError("execution.overwrite must be true or false")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(
        getattr(logging, level.upper(), None), int
    ):
        raise RenameStageError(f"Invalid logging.level: {level!r}")
    for key in (
        config["input"]["fasta"], config["input"]["candidates_manifest"],
        config["lookup"]["table"],
    ):
        if not Path(key).is_file():
            raise FileNotFoundError(f"Configured input file not found: {key}")
    return config


def parse_stage04_header(header: str) -> tuple[str, dict[str, str]]:
    """Parse and validate one standardized final Stage-04 FASTA header.

    Args:
        header: Header without the leading ``>``.

    Returns:
        Stage-04 protein ID and metadata mapping.

    Raises:
        RenameStageError: If tokens, required fields, or enumerations are bad.
    """
    tokens = header.split()
    if not tokens or not tokens[0]:
        raise RenameStageError("Stage-04 FASTA header has no protein ID")
    metadata: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" not in token:
            raise RenameStageError(f"Malformed Stage-04 header token: {token!r}")
        key, value = token.split("=", 1)
        if not key or not value:
            raise RenameStageError(f"Malformed Stage-04 header token: {token!r}")
        if key in metadata:
            raise RenameStageError(f"Duplicate Stage-04 header field: {key}")
        metadata[key] = value
    missing = [key for key in REQUIRED_HEADER_FIELDS if not metadata.get(key)]
    if missing:
        raise RenameStageError(
            f"{tokens[0]}: missing required field(s): {', '.join(missing)}"
        )
    if metadata["locus"] not in {"mat_Aa", "mat_Ab"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported locus {metadata['locus']!r}"
        )
    if metadata["inferred_sublocus"] not in {"mat_Aa", "mat_Ab"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported inferred_sublocus "
            f"{metadata['inferred_sublocus']!r}"
        )
    if metadata["strand"] not in {"+", "-"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported strand {metadata['strand']!r}"
        )
    if metadata["hd_type"] not in {"HD1", "HD2"}:
        raise RenameStageError(
            f"{tokens[0]}: unsupported hd_type {metadata['hd_type']!r}"
        )
    return tokens[0], metadata


WORK_UNIT_SUFFIX = re.compile(r"__r\d+__[A-Za-z0-9]+$")
CLIPPED_REGION_SUFFIX = re.compile(r"_\d+-\d+$")


def canonical_contig_id(
    explicit_contig: str | None,
    work_unit_id: str | None = None,
    record_key: str | None = None,
) -> str:
    """Return the complete underlying contig without splitting underscores.

    Explicit ``contig=`` metadata is authoritative and is returned unchanged.
    Only when it is absent are anchored pipeline suffixes removed from a work
    unit or record key: first ``__rN__hash``, then a terminal ``_start-end``.

    Args:
        explicit_contig: Stage-04 contig metadata, if present.
        work_unit_id: Generated work-unit identifier used as first fallback.
        record_key: Generated record key used as second fallback.

    Returns:
        Canonical complete contig identifier.

    Raises:
        RenameStageError: If no usable contig provenance exists.
    """
    explicit = (explicit_contig or "").strip()
    if explicit and explicit != ".":
        return explicit
    generated = (work_unit_id or record_key or "").strip()
    if not generated or generated == ".":
        raise RenameStageError("Cannot determine canonical contig")
    without_work_unit = WORK_UNIT_SUFFIX.sub("", generated)
    canonical = CLIPPED_REGION_SUFFIX.sub("", without_work_unit)
    if not canonical:
        raise RenameStageError(
            f"Cannot canonicalize generated contig identifier {generated!r}"
        )
    return canonical


def split_ids(value: str | None) -> tuple[str, ...]:
    """Split comma/semicolon metadata IDs while treating ``.`` as missing."""
    return tuple(sorted({
        token.strip() for token in re.split(r"[;,]", value or "")
        if token.strip() and token.strip() != "."
    }))


def _read_tsv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    """Read one UTF-8 TSV and validate its required columns."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = sorted(set(required) - set(reader.fieldnames or ()))
        if missing:
            raise RenameStageError(
                f"{path}: missing required column(s): {', '.join(missing)}"
            )
        return list(reader)


def load_candidate_provenance(
    manifest_path: Path,
) -> dict[str, CandidateProvenance]:
    """Load candidates and their authoritative selected Stage-02 neighborhoods.

    Args:
        manifest_path: Completed Stage-02 stage manifest.

    Returns:
        Candidate ID to selected-neighborhood provenance.

    Raises:
        RenameStageError: If the manifest, tables, or relationships conflict.
    """
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenameStageError(
            f"Cannot read Stage-02 manifest {manifest_path}: {exc}"
        ) from exc
    if manifest.get("stage") != "02_candidates":
        raise RenameStageError(
            f"{manifest_path}: expected stage '02_candidates', got "
            f"{manifest.get('stage')!r}"
        )
    if manifest.get("status") != "completed":
        raise RenameStageError(
            f"{manifest_path}: Stage 02 status must be completed"
        )
    root = manifest_path.parent.parent
    result: dict[str, CandidateProvenance] = {}
    for entry in sorted(
        manifest.get("work_units", ()), key=lambda item: item["work_unit_id"]
    ):
        contig_path = root / entry["contig_manifest"]
        try:
            contig_manifest = json.loads(contig_path.read_text(encoding="utf-8"))
            stage = contig_manifest["stages"]["02_candidates"]
            outputs = stage["outputs"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RenameStageError(
                f"Malformed Stage-02 contig manifest {contig_path}: {exc}"
            ) from exc
        if stage.get("status") not in {"completed", "empty"}:
            raise RenameStageError(
                f"{contig_path}: Stage-02 work unit is not completed"
            )
        if stage.get("status") == "empty":
            continue
        candidate_rows = _read_tsv(
            root / outputs["candidates"]["path"],
            (
                "candidate_id", "sample", "inferred_sublocus", "scaffold",
                "record_key", "start_0based", "end_0based_exclusive",
            ),
        )
        neighborhood_rows = _read_tsv(
            root / outputs["neighborhoods"]["path"],
            ("neighborhood_id", "candidate_ids", "selected"),
        )
        candidate_to_neighborhood: dict[str, str] = {}
        for row in neighborhood_rows:
            if row["selected"].strip().lower() != "true":
                continue
            for candidate_id in split_ids(row["candidate_ids"]):
                old = candidate_to_neighborhood.get(candidate_id)
                if old and old != row["neighborhood_id"]:
                    raise RenameStageError(
                        f"{candidate_id}: assigned to multiple selected neighborhoods"
                    )
                candidate_to_neighborhood[candidate_id] = row["neighborhood_id"]
        for row in candidate_rows:
            candidate_id = row["candidate_id"]
            neighborhood_id = candidate_to_neighborhood.get(candidate_id)
            if neighborhood_id is None:
                continue
            try:
                candidate = CandidateProvenance(
                    candidate_id=candidate_id,
                    sample=row["sample"],
                    inferred_sublocus=row["inferred_sublocus"],
                    canonical_contig=canonical_contig_id(row["scaffold"]),
                    record_key=row["record_key"],
                    start=int(row["start_0based"]),
                    end=int(row["end_0based_exclusive"]),
                    neighborhood_id=neighborhood_id,
                )
            except ValueError as exc:
                raise RenameStageError(
                    f"{candidate_id}: invalid Stage-02 candidate coordinates"
                ) from exc
            if candidate.inferred_sublocus not in {"mat_Aa", "mat_Ab"}:
                raise RenameStageError(
                    f"{candidate_id}: invalid inferred_sublocus "
                    f"{candidate.inferred_sublocus!r}"
                )
            if not 0 <= candidate.start < candidate.end:
                raise RenameStageError(
                    f"{candidate_id}: invalid interval "
                    f"[{candidate.start}, {candidate.end})"
                )
            previous = result.get(candidate_id)
            if previous is not None and previous != candidate:
                raise RenameStageError(
                    f"Conflicting Stage-02 candidate provenance: {candidate_id}"
                )
            result[candidate_id] = candidate
    return result


def load_stage04_proteins(path: Path) -> list[Stage04Protein]:
    """Load and deterministically order validated Stage-04 FASTA records."""
    proteins = []
    for _, header, sequence in iter_raw_fasta(path):
        protein_id, metadata = parse_stage04_header(header)
        proteins.append(Stage04Protein(protein_id, header, sequence, metadata))
    return sorted(proteins, key=lambda item: item.protein_id)


def build_genomic_instances(
    proteins: Iterable[Stage04Protein],
    candidates: dict[str, CandidateProvenance],
) -> list[GenomicInstance]:
    """Collapse proteins into inferred-sublocus/contig/neighborhood groups.

    Complexity is deliberately computed later from these groups, never from
    FASTA record counts. Every HD1/HD2 protein sharing a selected neighborhood
    remains in the same genomic instance.
    """
    groups: dict[tuple[str, str, str, str], GenomicInstance] = {}
    for protein in proteins:
        metadata = protein.metadata
        sample = metadata["sample"]
        inferred = metadata["inferred_sublocus"]
        candidate_ids = split_ids(metadata.get("candidate_ids"))
        candidate_rows = []
        for candidate_id in candidate_ids:
            candidate = candidates.get(candidate_id)
            if candidate is None:
                if candidates:
                    raise RenameStageError(
                        f"{protein.protein_id}: candidate {candidate_id!r} is "
                        "absent from the selected Stage-02 neighborhoods"
                    )
                continue
            if candidate.sample != sample or candidate.inferred_sublocus != inferred:
                raise RenameStageError(
                    f"{protein.protein_id}: Stage-02 provenance disagrees with "
                    "sample or inferred_sublocus"
                )
            candidate_rows.append(candidate)
        explicit_neighborhoods = split_ids(metadata.get("neighborhood_ids"))
        upstream_neighborhoods = {
            item.neighborhood_id for item in candidate_rows
        }
        neighborhoods = upstream_neighborhoods or set(explicit_neighborhoods)
        if explicit_neighborhoods and upstream_neighborhoods != set(
            explicit_neighborhoods
        ):
            raise RenameStageError(
                f"{protein.protein_id}: header and Stage-02 neighborhood IDs disagree"
            )
        if len(neighborhoods) > 1:
            raise RenameStageError(
                f"{protein.protein_id}: candidate membership spans multiple "
                "selected neighborhoods"
            )
        canonical = canonical_contig_id(
            metadata.get("contig"), metadata.get("work_unit_id"),
            metadata.get("record_key"),
        )
        if candidate_rows:
            upstream_contigs = {item.canonical_contig for item in candidate_rows}
            if len(upstream_contigs) != 1:
                raise RenameStageError(
                    f"{protein.protein_id}: candidates span multiple contigs"
                )
            if canonical != next(iter(upstream_contigs)):
                raise RenameStageError(
                    f"{protein.protein_id}: header contig {canonical!r} disagrees "
                    f"with Stage-02 contig {next(iter(upstream_contigs))!r}"
                )
        neighborhood = next(iter(neighborhoods), "")
        if not neighborhood:
            # This fallback preserves candidate/work-unit genomic identity but
            # never splits or guesses from the protein identifier itself.
            neighborhood = (
                candidate_ids[0] if len(candidate_ids) == 1
                else metadata.get("work_unit_id")
                or metadata.get("record_key")
                or canonical
            )
        key = (sample, inferred, canonical, neighborhood)
        group = groups.setdefault(
            key, GenomicInstance(sample, inferred, canonical, neighborhood)
        )
        group.proteins.append(protein)
        group.candidate_ids.update(candidate_ids)
        group.starts.extend(item.start for item in candidate_rows)
        group.ends.extend(item.end for item in candidate_rows)
    return sorted(
        groups.values(),
        key=lambda item: (item.sample, item.inferred_sublocus, item.sort_key),
    )


def _interval_distance(left: GenomicInstance, right: GenomicInstance) -> int:
    """Return the nonnegative genomic distance between two neighborhoods."""
    if left.end < right.start:
        return right.start - left.end
    if right.end < left.start:
        return left.start - right.end
    return 0


def _mutual_unique_nearest_pairs(
    aa_groups: list[GenomicInstance], ab_groups: list[GenomicInstance],
) -> list[tuple[GenomicInstance, GenomicInstance]]:
    """Find unambiguous mutual nearest Aa/Ab neighborhoods on one contig."""
    if not aa_groups or not ab_groups:
        return []

    def unique_nearest(
        source: GenomicInstance, targets: list[GenomicInstance]
    ) -> GenomicInstance | None:
        distances = [(_interval_distance(source, target), target) for target in targets]
        minimum = min(distance for distance, _ in distances)
        nearest = [target for distance, target in distances if distance == minimum]
        return nearest[0] if len(nearest) == 1 else None

    aa_nearest = {item.genomic_group_id: unique_nearest(item, ab_groups) for item in aa_groups}
    ab_nearest = {item.genomic_group_id: unique_nearest(item, aa_groups) for item in ab_groups}
    return sorted(
        [
            (aa, ab) for aa in aa_groups
            if (ab := aa_nearest[aa.genomic_group_id]) is not None
            and ab_nearest[ab.genomic_group_id] is aa
        ],
        key=lambda pair: (pair[0].sort_key, pair[1].sort_key),
    )


def assign_instance_labels(groups: Iterable[GenomicInstance]) -> None:
    """Assign group-level simple, true (``ti``), or arbitrary (``ai``) labels.

    A sample is complex exactly when it has more than one distinct genomic Aa
    group or more than one distinct genomic Ab group. One shared counter is
    used across true and arbitrary assignments.
    """
    by_sample: dict[str, list[GenomicInstance]] = {}
    for group in groups:
        by_sample.setdefault(group.sample, []).append(group)
    for sample in sorted(by_sample):
        sample_groups = by_sample[sample]
        aa = sorted(
            (item for item in sample_groups if item.inferred_sublocus == "mat_Aa"),
            key=lambda item: item.sort_key,
        )
        ab = sorted(
            (item for item in sample_groups if item.inferred_sublocus == "mat_Ab"),
            key=lambda item: item.sort_key,
        )
        complex_sample = len(aa) > 1 or len(ab) > 1
        for group in sample_groups:
            group.n_aa_instances = len(aa)
            group.n_ab_instances = len(ab)
            group.sample_is_complex = complex_sample
        if not complex_sample:
            for group in sample_groups:
                group.pairing_basis = "simple_single_genomic_instances"
            if aa and ab:
                aa[0].paired_genomic_group_id = ab[0].genomic_group_id
                ab[0].paired_genomic_group_id = aa[0].genomic_group_id
            continue

        used: set[str] = set()
        true_pairs: list[tuple[GenomicInstance, GenomicInstance, str]] = []
        contigs = sorted({item.canonical_contig for item in sample_groups})
        for contig in contigs:
            contig_aa = [item for item in aa if item.canonical_contig == contig]
            contig_ab = [item for item in ab if item.canonical_contig == contig]
            if len(contig_aa) == len(contig_ab) == 1:
                true_pairs.append((
                    contig_aa[0], contig_ab[0], "same_contig_unique_pair"
                ))
            elif contig_aa and contig_ab:
                true_pairs.extend(
                    (left, right, "same_contig_neighborhood_pair")
                    for left, right in _mutual_unique_nearest_pairs(
                        contig_aa, contig_ab
                    )
                )
        number = 0
        for left, right, basis in sorted(
            true_pairs, key=lambda item: (item[0].sort_key, item[1].sort_key)
        ):
            if left.genomic_group_id in used or right.genomic_group_id in used:
                continue
            number += 1
            for group, partner in ((left, right), (right, left)):
                group.instance_type = "true"
                group.instance_number = number
                group.instance_label = f"ti{number}"
                group.paired_genomic_group_id = partner.genomic_group_id
                group.pairing_basis = basis
            used.update((left.genomic_group_id, right.genomic_group_id))

        unresolved_aa = [item for item in aa if item.genomic_group_id not in used]
        unresolved_ab = [item for item in ab if item.genomic_group_id not in used]
        for index in range(max(len(unresolved_aa), len(unresolved_ab))):
            left = unresolved_aa[index] if index < len(unresolved_aa) else None
            right = unresolved_ab[index] if index < len(unresolved_ab) else None
            number += 1
            label = f"ai{number}"
            basis = (
                "arbitrary_unresolved_pair" if left and right
                else "arbitrary_unresolved_singleton"
            )
            for group, partner in ((left, right), (right, left)):
                if group is None:
                    continue
                group.instance_type = "arbitrary"
                group.instance_number = number
                group.instance_label = label
                group.paired_genomic_group_id = (
                    partner.genomic_group_id if partner else ""
                )
                group.pairing_basis = basis


def load_lookup(
    path: Path, strain_column: str, accession_column: str,
) -> LookupTable:
    """Load a TSV lookup, allowing exact duplicates but rejecting conflicts.

    Args:
        path: Lookup TSV path.
        strain_column: Column containing canonical strain names.
        accession_column: Column containing accessions used by Stage 04.

    Returns:
        Deduplicated forward mapping and row statistics.

    Raises:
        RenameStageError: If columns, rows, or mappings are malformed.
    """
    mapping: dict[str, str] = {}
    rows_loaded = 0
    duplicate_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise RenameStageError(f"Lookup table is empty: {path}")
        missing = {strain_column, accession_column} - set(reader.fieldnames)
        if missing:
            raise RenameStageError(
                f"Lookup table missing column(s): {', '.join(sorted(missing))}"
            )
        for line_number, row in enumerate(reader, 2):
            strain = (row.get(strain_column) or "").strip()
            accession = (row.get(accession_column) or "").strip()
            if not strain and not accession:
                continue
            if not strain or not accession:
                raise RenameStageError(
                    f"{path}:{line_number}: empty strain or accession"
                )
            rows_loaded += 1
            previous = mapping.get(accession)
            if previous is None:
                mapping[accession] = strain
            elif previous == strain:
                duplicate_rows += 1
            else:
                raise RenameStageError(
                    f"Conflicting lookup: accession {accession!r} maps to "
                    f"both {previous!r} and {strain!r}"
                )
    return LookupTable(mapping, rows_loaded, duplicate_rows)


def normalize_strain(strain: str) -> str:
    """Remove strain whitespace, sanitize punctuation, and ensure ``Sc``.

    Whitespace is deleted rather than converted to an underscore. Remaining
    characters outside letters, digits, dots, hyphens, and underscores become
    a single underscore.
    """
    compact = re.sub(r"\s+", "", strain.strip())
    if not compact:
        raise RenameStageError("Strain name is empty after whitespace removal")
    prefixed = compact if compact.startswith("Sc") else f"Sc{compact}"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", prefixed)
    safe = re.sub(r"_+", "_", safe).strip("._-")
    if not safe:
        raise RenameStageError(f"Unsafe empty strain identifier from {strain!r}")
    return safe


def safe_component(value: str, field_name: str) -> str:
    """Sanitize a non-strain identifier component deterministically."""
    safe = re.sub(r"\s+", "_", value.strip())
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", safe)
    safe = re.sub(r"_+", "_", safe).strip("._-")
    if not safe:
        raise RenameStageError(f"{field_name} is empty after sanitization")
    return safe


def short_protein_id(protein_id: str) -> str:
    """Convert a standardized ``.aug.protein.N`` identifier to ``pN``."""
    match = re.search(r"\.aug\.protein\.(\d+)$", protein_id)
    if match is None:
        raise RenameStageError(
            f"Malformed Stage-04 protein ID {protein_id!r}; expected "
            "'.aug.protein.<number>' suffix"
        )
    return f"p{match.group(1)}"


def short_gene_id(gene_id: str) -> str:
    """Convert a standardized ``.aug.gene.N`` identifier to ``gN``."""
    match = re.search(r"\.aug\.gene\.(\d+)$", gene_id)
    if match is None:
        raise RenameStageError(
            f"Malformed Stage-04 gene ID {gene_id!r}; expected "
            "'.aug.gene.<number>' suffix"
        )
    return f"g{match.group(1)}"


def looks_like_accession(sample: str) -> bool:
    """Return whether a sample has a supported assembly/BioSample syntax."""
    return ACCESSION_PATTERN.fullmatch(sample.strip()) is not None


def resolve_strain(
    sample: str, lookup: LookupTable,
) -> tuple[str, str, str, str]:
    """Resolve strain, lookup status, optional warning, and sample component."""
    raw = sample.strip()
    if raw in lookup.accession_to_strain:
        return (
            lookup.accession_to_strain[raw], "resolved_from_accession", "", raw
        )
    if looks_like_accession(raw):
        return raw, "unresolved_accession_fallback", (
            "lookup_accession_unresolved"
        ), raw
    # A supplied strain has no separate accession, so the final identifier
    # omits a redundant sample component instead of fabricating one.
    return raw, "supplied_strain_name", "", ""


def render_fasta(records: Iterable[RenamedProtein]) -> str:
    """Render renamed proteins with unchanged sequences and 80-column wrapping."""
    lines: list[str] = []
    for record in records:
        lines.append(f">{record.new_id}")
        lines.extend(
            record.sequence[offset:offset + 80]
            for offset in range(0, len(record.sequence), 80)
        )
    return "\n".join(lines) + ("\n" if lines else "")


def prepare_records(
    fasta_path: Path,
    lookup: LookupTable,
    output_repository: Path,
    candidate_provenance: dict[str, CandidateProvenance] | None = None,
) -> tuple[list[RenamedProtein], RunSummary, list[GenomicInstance]]:
    """Resolve genomic instances, names, and final-ID collisions.

    No output is written by this function, ensuring all structural errors are
    discovered before installation begins.
    """
    prepared: list[RenamedProtein] = []
    summary = RunSummary(
        lookup_rows_loaded=lookup.rows_loaded,
        unique_accessions_loaded=len(lookup.accession_to_strain),
        identical_lookup_duplicates_skipped=lookup.identical_duplicate_rows,
    )
    seen: dict[str, str] = {}
    try:
        proteins = load_stage04_proteins(fasta_path)
        groups = build_genomic_instances(proteins, candidate_provenance or {})
        summary.samples_processed = len({
            protein.metadata["sample"].strip() for protein in proteins
        })
        summary.genomic_instances_processed = len(groups)
        assign_instance_labels(groups)
        group_by_protein = {
            protein.protein_id: group
            for group in groups for protein in group.proteins
        }
        for protein in proteins:
            summary.fasta_records_read += 1
            protein_id = protein.protein_id
            metadata = protein.metadata
            sequence = protein.sequence
            group = group_by_protein[protein_id]
            sample = metadata["sample"].strip()
            strain_raw, lookup_status, warning, sample_component = resolve_strain(
                sample, lookup
            )
            if lookup_status == "resolved_from_accession":
                summary.records_resolved_from_accession += 1
                summary.used_accessions.add(sample)
            elif lookup_status == "supplied_strain_name":
                summary.records_using_supplied_strain_name += 1
            else:
                summary.unresolved_accession_fallback_records += 1
                summary.warnings += 1
            strain = normalize_strain(strain_raw)
            final_strain = strain + group.instance_label
            group.normalized_strain_name = strain
            group.final_strain_token = final_strain
            short_gene = short_gene_id(metadata["gene_id"])
            short_protein = short_protein_id(protein_id)
            final_locus = metadata["inferred_sublocus"]
            locus_prefix = {
                "mat_Aa": "Aax", "mat_Ab": "Abx"
            }[final_locus]
            strand_code = {"+": "F", "-": "R"}[metadata["strand"]]
            components = [
                locus_prefix, metadata["hd_type"], "pred",
                safe_component(metadata["source"], "source"), short_gene,
                short_protein, final_strain, strand_code,
            ]
            if sample_component:
                components.append(safe_component(sample_component, "sample"))
            new_id = "_".join(components)
            target = (
                output_repository / "matAa" / "mat_Aa.renamed.faa"
                if final_locus == "mat_Aa"
                else output_repository / "matAb" / "mat_Ab.renamed.faa"
            )
            report = {
                "old_protein_id": protein_id,
                "old_gene_id": metadata["gene_id"],
                "sample_input": sample,
                "lookup_status": lookup_status,
                "lookup_strain_raw": strain_raw,
                "strain_normalized": strain,
                "locus": final_locus,
                "hd_type": metadata["hd_type"],
                "source": metadata["source"],
                "strand": metadata["strand"],
                "strand_code": strand_code,
                "short_gene_id": short_gene,
                "short_protein_id": short_protein,
                "new_id": new_id,
                "input_fasta": str(fasta_path),
                "output_fasta": str(target),
                "warning": warning,
                "contig": metadata.get("contig", ""),
                "work_unit_id": metadata.get("work_unit_id", ""),
                "transcript_id": metadata.get("transcript_id", ""),
                "record_key": metadata.get("record_key", ""),
                "candidate_ids": metadata.get("candidate_ids", ""),
                "original_sublocus": metadata.get("original_sublocus", ""),
                "inferred_sublocus": metadata.get("inferred_sublocus", ""),
                "reassigned": metadata.get("reassigned", ""),
                "genomic_group_id": group.genomic_group_id,
                "canonical_contig": group.canonical_contig,
                "neighborhood_id": group.neighborhood_id,
                "genomic_start": str(group.start),
                "genomic_end": str(group.end),
                "n_Aa_instances_for_sample": str(group.n_aa_instances),
                "n_Ab_instances_for_sample": str(group.n_ab_instances),
                "sample_is_complex": str(group.sample_is_complex).lower(),
                "instance_type": group.instance_type,
                "instance_number": (
                    str(group.instance_number) if group.instance_number else ""
                ),
                "instance_label": group.instance_label,
                "paired_genomic_group_id": group.paired_genomic_group_id,
                "pairing_basis": group.pairing_basis,
                "final_strain_token": final_strain,
            }
            previous = seen.get(new_id)
            if previous is not None:
                sequence_relation = (
                    "identical_sequence" if previous == sequence
                    else "different_sequence"
                )
                raise RenameStageError(
                    "Final identifier collision: "
                    f"sample={sample} inferred_sublocus={final_locus} "
                    f"genomic_group_id={group.genomic_group_id} "
                    f"canonical_contig={group.canonical_contig} "
                    f"neighborhood={group.neighborhood_id} "
                    f"hd_type={metadata['hd_type']} gene_id={metadata['gene_id']} "
                    f"protein_id={protein_id} proposed_final_id={new_id} "
                    f"sequence_relation={sequence_relation}"
                )
            seen[new_id] = sequence
            prepared.append(RenamedProtein(
                new_id, sequence, final_locus, report
            ))
    except ValueError as exc:
        if isinstance(exc, RenameStageError):
            raise
        raise RenameStageError(f"Malformed FASTA {fasta_path}: {exc}") from exc
    summary.lookup_accessions_used = len(summary.used_accessions)
    summary.lookup_accessions_unused = (
        summary.unique_accessions_loaded - summary.lookup_accessions_used
    )
    summary.aa_records_written = sum(
        r.emit and r.locus == "mat_Aa" for r in prepared
    )
    summary.ab_records_written = sum(
        r.emit and r.locus == "mat_Ab" for r in prepared
    )
    return prepared, summary, groups


def render_report(records: Iterable[RenamedProtein]) -> str:
    """Render the deterministic rename report as UTF-8 TSV text."""
    rows = [record.report for record in records]
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=REPORT_COLUMNS, delimiter="\t",
            extrasaction="raise", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.seek(0)
        return handle.read()


def render_instance_audit(groups: Iterable[GenomicInstance]) -> str:
    """Render one deterministic TSV row per authoritative genomic instance."""
    rows = []
    for group in sorted(
        groups, key=lambda item: (item.sample, item.inferred_sublocus, item.sort_key)
    ):
        rows.append({
            "sample": group.sample,
            "strain_name": group.normalized_strain_name,
            "inferred_sublocus": group.inferred_sublocus,
            "genomic_group_id": group.genomic_group_id,
            "canonical_contig": group.canonical_contig,
            "neighborhood_id": group.neighborhood_id,
            "candidate_ids": ";".join(sorted(group.candidate_ids)),
            "genomic_start": group.start,
            "genomic_end": group.end,
            "proteins_in_group": ";".join(sorted(
                item.protein_id for item in group.proteins
            )),
            "n_Aa_instances_for_sample": group.n_aa_instances,
            "n_Ab_instances_for_sample": group.n_ab_instances,
            "sample_is_complex": str(group.sample_is_complex).lower(),
            "instance_type": group.instance_type,
            "instance_number": group.instance_number or "",
            "instance_label": group.instance_label,
            "paired_genomic_group_id": group.paired_genomic_group_id,
            "pairing_basis": group.pairing_basis,
            "final_strain_token": group.final_strain_token,
        })
    with tempfile.TemporaryFile(
        mode="w+", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=INSTANCE_COLUMNS, delimiter="\t",
            extrasaction="raise", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.seek(0)
        return handle.read()


def install_outputs(
    output_repository: Path,
    records: list[RenamedProtein],
    groups: list[GenomicInstance],
    overwrite: bool,
) -> tuple[Path, Path, Path, Path]:
    """Stage all outputs, then atomically install each completed file."""
    aa_path = output_repository / "matAa" / "mat_Aa.renamed.faa"
    ab_path = output_repository / "matAb" / "mat_Ab.renamed.faa"
    report_path = output_repository / "rename_report.tsv"
    instance_path = output_repository / "instance_assignments.tsv"
    finals = (aa_path, ab_path, report_path, instance_path)
    existing = [path for path in finals if path.exists()]
    if existing and not overwrite:
        raise RenameStageError(
            "Output exists and execution.overwrite is false: "
            + ", ".join(map(str, existing))
        )
    aa_records = [
        record for record in records if record.emit and record.locus == "mat_Aa"
    ]
    ab_records = [
        record for record in records if record.emit and record.locus == "mat_Ab"
    ]
    payloads = (
        render_fasta(aa_records), render_fasta(ab_records),
        render_report(records), render_instance_audit(groups),
    )
    staging_root = Path(tempfile.mkdtemp(
        prefix=".05_rename_and_save.", dir=output_repository.parent
    ))
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        for index, payload in enumerate(payloads):
            path = staging_root / f"output_{index}"
            with path.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            staged.append(path)
        for destination in finals:
            destination.parent.mkdir(parents=True, exist_ok=True)
        # Move old files aside first so an installation error can restore the
        # complete previous output set instead of leaving mixed generations.
        for index, destination in enumerate(finals):
            if destination.exists():
                backup = staging_root / f"backup_{index}"
                os.replace(destination, backup)
                backups[destination] = backup
        for source, destination in zip(staged, finals):
            os.replace(source, destination)
            installed.append(destination)
        return finals
    except Exception:
        for destination in installed:
            destination.unlink(missing_ok=True)
        for destination, backup in backups.items():
            if backup.exists():
                os.replace(backup, destination)
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)
        staging_root.rmdir()


def log_summary(summary: RunSummary) -> None:
    """Log all requested successful-run counts without per-unused-row noise."""
    for label, value in (
        ("Samples processed", summary.samples_processed),
        ("Genomic instances processed", summary.genomic_instances_processed),
        ("FASTA records read", summary.fasta_records_read),
        ("Aa records written", summary.aa_records_written),
        ("Ab records written", summary.ab_records_written),
        ("lookup mappings loaded", summary.lookup_rows_loaded),
        ("unique lookup accessions", summary.unique_accessions_loaded),
        ("lookup accessions used", summary.lookup_accessions_used),
        ("unused lookup accessions", summary.lookup_accessions_unused),
        ("records resolved from accession", summary.records_resolved_from_accession),
        ("records using supplied strain name", summary.records_using_supplied_strain_name),
        ("unresolved-accession fallback records", summary.unresolved_accession_fallback_records),
        (
            "identical lookup duplicates skipped",
            summary.identical_lookup_duplicates_skipped,
        ),
        ("warnings", summary.warnings),
    ):
        LOGGER.info("%s: %d", label, value)


def _summary_payload(summary: RunSummary) -> dict[str, int]:
    """Return JSON-safe Stage-05 counters without the internal accession set."""

    payload = asdict(summary)
    payload.pop("used_accessions", None)
    return {key: int(value) for key, value in payload.items()}


def write_stage_manifest(
    config: dict[str, Any],
    config_path: Path,
    pipeline_paths: PipelinePaths,
    summary: RunSummary,
    outputs: Sequence[Path],
    started_at: str,
) -> Path:
    """Record the global rename/export stage without altering contig manifests."""

    input_fasta = Path(config["input"]["fasta"])
    candidates_manifest = Path(config["input"]["candidates_manifest"])
    lookup = Path(config["lookup"]["table"])
    output_entries = [{
        "path": relative_path(path, pipeline_paths.root),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    } for path in outputs]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "stage": STAGE_NAME,
        "stage_version": STAGE_VERSION,
        "status": "completed",
        "started_at": started_at,
        "completed_at": utc_timestamp(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "upstream": {
            "stage": "04_prediction",
            "manifest_path": relative_path(
                pipeline_paths.stage_manifest("04_prediction"),
                pipeline_paths.root,
            ),
            "manifest_sha256": (
                sha256_file(pipeline_paths.stage_manifest("04_prediction"))
                if pipeline_paths.stage_manifest("04_prediction").is_file()
                else None
            ),
        },
        "config": {
            "source_path": str(config_path.resolve()),
            "source_sha256": sha256_file(config_path),
            "resolved_path": relative_path(
                pipeline_paths.resolved_config, pipeline_paths.root
            ),
            "resolved_sha256": sha256_file(pipeline_paths.resolved_config),
        },
        "software": {
            "python": sys.version.split()[0],
            "git_commit": git_commit(SCRIPT_PATH.parents[3]),
        },
        "inputs": {
            "stage04_fasta": {
                "path": relative_path(input_fasta, pipeline_paths.root),
                "sha256": sha256_file(input_fasta),
            },
            "stage02_candidates_manifest": {
                "path": relative_path(candidates_manifest, pipeline_paths.root),
                "sha256": sha256_file(candidates_manifest),
            },
            "strain_lookup": {
                "path": relative_path(lookup, pipeline_paths.root),
                "sha256": sha256_file(lookup),
            },
        },
        "outputs": {
            "root": config["output"]["repository"],
            "required_files": output_entries,
        },
        "summary": _summary_payload(summary),
        "work_unit_count": summary.fasta_records_read,
        "completed_count": summary.aa_records_written + summary.ab_records_written,
        "empty_count": 0,
        "failed_count": 0,
        "work_units": [],
    }
    destination = pipeline_paths.stage_manifest(STAGE_NAME)
    atomic_write_json(destination, manifest)
    return destination


def run(config: dict[str, Any]) -> RunSummary:
    """Validate, rename, and atomically install all Stage-05 outputs."""
    fasta = Path(config["input"]["fasta"])
    lookup = load_lookup(
        Path(config["lookup"]["table"]),
        config["lookup"]["strain_column"],
        config["lookup"]["accession_column"],
    )
    output_repository = Path(config["output"]["repository"])
    output_repository.parent.mkdir(parents=True, exist_ok=True)
    candidates = load_candidate_provenance(
        Path(config["input"]["candidates_manifest"])
    )
    records, summary, groups = prepare_records(
        fasta, lookup, output_repository, candidates
    )
    install_outputs(
        output_repository, records, groups, config["execution"]["overwrite"]
    )
    log_summary(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally small Stage-05 command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--overwrite", action="store_true", default=None,
        help="Override execution.overwrite for this run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Stage 05 and return a shell-compatible status code."""
    arguments = build_parser().parse_args(argv)
    started_at = utc_timestamp()
    try:
        config = load_config(arguments.config)
        if arguments.overwrite is not None:
            config["execution"]["overwrite"] = arguments.overwrite
        candidates_manifest = Path(config["input"]["candidates_manifest"])
        pipeline_paths = PipelinePaths(candidates_manifest.parent.parent)
        configure_stage_logging(
            pipeline_paths.root, STAGE_NAME, config["logging"]["level"]
        )
        write_resolved_config(
            config, pipeline_paths.resolved_config, STAGE_NAME
        )
        summary = run(config)
        repository = Path(config["output"]["repository"])
        outputs = (
            repository / "matAa/mat_Aa.renamed.faa",
            repository / "matAb/mat_Ab.renamed.faa",
            repository / "rename_report.tsv",
            repository / "instance_assignments.tsv",
        )
        manifest_path = write_stage_manifest(
            config, arguments.config, pipeline_paths, summary, outputs,
            started_at,
        )
        LOGGER.info("Stage manifest: %s", manifest_path)
        return 0
    except Exception as exc:
        logging.basicConfig(level=logging.ERROR, force=True)
        LOGGER.exception("Stage 05 failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
