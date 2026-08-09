#!/usr/bin/env python3
"""Consolidate Stage-04 proteins into query-supported A-locus instances.

This pre-export cleanup reconstructs physical genomic groups through the
Stage-04 protein -> Stage-02 candidate -> Stage-02 neighborhood provenance
chain.  Unique supporting query IDs assign each group to ``mat_Aa`` or
``mat_Ab``; protein similarity and the original extraction locus are never
used for that decision. Samples with at most one group of each sublocus pass
through without instance labels. For complex samples, same-scaffold one-to-one
Aa/Ab groups form true instances (``ti``); remaining groups form deterministic
bookkeeping-only arbitrary instances (``ai``), including valid partials.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

SCRIPT_PATH = Path(__file__).resolve()
SRC_ROOT = SCRIPT_PATH.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hd_gene_prediction.common.fasta import iter_raw_fasta  # noqa: E402

LOGGER = logging.getLogger("hd_gene_prediction.05_consolidate_instances")

DEFAULT_CONFIG: dict[str, Any] = {
    "input": {
        "fasta": None,
        "candidate_glob": None,
        "neighborhood_glob": None,
    },
    "output": {"directory": None},
    "execution": {"overwrite": False},
    "logging": {"level": "INFO"},
}

GROUP_COLUMNS = (
    "sample", "group_id", "scaffold", "genomic_start", "genomic_end",
    "work_unit_ids", "candidate_ids", "protein_ids", "hd_types",
    "original_locus", "aa_query_ids", "aa_query_count", "ab_query_ids",
    "ab_query_count", "unknown_query_ids", "inferred_sublocus",
    "assigned_instance_id", "status", "warning",
)
INSTANCE_COLUMNS = (
    "sample", "normalized_strain_name", "instance_id", "instance_type",
    "instance_number", "instance_suffix", "instance_status", "aa_group_id", "aa_scaffold",
    "aa_work_unit_id", "aa_candidate_ids", "aa_query_ids", "aa_query_count",
    "ab_group_id", "ab_scaffold", "ab_work_unit_id", "ab_candidate_ids",
    "ab_query_ids", "ab_query_count", "same_scaffold", "pairing_reason",
)


class ConsolidationError(ValueError):
    """Indicate invalid configuration, provenance, FASTA, or assignments."""


@dataclass(frozen=True)
class ProteinRecord:
    """One Stage-04 protein with parsed provenance and unchanged sequence."""

    protein_id: str
    header: str
    sequence: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class CandidateRecord:
    """Stage-02 candidate coordinates and unique supporting query IDs."""

    candidate_id: str
    sample: str
    scaffold: str
    work_unit_id: str
    start: int
    end: int
    query_ids: frozenset[str]


@dataclass
class GenomicGroup:
    """Proteins and candidate evidence belonging to one physical region."""

    sample: str
    group_id: str
    scaffold: str
    candidates: list[CandidateRecord] = field(default_factory=list)
    proteins: list[ProteinRecord] = field(default_factory=list)
    aa_queries: set[str] = field(default_factory=set)
    ab_queries: set[str] = field(default_factory=set)
    unknown_queries: set[str] = field(default_factory=set)
    inferred_sublocus: str = "ambiguous"
    assigned_instance_id: str = ""
    warning: str = ""

    @property
    def start(self) -> int:
        """Return the minimum zero-based candidate start."""
        return min(item.start for item in self.candidates)

    @property
    def end(self) -> int:
        """Return the maximum zero-based-exclusive candidate end."""
        return max(item.end for item in self.candidates)

    @property
    def sort_key(self) -> tuple[str, int, int, str]:
        """Return the deterministic genomic ordering key."""
        return (self.scaffold, self.start, self.end, self.group_id)


@dataclass(frozen=True)
class LocusInstance:
    """One true or arbitrary pairing of at most one Aa and one Ab group."""

    sample: str
    instance_id: str
    instance_type: str
    number: int
    status: str
    aa_group: GenomicGroup | None
    ab_group: GenomicGroup | None
    pairing_reason: str

    @property
    def instance_suffix(self) -> str:
        """Return ``tiN``/``aiN`` or empty text for a simple sample."""
        if not self.instance_type:
            return ""
        prefix = "ti" if self.instance_type == "true" else "ai"
        return f"{prefix}{self.number}"


def strict_merge(template: Any, user: Any, path: str = "") -> Any:
    """Merge configuration recursively while rejecting unsupported keys."""
    if isinstance(template, dict):
        if not isinstance(user, dict):
            raise ConsolidationError(f"{path or 'config'} must be a mapping")
        unknown = sorted(set(user) - set(template))
        if unknown:
            raise ConsolidationError(
                f"{path or 'config'}: unknown keys: {', '.join(unknown)}"
            )
        return {
            key: strict_merge(value, user[key], f"{path}.{key}".strip("."))
            if key in user else value
            for key, value in template.items()
        }
    return user


def _resolve_path(value: str, config_path: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    return (expanded if expanded.is_absolute() else config_path.parent / expanded).resolve()


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate consolidation YAML with YAML-relative paths."""
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        user = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConsolidationError(f"Invalid YAML in {config_path}: {exc}") from exc
    config = strict_merge(DEFAULT_CONFIG, user)
    for section, key in (
        ("input", "fasta"), ("input", "candidate_glob"),
        ("input", "neighborhood_glob"), ("output", "directory"),
    ):
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise ConsolidationError(f"{section}.{key} is required")
        if "glob" not in key:
            config[section][key] = str(_resolve_path(value, config_path))
        else:
            expanded = os.path.expandvars(os.path.expanduser(value))
            config[section][key] = str(
                Path(expanded) if Path(expanded).is_absolute()
                else (config_path.parent / expanded).resolve()
            )
    if not isinstance(config["execution"]["overwrite"], bool):
        raise ConsolidationError("execution.overwrite must be true or false")
    level = config["logging"]["level"]
    if not isinstance(level, str) or not isinstance(getattr(logging, level.upper(), None), int):
        raise ConsolidationError(f"Invalid logging.level: {level!r}")
    if not Path(config["input"]["fasta"]).is_file():
        raise FileNotFoundError(f"Input FASTA not found: {config['input']['fasta']}")
    return config


def parse_stage04_header(header: str) -> tuple[str, dict[str, str]]:
    """Parse Stage-04 header metadata needed for provenance joins."""
    tokens = header.split()
    if not tokens:
        raise ConsolidationError("Empty FASTA header")
    metadata: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" not in token:
            raise ConsolidationError(f"Malformed FASTA header token: {token!r}")
        key, value = token.split("=", 1)
        if not key or not value or key in metadata:
            raise ConsolidationError(f"Malformed or duplicate FASTA metadata: {token!r}")
        metadata[key] = value
    required = ("sample", "locus", "contig", "work_unit_id", "hd_type", "candidate_ids")
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ConsolidationError(f"{tokens[0]}: missing {', '.join(missing)}")
    return tokens[0], metadata


def load_proteins(path: Path) -> list[ProteinRecord]:
    """Load deterministic Stage-04 proteins without changing sequences."""
    records: list[ProteinRecord] = []
    seen: set[str] = set()
    for _, header, sequence in iter_raw_fasta(path):
        protein_id, metadata = parse_stage04_header(header)
        if protein_id in seen:
            raise ConsolidationError(f"Duplicate Stage-04 protein ID: {protein_id}")
        seen.add(protein_id)
        records.append(ProteinRecord(protein_id, header, sequence, metadata))
    return sorted(records, key=lambda item: item.protein_id)


def _read_tsv_paths(pattern: str) -> list[Path]:
    """Expand an absolute glob and return deterministic regular files."""
    import glob
    return sorted(Path(item).resolve() for item in glob.glob(pattern) if Path(item).is_file())


def canonical_scaffold_id(value: str) -> str:
    """Remove only an explicit ``:start-end`` extraction-coordinate suffix.

    Region FASTA records may name a clipped record ``scaffold:start-end``
    while another work unit uses the complete ``scaffold`` identifier. The
    suffix describes extraction coordinates, not a distinct scaffold.
    """
    return re.sub(r":\d+-\d+$", "", value)


def load_candidate_provenance(
    candidate_pattern: str, neighborhood_pattern: str,
) -> tuple[dict[str, CandidateRecord], dict[str, str]]:
    """Load candidate query IDs and candidate-to-neighborhood relationships.

    ``candidates.tsv.query_ids`` is the authoritative query provenance. The
    neighborhood table supplies the physical grouping relationship.
    """
    candidates: dict[str, CandidateRecord] = {}
    for path in _read_tsv_paths(candidate_pattern):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                candidate_id = row.get("candidate_id", "")
                if not candidate_id:
                    raise ConsolidationError(f"{path}: missing candidate_id")
                candidate = CandidateRecord(
                    candidate_id=candidate_id,
                    sample=row["sample"], scaffold=canonical_scaffold_id(row["scaffold"]),
                    work_unit_id=row["work_unit_id"],
                    start=int(row["start_0based"]),
                    end=int(row["end_0based_exclusive"]),
                    query_ids=frozenset(filter(None, re.split(r"[;,]", row["query_ids"]))),
                )
                previous = candidates.get(candidate_id)
                if previous is not None and previous != candidate:
                    raise ConsolidationError(f"Conflicting candidate ID: {candidate_id}")
                candidates[candidate_id] = candidate
    candidate_to_group: dict[str, str] = {}
    for path in _read_tsv_paths(neighborhood_pattern):
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                group_id = row["neighborhood_id"]
                for candidate_id in filter(None, row["candidate_ids"].split(";")):
                    old = candidate_to_group.get(candidate_id)
                    if old and old != group_id:
                        raise ConsolidationError(f"Candidate in multiple neighborhoods: {candidate_id}")
                    candidate_to_group[candidate_id] = group_id
    if not candidates:
        raise ConsolidationError("No Stage-02 candidate rows matched input.candidate_glob")
    return candidates, candidate_to_group


def classify_query_ids(query_ids: Iterable[str]) -> tuple[set[str], set[str], set[str], str]:
    """Classify unique query IDs by their authoritative Aa/Ab name prefix."""
    aa = {item for item in query_ids if re.match(r"^Aa(?:\d|_)", item, re.IGNORECASE)}
    ab = {item for item in query_ids if re.match(r"^Ab(?:\d|_)", item, re.IGNORECASE)}
    unknown = set(query_ids) - aa - ab
    inferred = "mat_Aa" if len(aa) > len(ab) else "mat_Ab" if len(ab) > len(aa) else "ambiguous"
    return aa, ab, unknown, inferred


def build_genomic_groups(
    proteins: Iterable[ProteinRecord], candidates: dict[str, CandidateRecord],
    candidate_to_group: dict[str, str],
) -> list[GenomicGroup]:
    """Join proteins to candidates and physical Stage-02 neighborhoods."""
    groups: dict[tuple[str, str, str], GenomicGroup] = {}
    for protein in proteins:
        candidate_ids = tuple(filter(None, protein.metadata["candidate_ids"].split(";")))
        if not candidate_ids or candidate_ids == (".",):
            raise ConsolidationError(f"{protein.protein_id}: no candidate provenance")
        member_candidates: list[CandidateRecord] = []
        group_ids: set[str] = set()
        for candidate_id in candidate_ids:
            candidate = candidates.get(candidate_id)
            if candidate is None:
                raise ConsolidationError(f"{protein.protein_id}: unknown candidate {candidate_id}")
            member_candidates.append(candidate)
            group_ids.add(candidate_to_group.get(candidate_id, candidate_id))
        if len(group_ids) != 1:
            raise ConsolidationError(f"{protein.protein_id}: candidates span multiple neighborhoods")
        group_id = next(iter(group_ids))
        scaffold = member_candidates[0].scaffold
        key = (protein.metadata["sample"], scaffold, group_id)
        group = groups.setdefault(key, GenomicGroup(key[0], group_id, scaffold))
        group.proteins.append(protein)
        known = {item.candidate_id for item in group.candidates}
        group.candidates.extend(item for item in member_candidates if item.candidate_id not in known)
    result = sorted(groups.values(), key=lambda item: (item.sample, *item.sort_key))
    for group in result:
        queries = set().union(*(item.query_ids for item in group.candidates))
        group.aa_queries, group.ab_queries, group.unknown_queries, group.inferred_sublocus = classify_query_ids(queries)
        if group.unknown_queries:
            group.warning = "unclassified_query_ids"
    return result


def construct_instances(groups: Iterable[GenomicGroup]) -> list[LocusInstance]:
    """Build true same-scaffold pairs before deterministic arbitrary pairs.

    Multiple Aa or Ab groups on one scaffold do not provide unique phase. Such
    groups remain unpaired until the explicit arbitrary bookkeeping pass.
    """
    by_sample: dict[str, list[GenomicGroup]] = {}
    for group in groups:
        by_sample.setdefault(group.sample, []).append(group)
    instances: list[LocusInstance] = []
    for sample in sorted(by_sample):
        aa = sorted((g for g in by_sample[sample] if g.inferred_sublocus == "mat_Aa"), key=lambda g: g.sort_key)
        ab = sorted((g for g in by_sample[sample] if g.inferred_sublocus == "mat_Ab"), key=lambda g: g.sort_key)
        # Ordinary haploid-shaped observations pass through without instance
        # labels. Reconstruction is reserved for samples with duplicated Aa or
        # Ab genomic groups.
        if len(aa) <= 1 and len(ab) <= 1:
            instances.append(LocusInstance(
                sample, "", "", 0, "simple_passthrough",
                aa[0] if aa else None, ab[0] if ab else None,
                "simple_sample_no_reconstruction",
            ))
            continue
        used: set[str] = set()
        number = 0
        for scaffold in sorted({g.scaffold for g in aa + ab}):
            saa = [g for g in aa if g.scaffold == scaffold and g.group_id not in used]
            sab = [g for g in ab if g.scaffold == scaffold and g.group_id not in used]
            if len(saa) == len(sab) == 1:
                number += 1
                instance_id = f"{sample}_ti{number}"
                saa[0].assigned_instance_id = sab[0].assigned_instance_id = instance_id
                used.update((saa[0].group_id, sab[0].group_id))
                instances.append(LocusInstance(sample, instance_id, "true", number, "complete", saa[0], sab[0], "same_scaffold"))
            elif saa and sab:
                for group in saa + sab:
                    group.warning = ";".join(filter(None, (group.warning, "same_scaffold_pairing_ambiguous")))
        remaining_aa = [g for g in aa if g.group_id not in used]
        remaining_ab = [g for g in ab if g.group_id not in used]
        for index in range(max(len(remaining_aa), len(remaining_ab))):
            left = remaining_aa[index] if index < len(remaining_aa) else None
            right = remaining_ab[index] if index < len(remaining_ab) else None
            number += 1
            instance_id = f"{sample}_ai{number}"
            if left:
                left.assigned_instance_id = instance_id
            if right:
                right.assigned_instance_id = instance_id
            status = "complete" if left and right else "partial_missing_Aa" if right else "partial_missing_Ab"
            reason = "deterministic_unphased_pairing" if left and right else "unpaired_Ab" if right else "unpaired_Aa"
            instances.append(LocusInstance(sample, instance_id, "arbitrary", number, status, left, right, reason))
    assigned = [g.group_id for g in groups if g.assigned_instance_id]
    if len(assigned) != len(set(assigned)):
        raise ConsolidationError("A genomic group was assigned more than once")
    return instances


def _group_row(group: GenomicGroup) -> dict[str, Any]:
    original_loci = sorted({item.metadata["locus"] for item in group.proteins})
    return {
        "sample": group.sample, "group_id": group.group_id,
        "scaffold": group.scaffold, "genomic_start": group.start,
        "genomic_end": group.end,
        "work_unit_ids": ";".join(sorted({c.work_unit_id for c in group.candidates})),
        "candidate_ids": ";".join(sorted(c.candidate_id for c in group.candidates)),
        "protein_ids": ";".join(sorted(p.protein_id for p in group.proteins)),
        "hd_types": ";".join(sorted({p.metadata["hd_type"] for p in group.proteins})),
        "original_locus": ";".join(original_loci),
        "aa_query_ids": ";".join(sorted(group.aa_queries)), "aa_query_count": len(group.aa_queries),
        "ab_query_ids": ";".join(sorted(group.ab_queries)), "ab_query_count": len(group.ab_queries),
        "unknown_query_ids": ";".join(sorted(group.unknown_queries)),
        "inferred_sublocus": group.inferred_sublocus,
        "assigned_instance_id": group.assigned_instance_id,
        "status": (
            "assigned" if group.assigned_instance_id
            else "review" if group.inferred_sublocus == "ambiguous"
            else "simple_passthrough"
        ),
        "warning": group.warning or ("equal_query_counts" if group.inferred_sublocus == "ambiguous" else ""),
    }


def _instance_side(group: GenomicGroup | None, prefix: str) -> dict[str, Any]:
    if group is None:
        return {f"{prefix}_group_id": "", f"{prefix}_scaffold": "", f"{prefix}_work_unit_id": "", f"{prefix}_candidate_ids": "", f"{prefix}_query_ids": "", f"{prefix}_query_count": 0}
    queries = group.aa_queries if prefix == "aa" else group.ab_queries
    return {
        f"{prefix}_group_id": group.group_id, f"{prefix}_scaffold": group.scaffold,
        f"{prefix}_work_unit_id": ";".join(sorted({c.work_unit_id for c in group.candidates})),
        f"{prefix}_candidate_ids": ";".join(sorted(c.candidate_id for c in group.candidates)),
        f"{prefix}_query_ids": ";".join(sorted(queries)), f"{prefix}_query_count": len(queries),
    }


def _instance_row(instance: LocusInstance) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sample": instance.sample, "normalized_strain_name": "",
        "instance_id": instance.instance_id, "instance_type": instance.instance_type,
        "instance_number": instance.number if instance.instance_type else "",
        "instance_suffix": instance.instance_suffix,
        "instance_status": instance.status,
        "same_scaffold": str(bool(instance.aa_group and instance.ab_group and instance.aa_group.scaffold == instance.ab_group.scaffold)).lower(),
        "pairing_reason": instance.pairing_reason,
    }
    row.update(_instance_side(instance.aa_group, "aa"))
    row.update(_instance_side(instance.ab_group, "ab"))
    return row


def _write_tsv(path: Path, columns: tuple[str, ...], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path, proteins: list[ProteinRecord], groups: list[GenomicGroup],
    instances: list[LocusInstance], overwrite: bool,
) -> None:
    """Validate and atomically install all cleanup FASTA and audit outputs."""
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        group_by_protein = {p.protein_id: group for group in groups for p in group.proteins}
        with (temporary / "final_HD_all.cleaned.faa").open("w", encoding="utf-8") as handle:
            for protein in proteins:
                group = group_by_protein[protein.protein_id]
                if group.inferred_sublocus == "ambiguous":
                    continue
                instance = next(
                    item for item in instances
                    if item.sample == group.sample
                    and (item.aa_group is group or item.ab_group is group)
                )
                additions = [f"inferred_sublocus={group.inferred_sublocus}"]
                if instance.instance_type:
                    additions.extend((
                        f"instance_id={instance.instance_id}",
                        f"instance_type={instance.instance_type}",
                        f"instance_number={instance.number}",
                        f"instance_suffix={instance.instance_suffix}",
                        f"instance_status={instance.status}",
                    ))
                handle.write(f">{protein.header} {' '.join(additions)}\n")
                for offset in range(0, len(protein.sequence), 80):
                    handle.write(protein.sequence[offset:offset + 80] + "\n")
        with (temporary / "ambiguous_sublocus_review.faa").open("w", encoding="utf-8") as handle:
            for group in groups:
                if group.inferred_sublocus != "ambiguous":
                    continue
                for protein in sorted(group.proteins, key=lambda item: item.protein_id):
                    handle.write(f">{protein.header} inferred_sublocus=ambiguous instance_id=.\n")
                    for offset in range(0, len(protein.sequence), 80):
                        handle.write(protein.sequence[offset:offset + 80] + "\n")
        group_rows = [_group_row(group) for group in groups]
        _write_tsv(temporary / "genomic_group_assignments.tsv", GROUP_COLUMNS, group_rows)
        _write_tsv(temporary / "ambiguous_sublocus_groups.tsv", GROUP_COLUMNS, (row for row in group_rows if row["inferred_sublocus"] == "ambiguous"))
        _write_tsv(temporary / "locus_instance_assignments.tsv", INSTANCE_COLUMNS, (_instance_row(item) for item in instances))
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(temporary, output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def run(config: dict[str, Any]) -> tuple[list[GenomicGroup], list[LocusInstance]]:
    """Execute the complete deterministic consolidation workflow."""
    proteins = load_proteins(Path(config["input"]["fasta"]))
    candidates, memberships = load_candidate_provenance(
        config["input"]["candidate_glob"], config["input"]["neighborhood_glob"]
    )
    groups = build_genomic_groups(proteins, candidates, memberships)
    instances = construct_instances(groups)
    write_outputs(Path(config["output"]["directory"]), proteins, groups, instances, config["execution"]["overwrite"])
    LOGGER.info(
        "Consolidated proteins=%d groups=%d instances=%d ambiguous_groups=%d",
        len(proteins), len(groups), len(instances),
        sum(group.inferred_sublocus == "ambiguous" for group in groups),
    )
    return groups, instances


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the cleanup CLI and return a process exit status."""
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"].upper()),
            format="%(asctime)s %(levelname)s %(message)s",
        )
        run(config)
    except Exception as exc:
        LOGGER.error("Stage-05 consolidation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
