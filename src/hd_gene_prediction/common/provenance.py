"""Hashing, atomic output, and stage-manifest provenance utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .models import FileProvenance
from .paths import LAYOUT_VERSION, SCHEMA_VERSION, STAGE_NAMES


class ManifestValidationError(ValueError):
    """Indicate an absent, malformed, incomplete, or inconsistent manifest."""


def utc_timestamp() -> str:
    """Return the current UTC timestamp in ISO 8601 notation.

    Returns:
        Timezone-aware timestamp ending in ``+00:00``.
    """
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate the SHA-256 digest of a file without loading it in memory.

    Args:
        path: File to hash.
        chunk_size: Number of bytes read per iteration.

    Returns:
        Lowercase hexadecimal digest.

    Raises:
        FileNotFoundError: If the path is not a regular file.
        ValueError: If ``chunk_size`` is not positive.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_sets_for_json(value: Any) -> Any:
    """Recursively replace sets with deterministically ordered JSON lists.

    Existing dictionaries, lists, and tuples retain their container types so
    their canonical JSON representation is unchanged. Only ``set`` and
    ``frozenset`` values are replaced.

    Args:
        value: Arbitrarily nested configuration value.

    Returns:
        Value with every set-like container converted to a sorted list.
    """
    if isinstance(value, dict):
        return {
            key: _normalize_sets_for_json(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_sets_for_json(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_sets_for_json(item) for item in value)
    if isinstance(value, (set, frozenset)):
        normalized = [_normalize_sets_for_json(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ),
        )
    return value


def configuration_hash(config: dict[str, Any]) -> str:
    """Hash a configuration using deterministic canonical JSON.

    Args:
        config: Resolved configuration, optionally containing nested sets.

    Returns:
        Lowercase SHA-256 hexadecimal digest.
    """
    encoded = json.dumps(
        _normalize_sets_for_json(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_commit(repository: Path) -> str | None:
    """Detect the current Git commit without requiring a clean worktree.

    Args:
        repository: Path within the target repository.

    Returns:
        Commit hash, or ``None`` when Git metadata is unavailable.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def collect_software_versions(
    repository: Path,
    miniprot_version: str,
) -> dict[str, str | None]:
    """Collect runtime, miniprot, and repository version information.

    Args:
        repository: Repository path for Git detection.
        miniprot_version: Previously queried miniprot version string.

    Returns:
        Software provenance mapping.
    """
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "miniprot": miniprot_version,
        "git_commit": git_commit(repository),
    }


def relative_path(path: Path, root: Path) -> str:
    """Prefer a stage-relative path while safely supporting external files.

    Args:
        path: Path to record.
        root: Stage output root.

    Returns:
        Relative POSIX path when ``path`` is under ``root``; absolute path
        otherwise.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def file_provenance(
    path: Path,
    root: Path,
    include_hash: bool = True,
) -> FileProvenance:
    """Create a file provenance entry.

    Args:
        path: Existing regular file.
        root: Root used to relativize output paths.
        include_hash: Calculate SHA-256 when true.

    Returns:
        File provenance record.

    Raises:
        FileNotFoundError: If ``path`` is not a regular file.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Required provenance file is missing: {path}")
    return FileProvenance(
        relative_path(path, root),
        sha256_file(path) if include_hash else None,
        path.stat().st_size,
    )


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically replace a JSON file with a fully serialized payload.

    Args:
        path: Destination path.
        payload: JSON-compatible object or dataclass.

    Raises:
        OSError: If temporary or destination files cannot be written.
        TypeError: If ``payload`` cannot be serialized.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = asdict(payload) if hasattr(payload, "__dataclass_fields__") else payload
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace a UTF-8 text file.

    Args:
        path: Destination path.
        text: Complete text payload.

    Raises:
        OSError: If temporary or destination files cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_tsv(
    path: Path,
    columns: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    """Atomically write a deterministic UTF-8 tab-separated table.

    Args:
        path: Destination table path.
        columns: Ordered output columns.
        rows: Row mappings in desired deterministic order.

    Raises:
        OSError: If temporary or destination files cannot be written.
        ValueError: If a row contains a field outside ``columns``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(columns),
                delimiter="\t",
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def validate_upstream_manifest(
    manifest_path: Path,
    expected_stage: str,
    expected_schema_version: str = SCHEMA_VERSION,
    required_status: str = "completed",
    verify_hashes: bool = True,
    allow_failed_work_units: bool = False,
) -> dict[str, Any]:
    """Validate an authoritative upstream stage manifest and its outputs.

    Args:
        manifest_path: Upstream ``manifest.json`` path.
        expected_stage: Required stage identifier.
        expected_schema_version: Required schema version.
        required_status: Required top-level completion status.
        verify_hashes: Recalculate hashes recorded for required outputs.
        allow_failed_work_units: Permit work units marked ``failed``.

    Returns:
        Parsed manifest dictionary.

    Raises:
        ManifestValidationError: If JSON, metadata, status, files, or hashes
            fail validation.
    """
    if not manifest_path.is_file():
        raise ManifestValidationError(f"Manifest does not exist: {manifest_path}")
    try:
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(
            f"Cannot read valid manifest JSON: {manifest_path}: {exc}"
        ) from exc
    checks = {
        "stage": expected_stage,
        "schema_version": expected_schema_version,
        "status": required_status,
    }
    for key, expected in checks.items():
        if manifest.get(key) != expected:
            raise ManifestValidationError(
                f"Manifest {key} is {manifest.get(key)!r}; expected {expected!r}"
            )
    if not allow_failed_work_units and any(
        entry.get("status") == "failed" for entry in manifest.get("work_units", [])
    ):
        raise ManifestValidationError("Upstream manifest contains failed work units")
    if manifest.get("layout_version") != LAYOUT_VERSION:
        raise ManifestValidationError(
            "Upstream manifest uses an incompatible storage layout: "
            f"{manifest.get('layout_version')!r}; expected {LAYOUT_VERSION!r}. "
            "Stage-centric results cannot be resumed; run the stage afresh."
        )
    pipeline_root = manifest_path.parent.parent
    for entry in manifest.get("outputs", {}).get("required_files", []):
        recorded = Path(entry["path"])
        output = recorded if recorded.is_absolute() else pipeline_root / recorded
        if not output.is_file():
            raise ManifestValidationError(f"Required upstream output missing: {output}")
        expected_hash = entry.get("sha256")
        if verify_hashes and expected_hash and sha256_file(output) != expected_hash:
            raise ManifestValidationError(f"Hash mismatch for upstream output: {output}")
    return manifest


def _empty_stage_sections() -> dict[str, dict[str, Any]]:
    """Return independent pending state dictionaries for every stage."""
    return {
        "01_miniprot": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "config_sha256": None,
            "input_signature": None,
            "software_version": None,
            "alignment_count_total": 0,
            "alignment_count_passing": 0,
            "outputs": {},
            "commands": {},
            "error": None,
        },
        "02_candidates": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "config_sha256": None,
            "input_signature": None,
            "candidate_count": 0,
            "neighborhood_count": 0,
            "selected_neighborhood_count": 0,
            "selection_policy": None,
            "outputs": {},
            "error": None,
        },
        "03_hints": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "config_sha256": None,
            "input_signature": None,
            "hint_count": 0,
            "hint_group_count": 0,
            "cdspart_hint_count": 0,
            "genicpart_hint_count": 0,
            "irpart_hint_count": 0,
            "intron_hint_count": 0,
            "selected_parent_alignment_count": 0,
            "filtered_parent_alignment_count": 0,
            "candidate_count": 0,
            "supporting_alignment_count": 0,
            "candidate_genicpart_count": 0,
            "n_terminal_expansion_count": 0,
            "c_terminal_expansion_count": 0,
            "total_requested_expansion_bp": 0,
            "total_allocated_expansion_bp": 0,
            "expansions_clipped_by_contig_edge": 0,
            "expansions_reduced_by_neighbor_competition": 0,
            "reliable_internal_intergenic_gap_count": 0,
            "ambiguous_short_gap_count": 0,
            "internal_irpart_count": 0,
            "outer_irpart_count": 0,
            "irpart_bp": 0,
            "omitted_short_hints": 0,
            "candidates_lacking_reliable_terminal_alignment_evidence": 0,
            "total_native_miniprot_cds_features": 0,
            "phase_0_count": 0,
            "phase_1_count": 0,
            "phase_2_count": 0,
            "missing_phase_count": 0,
            "invalid_phase_count": 0,
            "frameshift_associated_cdspart_count": 0,
            "cdspart_dot_phase_count": 0,
            "outputs": {},
            "error": None,
        },
        "04_prediction": {
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "config_sha256": None,
            "input_signature": None,
            "augustus_version": None,
            "hmmer_version": None,
            "augustus_gene_count": 0,
            "augustus_protein_count": 0,
            "HD1_count": 0,
            "HD2_count": 0,
            "HD_unk_count": 0,
            "no_HD_hit_count": 0,
            "final_HD1_count": 0,
            "final_HD2_count": 0,
            "final_HD_count": 0,
            "outputs": {},
            "commands": {},
            "error": None,
        },
    }


def create_contig_manifest(work_unit: dict[str, Any]) -> dict[str, Any]:
    """Create a pending sample-centric contig manifest.

    Args:
        work_unit: Immutable work-unit identity mapping.

    Returns:
        New manifest payload with all stage sections initialized.

    Raises:
        ValueError: If a required identity field is absent.
    """
    required = {
        "work_unit_id",
        "sample",
        "locus",
        "source_fasta",
        "source_record",
        "contig_id",
        "contig_key",
        "region_type",
        "sequence_length",
        "sequence_sha256",
    }
    missing = sorted(required - set(work_unit))
    if missing:
        raise ValueError(f"Work-unit identity lacks: {', '.join(missing)}")
    if work_unit["locus"] not in {"mat_Aa", "mat_Ab"}:
        raise ValueError(f"Unsupported work-unit locus: {work_unit['locus']!r}")
    return {
        "schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "pipeline_name": "hd_gene_prediction",
        "work_unit": dict(work_unit),
        "overall_status": "pending",
        "stages": _empty_stage_sections(),
        "alerts": [],
    }


def load_contig_manifest(
    path: Path,
    expected_work_unit_id: str | None = None,
) -> dict[str, Any]:
    """Load and validate one authoritative per-contig manifest.

    Args:
        path: Manifest path.
        expected_work_unit_id: Optional identity expected by the caller.

    Returns:
        Parsed manifest.

    Raises:
        ManifestValidationError: If the file or contract is incompatible.
    """
    if not path.is_file():
        raise ManifestValidationError(f"Contig manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(
            f"Cannot read valid contig manifest {path}: {exc}"
        ) from exc
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ManifestValidationError(
            f"Incompatible contig-manifest schema {payload.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}. A fresh pipeline run is required."
        )
    if payload.get("layout_version") != LAYOUT_VERSION:
        raise ManifestValidationError(
            f"Incompatible contig-manifest layout {payload.get('layout_version')!r}; "
            f"expected {LAYOUT_VERSION!r}. A fresh pipeline run is required."
        )
    stages = payload.get("stages")
    if not isinstance(stages, dict) or any(stage not in stages for stage in STAGE_NAMES):
        raise ManifestValidationError(f"Contig manifest has incomplete stage state: {path}")
    observed = payload.get("work_unit", {}).get("work_unit_id")
    if expected_work_unit_id is not None and observed != expected_work_unit_id:
        raise ManifestValidationError(
            f"Contig manifest work-unit ID is {observed!r}; "
            f"expected {expected_work_unit_id!r}"
        )
    return payload


def _overall_status(stages: dict[str, dict[str, Any]]) -> str:
    """Derive compact overall state from ordered stage sections."""
    statuses = [stages[stage].get("status", "pending") for stage in STAGE_NAMES]
    if any(str(status).startswith("failed") for status in statuses):
        return "failed"
    final = statuses[-1]
    if final in {"completed", "completed_no_final_hd"}:
        return "completed" if final == "completed" else "empty"
    if final.startswith("skipped"):
        return "skipped"
    if any(status == "running" for status in statuses):
        return "running"
    if final == "no_augustus_predictions" or statuses[2] == "empty":
        return "empty"
    return "pending"


def update_contig_manifest(
    path: Path,
    work_unit: dict[str, Any],
    stage: str,
    section: dict[str, Any],
    alerts: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Atomically update one stage section while preserving all prior state.

    Args:
        path: Sole contig-manifest path.
        work_unit: Immutable current work-unit identity.
        stage: Canonical stage being updated.
        section: Stage fields to replace in the initialized section.
        alerts: Structured alerts to merge deterministically.

    Returns:
        Complete updated manifest payload.

    Raises:
        ValueError: If the stage or immutable identity is inconsistent.
        ManifestValidationError: If existing state uses an old contract.
    """
    if stage not in STAGE_NAMES:
        raise ValueError(f"Unknown HD pipeline stage: {stage}")
    payload = (
        load_contig_manifest(path, str(work_unit["work_unit_id"]))
        if path.exists()
        else create_contig_manifest(work_unit)
    )
    if payload["work_unit"] != work_unit:
        raise ValueError(
            f"Immutable work-unit identity changed for {work_unit['work_unit_id']}"
        )
    updated = dict(payload["stages"][stage])
    updated.update(section)
    payload["stages"][stage] = updated
    # A rerun of an upstream stage invalidates all cached downstream sections.
    # This keeps the sole contig manifest authoritative between stage jobs and
    # prevents stale stage-04 success from surviving a stage-01/02/03 change.
    empty_sections = _empty_stage_sections()
    stage_index = STAGE_NAMES.index(stage)
    for downstream in STAGE_NAMES[stage_index + 1 :]:
        payload["stages"][downstream] = empty_sections[downstream]
    merged_alerts = {
        json.dumps(item, sort_keys=True, separators=(",", ":")): item
        for item in [*payload.get("alerts", []), *alerts]
    }
    payload["alerts"] = [merged_alerts[key] for key in sorted(merged_alerts)]
    payload["overall_status"] = _overall_status(payload["stages"])
    atomic_write_json(path, payload)
    return payload


def validate_contig_stage(
    manifest_path: Path,
    expected_stage: str,
    allowed_statuses: Sequence[str],
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Validate one upstream stage section and its declared outputs.

    Args:
        manifest_path: Authoritative contig manifest.
        expected_stage: Stage section required by the caller.
        allowed_statuses: Valid completed/empty statuses.
        verify_hashes: Recalculate recorded output hashes when available.

    Returns:
        Complete validated contig manifest.

    Raises:
        ManifestValidationError: If state, outputs, or hashes are invalid.
    """
    payload = load_contig_manifest(manifest_path)
    if expected_stage not in STAGE_NAMES:
        raise ValueError(f"Unknown HD pipeline stage: {expected_stage}")
    section = payload["stages"][expected_stage]
    if section.get("status") not in set(allowed_statuses):
        raise ManifestValidationError(
            f"{manifest_path}: {expected_stage} status {section.get('status')!r} "
            f"is not one of {sorted(set(allowed_statuses))}"
        )
    pipeline_root = manifest_path.parents[4]
    for name, entry in section.get("outputs", {}).items():
        recorded = entry.get("path") if isinstance(entry, dict) else entry
        if not recorded:
            raise ManifestValidationError(
                f"{manifest_path}: output {name!r} has no path"
            )
        output = Path(recorded)
        if not output.is_absolute():
            output = pipeline_root / output
        if not output.is_file():
            raise ManifestValidationError(f"Required contig output missing: {output}")
        expected = entry.get("sha256") if isinstance(entry, dict) else None
        if verify_hashes and expected and sha256_file(output) != expected:
            raise ManifestValidationError(f"Hash mismatch for contig output: {output}")
    return payload
