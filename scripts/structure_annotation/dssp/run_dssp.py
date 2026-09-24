#!/usr/bin/env python3
"""Run mkdssp on standardized PDBs and emit mapped residue tables."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from Bio.Data.PDBData import protein_letters_1to3
from Bio.PDB import PDBParser
from Bio.PDB.DSSP import make_dssp_dict, residue_max_acc
from Bio.PDB.Polypeptide import is_aa


STRUCTURE_ANNOTATION_DIR = Path(__file__).resolve().parents[1]
if str(STRUCTURE_ANNOTATION_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_ANNOTATION_DIR))

from common import (  # noqa: E402
    StructureAnnotationError,
    atomic_write_text,
    get_config_value,
    load_config,
    render_tsv,
)


LOGGER = logging.getLogger("dssp_annotation")
VERSION_PATTERN = re.compile(r"(?<!\d)(\d+)\.(\d+)(?:\.(\d+))?")
SANDER_MAX_ASA = residue_max_acc["Sander"]

DSSP_COLUMNS = (
    "structure_id",
    "chain_id",
    "residue_number",
    "insertion_code",
    "sequence_index",
    "amino_acid",
    "dssp_code",
    "secondary_structure_class",
    "absolute_accessibility",
    "relative_accessibility",
    "phi",
    "psi",
)
MASTER_COLUMNS = (
    "structure_id",
    "sequence_index",
    "amino_acid",
    "chain_id",
    "pdb_residue_number",
    "pdb_insertion_code",
    "dssp_code",
    "secondary_structure_class",
    "absolute_accessibility",
    "relative_accessibility",
    "phi",
    "psi",
)
MANIFEST_COLUMNS = (
    "structure_id",
    "input_pdb",
    "raw_dssp_output",
    "normalized_tsv",
    "residue_count_input",
    "residue_count_dssp",
    "status",
    "notes",
)
REQUIRED_MAPPING_COLUMNS = frozenset(
    {
        "structure_id",
        "pdb_chain_id",
        "pdb_residue_number",
        "pdb_insertion_code",
        "sequence_index",
    }
)


class DSSPError(StructureAnnotationError):
    """Raised for mkdssp execution, parsing, or residue mapping failures."""


@dataclass(frozen=True)
class DSSPResult:
    """One successful or resumed DSSP annotation."""

    manifest_row: dict[str, Any]
    rows: tuple[dict[str, Any], ...]


Runner = Callable[..., subprocess.CompletedProcess[str]]


def discover_pdbs(pdb_output_dir: str | Path) -> list[Path]:
    """Return deterministic top-level standardized PDB inputs."""

    directory = Path(pdb_output_dir).expanduser().resolve(strict=False)
    if not directory.is_dir():
        raise DSSPError(
            "PDB conversion output directory is absent; run PDB conversion first: "
            f"{directory}"
        )
    pdbs = sorted(path for path in directory.glob("*.pdb") if path.is_file())
    if not pdbs:
        raise DSSPError(
            "PDB conversion output directory contains no *.pdb files; run PDB "
            f"conversion first: {directory}"
        )
    return pdbs


def simplified_secondary_structure(dssp_code: str) -> str:
    """Collapse DSSP codes while retaining the original code separately."""

    code = dssp_code.strip().upper()
    if code in {"H", "G", "I"}:
        return "helix"
    if code in {"E", "B"}:
        return "strand"
    return "coil"


def _version_tuple(version_text: str) -> tuple[int, int, int]:
    match = VERSION_PATTERN.search(version_text)
    if not match:
        raise DSSPError(f"could not parse mkdssp version from: {version_text!r}")
    return tuple(int(part or 0) for part in match.groups())


def get_mkdssp_version(
    executable: str, *, runner: Runner = subprocess.run
) -> tuple[str, tuple[int, int, int]]:
    """Query mkdssp so command syntax can be selected by installed version."""

    try:
        completed = runner(
            [executable, "--version"],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DSSPError(f"DSSP executable not found: {executable}") from exc
    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    if completed.returncode != 0:
        raise DSSPError(
            f"{executable} --version failed with exit code {completed.returncode}: "
            f"{output.strip()}"
        )
    return output.strip(), _version_tuple(output)


def build_dssp_command(
    executable: str, input_pdb: str | Path, version: tuple[int, int, int]
) -> list[str]:
    """Build the stdout-producing CLI supported by the detected DSSP release."""

    if version >= (4, 0, 0):
        return [executable, "--output-format=dssp", str(input_pdb)]
    return [executable, str(input_pdb)]


def load_residue_mapping(
    path: str | Path,
) -> dict[tuple[str, str, int, str], dict[str, str]]:
    """Load the conversion map keyed by structure, chain, number, insertion."""

    mapping_path = Path(path)
    if not mapping_path.is_file() or mapping_path.stat().st_size <= 0:
        raise DSSPError(
            "PDB residue mapping is absent; run PDB conversion first: "
            f"{mapping_path}"
        )
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = frozenset(reader.fieldnames or ())
        missing = sorted(REQUIRED_MAPPING_COLUMNS - fields)
        if missing:
            raise DSSPError(
                f"PDB residue mapping lacks columns: {', '.join(missing)}"
            )
        result: dict[tuple[str, str, int, str], dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            try:
                residue_number = int(row["pdb_residue_number"])
            except (TypeError, ValueError) as exc:
                raise DSSPError(
                    f"invalid pdb_residue_number at {mapping_path}:{line_number}"
                ) from exc
            key = (
                row["structure_id"],
                row["pdb_chain_id"],
                residue_number,
                row["pdb_insertion_code"] or "",
            )
            if key in result:
                raise DSSPError(f"duplicate PDB residue mapping key: {key}")
            result[key] = dict(row)
    if not result:
        raise DSSPError(f"PDB residue mapping contains no residue rows: {mapping_path}")
    return result


def _relative_accessibility(amino_acid: str, accessibility: int) -> str:
    three_letter = protein_letters_1to3.get(amino_acid.upper())
    maximum = SANDER_MAX_ASA.get(three_letter) if three_letter else None
    if maximum is None:
        return ""
    return f"{min(1.0, float(accessibility) / maximum):.6f}"


def parse_and_map_dssp(
    raw_dssp_path: str | Path,
    structure_id: str,
    residue_mapping: Mapping[tuple[str, str, int, str], Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Parse DSSP output and join every annotation to the conversion map."""

    try:
        dssp_dictionary, keys = make_dssp_dict(str(raw_dssp_path))
    except Exception as exc:
        raise DSSPError(f"cannot parse DSSP output {raw_dssp_path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    seen_mapping_keys: set[tuple[str, str, int, str]] = set()
    for chain_id, residue_id in keys:
        _, residue_number, insertion_code = residue_id
        insertion = "" if insertion_code == " " else insertion_code
        mapping_key = (structure_id, chain_id, residue_number, insertion)
        if mapping_key in seen_mapping_keys:
            raise DSSPError(f"duplicate DSSP residue key: {mapping_key}")
        seen_mapping_keys.add(mapping_key)
        mapped = residue_mapping.get(mapping_key)
        if mapped is None:
            raise DSSPError(
                "DSSP residue is absent from pdb_residue_mapping.tsv: "
                f"{mapping_key}"
            )
        values = dssp_dictionary[(chain_id, residue_id)]
        amino_acid, dssp_code, accessibility, phi, psi = values[:5]
        rows.append(
            {
                "structure_id": structure_id,
                "chain_id": chain_id,
                "residue_number": residue_number,
                "insertion_code": insertion,
                "sequence_index": int(mapped["sequence_index"]),
                "amino_acid": amino_acid,
                "dssp_code": dssp_code,
                "secondary_structure_class": simplified_secondary_structure(
                    dssp_code
                ),
                "absolute_accessibility": accessibility,
                "relative_accessibility": _relative_accessibility(
                    amino_acid, accessibility
                ),
                "phi": f"{phi:g}",
                "psi": f"{psi:g}",
            }
        )
    if not rows:
        raise DSSPError(f"DSSP output contains no residue annotations: {raw_dssp_path}")
    return rows


def _read_normalized_table(path: Path, structure_id: str) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise DSSPError(f"normalized DSSP table is missing or empty: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != DSSP_COLUMNS:
            raise DSSPError(f"normalized DSSP table has unexpected columns: {path}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise DSSPError(f"normalized DSSP table contains no residue rows: {path}")
    if any(row["structure_id"] != structure_id for row in rows):
        raise DSSPError(f"normalized DSSP table has a structure ID mismatch: {path}")
    return rows


def _pdb_protein_residue_keys(path: Path) -> set[tuple[str, int, str]]:
    try:
        structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    except Exception as exc:
        raise DSSPError(f"cannot parse standardized PDB {path}: {exc}") from exc
    models = list(structure.get_models())
    if len(models) != 1:
        raise DSSPError(
            f"standardized PDB must contain exactly one model, found {len(models)}: {path}"
        )
    keys: set[tuple[str, int, str]] = set()
    for chain in models[0]:
        for residue in chain:
            if not is_aa(residue, standard=False):
                continue
            _, residue_number, insertion_code = residue.id
            insertion = "" if insertion_code == " " else insertion_code
            key = (str(chain.id), residue_number, insertion)
            if key in keys:
                raise DSSPError(f"duplicate protein residue key in PDB {path}: {key}")
            keys.add(key)
    if not keys:
        raise DSSPError(f"standardized PDB contains no protein residues: {path}")
    return keys


def _missing_note(
    pdb_keys: set[tuple[str, int, str]], rows: Sequence[Mapping[str, Any]]
) -> str:
    dssp_keys = {
        (row["chain_id"], int(row["residue_number"]), row["insertion_code"])
        for row in rows
    }
    if len(dssp_keys) != len(rows):
        raise DSSPError("normalized DSSP rows contain duplicate residue keys")
    unexpected = dssp_keys - pdb_keys
    if unexpected:
        raise DSSPError(
            "DSSP produced residues absent from the input PDB: "
            + ", ".join(f"{c}:{n}{i}" for c, n, i in sorted(unexpected))
        )
    missing = sorted(pdb_keys - dssp_keys)
    if not missing:
        return ""
    preview = ",".join(f"{chain}:{number}{insertion}" for chain, number, insertion in missing[:10])
    if len(missing) > 10:
        preview += ",..."
    return f"missing_dssp_residues={len(missing)} ({preview})"


def annotate_one(
    input_pdb: str | Path,
    raw_dir: str | Path,
    table_dir: str | Path,
    executable: str,
    version: tuple[int, int, int],
    residue_mapping: Mapping[tuple[str, str, int, str], Mapping[str, str]],
    *,
    overwrite: bool = False,
    runner: Runner = subprocess.run,
) -> DSSPResult:
    """Run, parse, map, and validate DSSP for one standardized PDB."""

    pdb_path = Path(input_pdb).resolve(strict=False)
    structure_id = pdb_path.stem
    raw_output = Path(raw_dir) / f"{structure_id}.dssp"
    normalized_tsv = Path(table_dir) / f"{structure_id}.dssp.tsv"
    pdb_keys = _pdb_protein_residue_keys(pdb_path)

    if raw_output.exists() or normalized_tsv.exists():
        if not overwrite:
            if (
                not raw_output.is_file()
                or raw_output.stat().st_size <= 0
                or not normalized_tsv.is_file()
            ):
                raise DSSPError(
                    "incomplete existing DSSP outputs with dssp.overwrite=false for "
                    f"{structure_id}"
                )
            existing_rows = _read_normalized_table(normalized_tsv, structure_id)
            rows = parse_and_map_dssp(raw_output, structure_id, residue_mapping)
            if render_tsv(DSSP_COLUMNS, rows) != render_tsv(
                DSSP_COLUMNS, existing_rows
            ):
                raise DSSPError(
                    "existing raw and normalized DSSP outputs disagree for "
                    f"{structure_id}"
                )
            note = _missing_note(pdb_keys, rows)
            return DSSPResult(
                manifest_row={
                    "structure_id": structure_id,
                    "input_pdb": str(pdb_path),
                    "raw_dssp_output": str(raw_output.resolve(strict=False)),
                    "normalized_tsv": str(normalized_tsv.resolve(strict=False)),
                    "residue_count_input": len(pdb_keys),
                    "residue_count_dssp": len(rows),
                    "status": "skipped_existing",
                    "notes": "; ".join(
                        part for part in ("validated_existing_output", note) if part
                    ),
                },
                rows=tuple(rows),
            )

    existed_before = raw_output.exists() or normalized_tsv.exists()
    command = build_dssp_command(executable, pdb_path, version)
    LOGGER.debug("DSSP command: %r", command)
    try:
        completed = runner(command, text=True, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise DSSPError(f"DSSP executable not found: {executable}") from exc
    if completed.returncode != 0:
        error = (completed.stderr or completed.stdout or "no diagnostic output").strip()
        raise DSSPError(
            f"mkdssp exited with code {completed.returncode} for {structure_id}: {error}"
        )
    if not completed.stdout.strip():
        raise DSSPError(f"mkdssp produced empty output for {structure_id}")
    if completed.stderr.strip():
        LOGGER.warning("mkdssp diagnostic for %s: %s", structure_id, completed.stderr.strip())

    raw_output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{raw_output.name}.", suffix=".tmp", dir=raw_output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(completed.stdout)
            handle.flush()
            os.fsync(handle.fileno())
        rows = parse_and_map_dssp(temporary, structure_id, residue_mapping)
        note = _missing_note(pdb_keys, rows)
        atomic_write_text(normalized_tsv, render_tsv(DSSP_COLUMNS, rows))
        temporary.replace(raw_output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    status = "overwritten" if existed_before else "annotated"
    return DSSPResult(
        manifest_row={
            "structure_id": structure_id,
            "input_pdb": str(pdb_path),
            "raw_dssp_output": str(raw_output.resolve(strict=False)),
            "normalized_tsv": str(normalized_tsv.resolve(strict=False)),
            "residue_count_input": len(pdb_keys),
            "residue_count_dssp": len(rows),
            "status": status,
            "notes": note,
        },
        rows=tuple(rows),
    )


def _master_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "structure_id": row["structure_id"],
            "sequence_index": row["sequence_index"],
            "amino_acid": row["amino_acid"],
            "chain_id": row["chain_id"],
            "pdb_residue_number": row["residue_number"],
            "pdb_insertion_code": row["insertion_code"],
            "dssp_code": row["dssp_code"],
            "secondary_structure_class": row["secondary_structure_class"],
            "absolute_accessibility": row["absolute_accessibility"],
            "relative_accessibility": row["relative_accessibility"],
            "phi": row["phi"],
            "psi": row["psi"],
        }
        for row in rows
    ]


def _failure_row(pdb: Path, config: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
    structure_id = pdb.stem
    return {
        "structure_id": structure_id,
        "input_pdb": str(pdb),
        "raw_dssp_output": str(Path(config["paths"]["dssp_raw_dir"]) / f"{structure_id}.dssp"),
        "normalized_tsv": str(
            Path(config["paths"]["dssp_table_dir"])
            / f"{structure_id}.dssp.tsv"
        ),
        "residue_count_input": "",
        "residue_count_dssp": "",
        "status": "failed",
        "notes": str(exc).replace("\t", " ").replace("\n", " "),
    }


def run_annotations(
    config: Mapping[str, Any], *, runner: Runner = subprocess.run
) -> dict[str, int]:
    """Annotate all standardized PDBs and write per-run aggregate audits."""

    pdbs = discover_pdbs(config["paths"]["pdb_output_dir"])
    mapping_path = (
        Path(config["paths"]["pdb_manifest_dir"]) / "pdb_residue_mapping.tsv"
    )
    residue_mapping = load_residue_mapping(mapping_path)
    executable = config["dssp"]["executable"]
    version_text, version = get_mkdssp_version(executable, runner=runner)
    LOGGER.info("DSSP executable=%s version=%s", executable, version_text)
    LOGGER.info("discovered %d standardized PDB(s)", len(pdbs))

    manifest_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for pdb in pdbs:
        try:
            result = annotate_one(
                pdb,
                config["paths"]["dssp_raw_dir"],
                config["paths"]["dssp_table_dir"],
                executable,
                version,
                residue_mapping,
                overwrite=config["dssp"]["overwrite"],
                runner=runner,
            )
        except Exception as exc:
            LOGGER.error("DSSP failed for %s: %s", pdb.stem, exc)
            failures.append(pdb.stem)
            manifest_rows.append(_failure_row(pdb, config, exc))
            continue
        manifest_rows.append(result.manifest_row)
        aggregate_rows.extend(_master_rows(result.rows))
        LOGGER.info("%s: %s", pdb.stem, result.manifest_row["status"])

    manifest_dir = Path(config["paths"]["dssp_manifest_dir"])
    table_dir = Path(config["paths"]["dssp_table_dir"])
    atomic_write_text(
        manifest_dir / "dssp_manifest.tsv",
        render_tsv(MANIFEST_COLUMNS, manifest_rows),
    )
    atomic_write_text(
        table_dir / "dssp_all_residues.tsv",
        render_tsv(MASTER_COLUMNS, aggregate_rows),
    )
    summary = {
        "discovered": len(pdbs),
        "annotated": sum(
            row["status"] in {"annotated", "overwritten"} for row in manifest_rows
        ),
        "skipped": sum(row["status"] == "skipped_existing" for row in manifest_rows),
        "failed": len(failures),
    }
    LOGGER.info(
        "DSSP summary: discovered=%d annotated=%d skipped=%d failed=%d",
        summary["discovered"],
        summary["annotated"],
        summary["skipped"],
        summary["failed"],
    )
    if failures and config["validation"]["fail_on_dssp_error"]:
        raise DSSPError("DSSP failed for structure IDs: " + ", ".join(failures))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DSSP on standardized PDBs and normalize residue annotations."
    )
    parser.add_argument("--config", required=True, help="shared structure YAML")
    parser.add_argument("--get-config", metavar="DOTTED_KEY")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, config["logging"]["level"]),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        if args.get_config:
            print(get_config_value(config, args.get_config))
            return 0
        summary = run_annotations(config)
    except (StructureAnnotationError, OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
