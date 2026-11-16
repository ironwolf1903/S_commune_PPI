#!/usr/bin/env python3
"""Convert canonical AF3 mmCIF predictions for the merged DSSP stage."""

from __future__ import annotations

import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Polypeptide import is_aa


STRUCTURE_ANNOTATION_DIR = Path(__file__).resolve().parents[1]
if str(STRUCTURE_ANNOTATION_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_ANNOTATION_DIR))
AF3_DIR = Path(__file__).resolve().parents[2] / "af3"
if str(AF3_DIR) not in sys.path:
    sys.path.insert(0, str(AF3_DIR))

from common import (  # noqa: E402
    StructureAnnotationError,
    atomic_write_text,
    render_tsv,
    sha256,
    verify_receipt,
    write_receipt,
)


LOGGER = logging.getLogger("af3_pdb_conversion")
PDB_CHAIN_IDS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

MAPPING_COLUMNS = (
    "structure_id",
    "cif_chain_id",
    "cif_residue_number",
    "cif_insertion_code",
    "residue_name",
    "pdb_chain_id",
    "pdb_residue_number",
    "pdb_insertion_code",
    "sequence_index",
    "mapping_status",
)
MANIFEST_COLUMNS = (
    "structure_id",
    "af3_job_directory",
    "input_cif",
    "input_cif_sha256",
    "output_pdb",
    "output_pdb_sha256",
    "chain_count",
    "residue_count_cif",
    "residue_count_pdb",
    "conversion_status",
    "mapping_required",
    "notes",
)


from af3_models import AF3WorkflowError, ModelInput  # noqa: E402
from af3_models import discover_model_cifs as _discover_model_cifs  # noqa: E402
from af3_models import structure_id_from_cif as structure_id_from_cif  # noqa: E402


class ConversionError(StructureAnnotationError):
    """Invalid AF3 discovery, coordinate conversion, or PDB validation."""


def discover_model_cifs(*args, **kwargs):
    """Translate shared AF3 discovery failures into the DSSP stage type."""

    try:
        return _discover_model_cifs(*args, **kwargs)
    except AF3WorkflowError as exc:
        raise ConversionError(str(exc)) from exc


@dataclass(frozen=True)
class ConversionResult:
    """Audit information and residue mappings from one conversion attempt."""

    manifest_row: dict[str, Any]
    mapping_rows: tuple[dict[str, Any], ...]


def _protein_residues(model: Any) -> Iterable[tuple[Any, Any]]:
    for chain in model:
        for residue in chain:
            if is_aa(residue, standard=False):
                yield chain, residue


def _chain_mapping(model: Any) -> dict[str, str]:
    original_ids = [str(chain.id) for chain in model]
    preserved = {
        chain_id
        for chain_id in original_ids
        if len(chain_id) == 1 and (chain_id == " " or chain_id.isalnum())
    }
    available = iter(
        chain_id for chain_id in PDB_CHAIN_IDS if chain_id not in preserved
    )
    mapping: dict[str, str] = {}
    for chain_id in original_ids:
        if len(chain_id) == 1 and (chain_id == " " or chain_id.isalnum()):
            mapping[chain_id] = chain_id
            continue
        try:
            mapping[chain_id] = next(available)
        except StopIteration as exc:
            raise ConversionError(
                "structure has more chains than can be represented by unique "
                "one-character PDB chain identifiers"
            ) from exc
    if len(set(mapping.values())) != len(mapping):
        raise ConversionError("chain mapping would collapse distinct CIF chains")
    return mapping


def _validate_model_limits(model: Any, chain_mapping: Mapping[str, str]) -> None:
    atom_count = 0
    nonempty_chain_count = 0
    for chain in model:
        if str(chain.id) not in chain_mapping:
            raise ConversionError(f"chain is absent from chain map: {chain.id!r}")
        chain_has_atoms = False
        for residue in chain:
            _, residue_number, insertion_code = residue.id
            if residue_number < -999 or residue_number > 9999:
                raise ConversionError(
                    f"residue number {residue_number} in chain {chain.id!r} "
                    "exceeds the legacy PDB range -999..9999"
                )
            if len(str(insertion_code)) != 1:
                raise ConversionError(
                    f"insertion code {insertion_code!r} in chain {chain.id!r} "
                    "cannot be represented in legacy PDB"
                )
            for atom in residue.get_unpacked_list():
                chain_has_atoms = True
                atom_count += 1
                if not all(math.isfinite(float(value)) for value in atom.coord):
                    raise ConversionError(
                        f"non-finite coordinate at atom {atom.get_full_id()}"
                    )
        nonempty_chain_count += int(chain_has_atoms)
    if atom_count == 0:
        raise ConversionError("model contains no atoms")
    if atom_count + nonempty_chain_count > 99999:
        raise ConversionError(
            "atom and TER serial records exceed the legacy PDB limit of 99999"
        )


def _make_mapping_rows(
    structure_id: str, model: Any, chain_mapping: Mapping[str, str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chain in model:
        cif_chain_id = str(chain.id)
        pdb_chain_id = chain_mapping[cif_chain_id]
        sequence_index = 0
        for residue in chain:
            if not is_aa(residue, standard=False):
                continue
            sequence_index += 1
            _, residue_number, insertion_code = residue.id
            insertion = "" if insertion_code == " " else str(insertion_code)
            status = "identity" if cif_chain_id == pdb_chain_id else "chain_remapped"
            rows.append(
                {
                    "structure_id": structure_id,
                    "cif_chain_id": cif_chain_id,
                    "cif_residue_number": residue_number,
                    "cif_insertion_code": insertion,
                    "residue_name": residue.resname.strip(),
                    "pdb_chain_id": pdb_chain_id,
                    "pdb_residue_number": residue_number,
                    "pdb_insertion_code": insertion,
                    "sequence_index": sequence_index,
                    "mapping_status": status,
                }
            )
    return rows


_sha256 = sha256


def _validate_written_pdb(
    path: Path,
    expected_residue_keys: set[tuple[str, int, str]],
    expected_chain_count: int,
) -> tuple[int, int]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ConversionError(f"PDB output is missing or empty: {path}")
    has_atom_record = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ATOM  "):
                has_atom_record = True
                break
    if not has_atom_record:
        raise ConversionError(f"PDB output contains no ATOM records: {path}")

    try:
        structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    except Exception as exc:
        raise ConversionError(f"cannot parse converted PDB {path}: {exc}") from exc
    models = list(structure.get_models())
    if len(models) != 1:
        raise ConversionError(
            f"converted PDB must contain exactly one model, found {len(models)}: {path}"
        )
    model = models[0]
    residues = list(_protein_residues(model))
    observed_keys = {
        (
            str(chain.id),
            residue.id[1],
            "" if residue.id[2] == " " else str(residue.id[2]),
        )
        for chain, residue in residues
    }
    if observed_keys != expected_residue_keys:
        raise ConversionError(
            "protein residue identity changed during conversion: "
            f"expected={sorted(expected_residue_keys)!r}, "
            f"observed={sorted(observed_keys)!r}"
        )
    for atom in model.get_atoms():
        if not all(math.isfinite(float(value)) for value in atom.coord):
            raise ConversionError(f"converted PDB has non-finite coordinates: {path}")
    chain_count = sum(1 for chain in model if any(True for _ in chain.get_atoms()))
    if chain_count != expected_chain_count:
        raise ConversionError(
            "non-empty chain count changed during conversion: "
            f"CIF={expected_chain_count}, PDB={chain_count}"
        )
    return len(residues), chain_count


def convert_one(
    model_input: ModelInput,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> ConversionResult:
    """Convert and validate one CIF without ever modifying the source file."""

    cif_path = model_input.cif_path.resolve(strict=False)
    output_pdb = Path(output_dir) / f"{model_input.structure_id}.pdb"
    source_digest = _sha256(cif_path)
    try:
        structure = MMCIFParser(
            QUIET=True, auth_chains=True, auth_residues=True
        ).get_structure(model_input.structure_id, str(cif_path))
    except Exception as exc:
        raise ConversionError(f"cannot parse AF3 mmCIF {cif_path}: {exc}") from exc
    models = list(structure.get_models())
    if not models:
        raise ConversionError(f"mmCIF contains no coordinate models: {cif_path}")
    selected_model = models[0]
    if len(models) > 1:
        LOGGER.warning(
            "%s contains %d coordinate models; selecting first model %r",
            model_input.structure_id,
            len(models),
            selected_model.id,
        )

    chain_mapping = _chain_mapping(selected_model)
    _validate_model_limits(selected_model, chain_mapping)
    mapping_rows = _make_mapping_rows(
        model_input.structure_id, selected_model, chain_mapping
    )
    residue_count_cif = len(mapping_rows)
    if residue_count_cif <= 0:
        raise ConversionError(f"mmCIF contains no protein residues: {cif_path}")

    mapping_required = any(source != target for source, target in chain_mapping.items())
    notes: list[str] = []
    if len(models) > 1:
        notes.append(f"selected_first_of_{len(models)}_models")
    if mapping_required:
        rendered = ",".join(
            f"{source}->{target}" for source, target in chain_mapping.items()
        )
        notes.append(f"chain_mapping={rendered}")

    expected_residue_keys = {
        (
            str(row["pdb_chain_id"]),
            int(row["pdb_residue_number"]),
            str(row["pdb_insertion_code"]),
        )
        for row in mapping_rows
    }
    expected_chain_count = sum(
        1 for chain in selected_model if any(True for _ in chain.get_atoms())
    )
    existed_before = output_pdb.exists()

    receipt = output_pdb.with_suffix(".pdb.provenance.json")
    signature = {"input_cif_sha256": source_digest, "converter_version": 2}
    if existed_before and not overwrite:
        verify_receipt(receipt, signature, [output_pdb])
        residue_count_pdb, chain_count = _validate_written_pdb(
            output_pdb, expected_residue_keys, expected_chain_count
        )
        status = "skipped_existing"
        notes.append("validated_existing_output")
    else:
        output_pdb.parent.mkdir(parents=True, exist_ok=True)
        model_copy = selected_model.copy()
        for chain in model_copy:
            chain.id = chain_mapping[str(chain.id)]
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output_pdb.name}.", suffix=".tmp", dir=output_pdb.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            io = PDBIO()
            io.set_structure(model_copy)
            io.save(str(temporary))
            residue_count_pdb, chain_count = _validate_written_pdb(
                temporary, expected_residue_keys, expected_chain_count
            )
            if _sha256(cif_path) != source_digest:
                raise ConversionError(
                    f"source CIF changed during conversion: {cif_path}"
                )
            temporary.replace(output_pdb)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        status = "overwritten" if existed_before else "converted"

    if _sha256(cif_path) != source_digest:
        raise ConversionError(f"source CIF changed during conversion: {cif_path}")

    write_receipt(receipt, signature, [output_pdb])
    return ConversionResult(
        manifest_row={
            "structure_id": model_input.structure_id,
            "af3_job_directory": str(model_input.job_directory),
            "input_cif": str(cif_path),
            "input_cif_sha256": source_digest,
            "output_pdb": str(output_pdb.resolve(strict=False)),
            "output_pdb_sha256": _sha256(output_pdb),
            "chain_count": chain_count,
            "residue_count_cif": residue_count_cif,
            "residue_count_pdb": residue_count_pdb,
            "conversion_status": status,
            "mapping_required": str(mapping_required).lower(),
            "notes": "; ".join(notes),
        },
        mapping_rows=tuple(mapping_rows),
    )


def _failure_row(
    model_input: ModelInput, output_dir: Path, exc: Exception
) -> dict[str, Any]:
    return {
        "structure_id": model_input.structure_id,
        "af3_job_directory": str(model_input.job_directory),
        "input_cif": str(model_input.cif_path),
        "input_cif_sha256": "",
        "output_pdb": str(output_dir / f"{model_input.structure_id}.pdb"),
        "output_pdb_sha256": "",
        "chain_count": "",
        "residue_count_cif": "",
        "residue_count_pdb": "",
        "conversion_status": "failed",
        "mapping_required": "",
        "notes": str(exc).replace("\t", " ").replace("\n", " "),
    }


def run_conversion(config: Mapping[str, Any]) -> dict[str, int]:
    """Run all configured conversions and atomically write audit tables."""

    output_dir = Path(config["paths"]["pdb_output_dir"])
    manifest_dir = Path(config["paths"]["pdb_manifest_dir"])
    inputs = discover_model_cifs(
        config["inputs"]["af3_output_dirs"],
        process_top_ranked_only=config["conversion"]["process_top_ranked_only"],
        fail_on_missing_model_cif=config["validation"]["fail_on_missing_model_cif"],
        fail_on_duplicate_structure_ids=config["validation"][
            "fail_on_duplicate_structure_ids"
        ],
    )
    LOGGER.info("discovered %d AF3 model CIF(s)", len(inputs))
    manifest_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for item in inputs:
        try:
            result = convert_one(
                item, output_dir, overwrite=config["conversion"]["overwrite"]
            )
        except Exception as exc:
            LOGGER.error("conversion failed for %s: %s", item.structure_id, exc)
            failures.append(item.structure_id)
            manifest_rows.append(_failure_row(item, output_dir, exc))
            continue
        manifest_rows.append(result.manifest_row)
        mapping_rows.extend(result.mapping_rows)
        LOGGER.info(
            "%s: %s", item.structure_id, result.manifest_row["conversion_status"]
        )

    atomic_write_text(
        manifest_dir / "pdb_conversion_manifest.tsv",
        render_tsv(MANIFEST_COLUMNS, manifest_rows),
    )
    atomic_write_text(
        manifest_dir / "pdb_residue_mapping.tsv",
        render_tsv(MAPPING_COLUMNS, mapping_rows),
    )
    summary = {
        "discovered": len(inputs),
        "converted": sum(
            row["conversion_status"] in {"converted", "overwritten"}
            for row in manifest_rows
        ),
        "skipped": sum(
            row["conversion_status"] == "skipped_existing" for row in manifest_rows
        ),
        "failed": len(failures),
    }
    LOGGER.info(
        "conversion summary: discovered=%d converted=%d skipped=%d failed=%d",
        summary["discovered"],
        summary["converted"],
        summary["skipped"],
        summary["failed"],
    )
    if failures and config["validation"]["fail_on_conversion_error"]:
        raise ConversionError(
            "conversion failed for structure IDs: " + ", ".join(failures)
        )
    return summary
