#!/usr/bin/env python3
"""Predict PeSTo interfaces and optionally plot aligned HD-family summaries."""

from __future__ import annotations
import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
from Bio.PDB import PDBIO

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    StructureAnnotationError,
    load_config,
    setup_logging,
    sha256,
    verify_receipt,
    write_receipt,
    write_rows,
    read_tsv,
)
from backend import CHANNELS, PestoPredictor, read_protein, code_fingerprint

LOGGER = logging.getLogger("pesto")


def prediction_rows(rows, probabilities):
    probabilities = np.asarray(probabilities)
    if (
        probabilities.shape != (len(rows), len(CHANNELS))
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise StructureAnnotationError(
            "PeSTo returned invalid probability dimensions or values"
        )
    return [
        dict(
            row,
            **{
                f"p_{label}": float(probabilities[i, j])
                for j, label in enumerate(CHANNELS)
            },
        )
        for i, row in enumerate(rows)
    ]


def write_native(structure, rows, native_dir, name):
    """Write upstream-style *_i0..4.pdb with probabilities (0..1) as B-factors."""
    native_dir = Path(native_dir)
    native_dir.mkdir(parents=True, exist_ok=True)
    output = []
    for channel, label in enumerate(CHANNELS):
        copied = structure.copy()
        for residue, row in zip(copied.get_residues(), rows):
            for atom in residue:
                atom.bfactor = row[f"p_{label}"]
        dest = native_dir / f"{name}_i{channel}.pdb"
        fd, tmp = tempfile.mkstemp(dir=native_dir, suffix=".pdb")
        os.close(fd)
        try:
            writer = PDBIO()
            writer.set_structure(copied)
            writer.save(tmp)
            Path(tmp).replace(dest)
        finally:
            Path(tmp).unlink(missing_ok=True)
        output.append(dest)
    return output


def prediction_output_paths(paths, name):
    table = Path(paths["table_dir"]) / "per_sequence" / f"{name}.pesto.tsv"
    receipt = (
        Path(paths["manifest_dir"])
        / "per_sequence"
        / f"{name}.provenance.json"
    )
    native_dir = Path(paths["native_dir"]) / "per_sequence" / name
    native = [native_dir / f"{name}_i{i}.pdb" for i in range(len(CHANNELS))]
    return table, receipt, native


def migrate_legacy_prediction(paths, name, signature, table, receipt, native):
    """Validate and relocate outputs from the former flat layout once."""

    legacy_table = Path(paths["table_dir"]) / f"{name}.pesto.tsv"
    legacy_receipt = Path(paths["manifest_dir"]) / f"{name}.provenance.json"
    legacy_native = [
        Path(paths["native_dir"]) / f"{name}_i{i}.pdb"
        for i in range(len(CHANNELS))
    ]
    old_outputs = [legacy_table, *legacy_native]
    if not legacy_receipt.exists() and not any(path.exists() for path in old_outputs):
        return False
    if any(path.exists() for path in [table, receipt, *native]):
        raise StructureAnnotationError(
            f"mixed legacy and organized PeSTo outputs for {name}"
        )
    verify_receipt(legacy_receipt, signature, old_outputs)
    for source, destination in zip(old_outputs, [table, *native]):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    write_receipt(receipt, signature, [table, *native])
    verify_receipt(receipt, signature, [table, *native])
    for source in [*old_outputs, legacy_receipt]:
        source.unlink()
    LOGGER.info("%s: migrated validated outputs to organized layout", name)
    return True


def run_predictions(config, *, plots_only=False, predictor_factory=PestoPredictor):
    pdbs = sorted(Path(config["inputs"]["pdb_dir"]).glob("*.pdb"))
    if not pdbs:
        raise StructureAnnotationError(
            "no standardized PDB files; run conversion first"
        )
    paths = config["paths"]
    settings = config["pesto"]
    fingerprints = code_fingerprint(settings)
    signature_base = dict(fingerprints, device=settings["device"], adapter_version=1)
    predictor = None
    all_rows = []
    manifest = []
    failures = []
    for pdb in pdbs:
        name = pdb.stem
        table, receipt, native = prediction_output_paths(paths, name)
        signature = dict(signature_base, input_pdb_sha256=sha256(pdb))
        try:
            migrate_legacy_prediction(
                paths, name, signature, table, receipt, native
            )
            if plots_only or (
                not settings["overwrite"]
                and (
                    table.exists()
                    or receipt.exists()
                    or any(p.exists() for p in native)
                )
            ):
                verify_receipt(receipt, signature, [table, *native])
                rows = read_tsv(table)
                status = "skipped_existing"
            else:
                structure, metadata, features = read_protein(pdb)
                if predictor is None:
                    predictor = predictor_factory(settings)
                rows = prediction_rows(metadata, predictor.predict(features))
                write_native(structure, rows, native[0].parent, name)
                write_rows(table, rows)
                if sha256(pdb) != signature["input_pdb_sha256"]:
                    raise StructureAnnotationError("PDB changed during prediction")
                write_receipt(receipt, signature, [table, *native])
                status = "predicted"
            all_rows.extend(rows)
            manifest.append(
                dict(
                    structure_id=name,
                    input_pdb=str(pdb),
                    table=str(table),
                    input_pdb_sha256=signature["input_pdb_sha256"],
                    status=status,
                    notes="",
                )
            )
            LOGGER.info("%s: %s residues=%d", name, status, len(rows))
        except Exception as exc:
            LOGGER.exception("prediction failed for %s", name)
            failures.append(name)
            manifest.append(
                dict(
                    structure_id=name,
                    input_pdb=str(pdb),
                    table=str(table),
                    input_pdb_sha256=signature["input_pdb_sha256"],
                    status="failed",
                    notes=str(exc).replace("\n", " ").replace("\t", " "),
                )
            )
    manifest_path = Path(paths["manifest_dir"]) / "all" / "pesto_manifest.tsv"
    write_rows(manifest_path, manifest)
    # Always replace the aggregate, including on partial/all failure, so old rows cannot survive.
    from common import atomic_write_text, render_tsv

    columns = (
        "structure_id",
        "chain_id",
        "residue_number",
        "insertion_code",
        "sequence_index",
        "amino_acid",
        "mean_atom_plddt",
        *(f"p_{c}" for c in CHANNELS),
    )
    atomic_write_text(
        Path(paths["table_dir"]) / "all" / "pesto_all_residues.tsv",
        render_tsv(columns, all_rows),
    )
    for legacy in (
        Path(paths["manifest_dir"]) / "pesto_manifest.tsv",
        Path(paths["table_dir"]) / "pesto_all_residues.tsv",
    ):
        legacy.unlink(missing_ok=True)
    LOGGER.info(
        "PeSTo complete: targets=%d success=%d failed=%d",
        len(pdbs),
        len(pdbs) - len(failures),
        len(failures),
    )
    if failures and config["validation"]["fail_on_prediction_error"]:
        raise StructureAnnotationError("PeSTo failed: " + ", ".join(failures))
    if config["plots"]["enabled"] and all_rows:
        from plotting import plot_groups

        plot_groups(all_rows, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Validate and reuse existing predictions; regenerate plots only",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config, "pesto")
        setup_logging(config)
        run_predictions(config, plots_only=args.plots_only)
    except Exception:
        LOGGER.exception("PeSTo stage failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
