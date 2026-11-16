#!/usr/bin/env python3
"""Review AF3 confidence and sample ranking before downstream annotation."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import MMCIFParser

AF3_DIR = Path(__file__).resolve().parents[1]
if str(AF3_DIR) not in sys.path:
    sys.path.insert(0, str(AF3_DIR))

from af3_models import discover_model_cifs  # noqa: E402
from af3_workflow_common import (  # noqa: E402
    AF3WorkflowError,
    atomic_write_text,
    load_yaml,
    logging_level,
    render_tsv,
    require_mapping,
    resolve_path,
    validate_exact_keys,
)

StructureAnnotationError = AF3WorkflowError

LOGGER = logging.getLogger("af3_qc")


def load_config(config_path):
    path, root = load_yaml(config_path)
    validate_exact_keys(
        root,
        {"stage", "inputs", "paths", "qc", "plots", "logging"},
        "configuration",
    )
    if root["stage"] != "qc":
        raise AF3WorkflowError(f"expected stage 'qc', got {root['stage']!r}")
    expected = {
        "inputs": {"af3_output_dirs"},
        "paths": {"table_dir", "plot_dir"},
        "qc": {"low_plddt", "very_low_plddt", "pae_vmax"},
        "plots": {"formats", "dpi"},
        "logging": {"level", "log_file"},
    }
    config = {"stage": "qc"}
    for section_name, keys in expected.items():
        section = require_mapping(root[section_name], section_name)
        validate_exact_keys(section, keys, section_name)
        config[section_name] = dict(section)
    roots = config["inputs"]["af3_output_dirs"]
    if not isinstance(roots, list) or not roots or any(
        not isinstance(value, str) or not value.strip() for value in roots
    ):
        raise AF3WorkflowError("inputs.af3_output_dirs must be a nonempty path list")
    config["inputs"]["af3_output_dirs"] = [
        resolve_path(value, "inputs.af3_output_dirs", path.parent) for value in roots
    ]
    for key in expected["paths"]:
        config["paths"][key] = resolve_path(
            config["paths"][key], f"paths.{key}", path.parent
        )
    config["logging"]["log_file"] = resolve_path(
        config["logging"]["log_file"], "logging.log_file", path.parent
    )
    config["logging"]["level"] = logging_level(config["logging"]["level"])
    qc = config["qc"]
    if not all(type(qc[key]) in {int, float} for key in qc):
        raise AF3WorkflowError("QC thresholds must be numeric")
    if not 0 <= qc["very_low_plddt"] < qc["low_plddt"] <= 100:
        raise AF3WorkflowError("invalid pLDDT thresholds")
    if qc["pae_vmax"] <= 0:
        raise AF3WorkflowError("qc.pae_vmax must be positive")
    plots = config["plots"]
    if (
        not isinstance(plots["formats"], list)
        or not plots["formats"]
        or not set(plots["formats"]) <= {"png", "pdf", "svg"}
        or type(plots["dpi"]) is not int
        or plots["dpi"] <= 0
    ):
        raise AF3WorkflowError("invalid plot formats or DPI")
    config["_config_path"] = str(path)
    return config


def setup_logging(config):
    log_path = Path(config["logging"]["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=config["logging"]["level"],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
        force=True,
    )
    LOGGER.info("stage=qc config=%s", config["_config_path"])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_rows(path, rows):
    if not rows:
        raise AF3WorkflowError(f"refusing empty table: {path}")
    atomic_write_text(path, render_tsv(tuple(rows[0]), rows))


def save_figure(fig, stem, config):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in config["plots"]["formats"]:
        destination = Path(f"{stem}.{extension}")
        descriptor, temporary_name = tempfile.mkstemp(
            dir=stem.parent, suffix=f".{extension}"
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            fig.savefig(temporary, dpi=config["plots"]["dpi"], bbox_inches="tight")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def read_prediction(item, thresholds):
    """Validate protein-monomer confidence dimensions and collect all rankings."""
    job, name = item.job_directory, item.structure_id
    with (job / f"{name}_ranking_scores.csv").open() as handle:
        rankings = list(csv.DictReader(handle))
    if not rankings:
        raise StructureAnnotationError(f"no ranking scores: {name}")
    seen = set()
    for row in rankings:
        pair = (int(row["seed"]), int(row["sample"]))
        if pair in seen or not np.isfinite(float(row["ranking_score"])):
            raise StructureAnnotationError(f"invalid or duplicate ranking: {name}")
        seen.add(pair)
    best = max(rankings, key=lambda r: float(r["ranking_score"]))
    summary = json.loads((job / f"{name}_summary_confidences.json").read_text())
    confidence = json.loads((job / f"{name}_confidences.json").read_text())
    model = MMCIFParser(QUIET=True).get_structure(name, item.cif_path)[0]
    residues = list(model.get_residues())
    if len(list(model.get_chains())) != 1 or any(r.id[0] != " " for r in residues):
        raise StructureAnnotationError(f"QC expects a protein monomer: {name}")
    plddt = np.array([np.mean([a.bfactor for a in r]) for r in residues])
    pae = np.asarray(confidence["pae"], dtype=float)
    if (
        pae.shape != (len(residues), len(residues))
        or not np.isfinite(pae).all()
        or np.any(pae < 0)
    ):
        raise StructureAnnotationError(
            f"PAE/residue dimensions or values invalid: {name}"
        )
    if not np.isfinite(plddt).all() or np.any((plddt < 0) | (plddt > 100)):
        raise StructureAnnotationError(f"invalid pLDDT: {name}")
    if abs(float(summary["ranking_score"]) - float(best["ranking_score"])) > 0.011:
        raise StructureAnnotationError(
            f"root confidence does not match winning rank: {name}"
        )
    # AF3 occasionally changes only the model-group timestamp when exporting the winner.
    winner_dir = job / f"seed-{best['seed']}_sample-{best['sample']}"
    files = list(winner_dir.glob("*_model.cif"))
    if len(files) != 1:
        raise StructureAnnotationError(f"missing/ambiguous winning CIF: {name}")

    def content(path):
        return [
            line
            for line in path.read_text().splitlines()
            if not line.startswith("_ma_model_list.model_group_name")
        ]

    if content(item.cif_path) != content(files[0]):
        raise StructureAnnotationError(f"root model differs from ranked winner: {name}")
    scores = sorted([float(r["ranking_score"]) for r in rankings], reverse=True)
    offdiag = pae[~np.eye(len(residues), dtype=bool)]
    result = dict(
        structure_id=name,
        residue_count=len(residues),
        seed=int(best["seed"]),
        sample=int(best["sample"]),
        ranking_score=scores[0],
        ranking_margin=scores[0] - scores[1] if len(scores) > 1 else "",
        ptm=summary["ptm"],
        iptm=summary.get("iptm"),
        fraction_disordered=summary["fraction_disordered"],
        has_clash=summary["has_clash"],
        mean_residue_plddt=float(plddt.mean()),
        fraction_below_low=float(np.mean(plddt < thresholds["low_plddt"])),
        fraction_below_very_low=float(np.mean(plddt < thresholds["very_low_plddt"])),
        mean_offdiagonal_pae=float(offdiag.mean()) if len(offdiag) else 0,
        cif_sha256=sha256(item.cif_path),
    )
    sample_rows = []
    for row in rankings:
        directory = job / f"seed-{row['seed']}_sample-{row['sample']}"
        summaries = list(directory.glob("*_summary_confidences.json"))
        if len(summaries) != 1:
            raise StructureAnnotationError(f"missing sample summary: {directory}")
        sample = json.loads(summaries[0].read_text())
        sample_rows.append(
            dict(
                structure_id=name,
                seed=int(row["seed"]),
                sample=int(row["sample"]),
                ranking_score=float(row["ranking_score"]),
                selected=row is best,
                ptm=sample["ptm"],
                fraction_disordered=sample["fraction_disordered"],
                has_clash=sample["has_clash"],
            )
        )
    residue_rows = [
        dict(
            structure_id=name,
            chain_id=r.parent.id,
            residue_number=r.id[1],
            insertion_code=r.id[2].strip(),
            sequence_index=i + 1,
            mean_atom_plddt=float(plddt[i]),
        )
        for i, r in enumerate(residues)
    ]
    return result, sample_rows, residue_rows, plddt, pae


def run_qc(config):
    inputs = discover_model_cifs(config["inputs"]["af3_output_dirs"])
    results, samples, residue_rows = [], [], []
    plot_dir, table_dir = (
        Path(config["paths"]["plot_dir"]),
        Path(config["paths"]["table_dir"]),
    )
    for item in inputs:
        row, ranks, residues, plddt, pae = read_prediction(item, config["qc"])
        results.append(row)
        samples.extend(ranks)
        residue_rows.extend(residues)
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(9, 9),
            gridspec_kw={"height_ratios": [1, 3]},
            layout="constrained",
        )
        x = np.arange(1, len(plddt) + 1)
        axes[0].plot(x, plddt, lw=1)
        for cutoff in (config["qc"]["low_plddt"], config["qc"]["very_low_plddt"]):
            axes[0].axhline(cutoff, color="gray", ls="--", lw=0.7)
        axes[0].set(
            xlim=(0.5, len(x) + 0.5),
            ylim=(0, 100),
            ylabel="Mean atom pLDDT",
            xlabel="Modeled residue index",
        )
        im = axes[1].imshow(
            pae,
            vmin=0,
            vmax=config["qc"]["pae_vmax"],
            cmap="viridis_r",
            extent=(0.5, len(x) + 0.5, len(x) + 0.5, 0.5),
        )
        axes[1].set(
            xlabel="Scored residue index",
            ylabel="Alignment residue index",
            title="Predicted aligned error",
        )
        fig.colorbar(im, ax=axes[1], label="PAE (Å)")
        fig.suptitle(
            f"{item.structure_id}\nseed {row['seed']}, sample {row['sample']}; pTM {row['ptm']}",
            fontsize=9,
        )
        save_figure(fig, plot_dir / "per_protein" / item.structure_id, config)
        plt.close(fig)
        LOGGER.info(
            "%s residues=%d sample=%s mean_pLDDT=%.1f",
            item.structure_id,
            len(x),
            row["sample"],
            row["mean_residue_plddt"],
        )
    write_rows(table_dir / "models.tsv", results)
    write_rows(table_dir / "samples.tsv", samples)
    write_rows(table_dir / "residue_confidence.tsv", residue_rows)
    labels = [r["structure_id"] for r in results]
    y = np.arange(len(results))
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, max(6, len(results) * 0.28)),
        sharey=True,
        layout="constrained",
    )
    axes[0].barh(y, [r["mean_residue_plddt"] for r in results])
    axes[0].set_xlim(0, 100)
    axes[0].set_yticks(y, labels, fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean residue pLDDT")
    axes[1].barh(y, [r["fraction_below_low"] for r in results], color="#e7a43b")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel(f"Fraction pLDDT < {config['qc']['low_plddt']:g}")
    axes[2].barh(y, [r["ptm"] for r in results], color="#548c75")
    axes[2].set(xlim=(0, 1), xlabel="pTM")
    axes[3].barh(y, [r["mean_offdiagonal_pae"] for r in results], color="#826ba9")
    axes[3].set_xlabel("Mean off-diagonal PAE (Å)")
    fig.suptitle("Selected AF3 models: confidence overview")
    save_figure(fig, plot_dir / "confidence_overview", config)
    plt.close(fig)
    fig, axes = plt.subplots(
        1, 2, figsize=(17, max(6, len(results) * 0.28)), layout="constrained"
    )
    for i, row in enumerate(results):
        ranks = [r for r in samples if r["structure_id"] == row["structure_id"]]
        axes[0].scatter(
            [r["ranking_score"] for r in ranks],
            [i] * len(ranks),
            c=["#cc4c02" if r["selected"] else "#aaa" for r in ranks],
            s=25,
        )
    axes[0].set_yticks(y, labels, fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Ranking score (orange = selected; compare within target)")
    for row in results:
        axes[1].scatter(
            row["fraction_disordered"],
            row["ptm"],
            marker="x" if row["has_clash"] else "o",
        )
        axes[1].annotate(
            row["structure_id"].split("_ref")[0].split("_cand")[0],
            (row["fraction_disordered"], row["ptm"]),
            fontsize=6,
        )
    axes[1].set(
        xlabel="Predicted disordered fraction",
        ylabel="pTM",
        title="Ranking components (× indicates clash)",
    )
    save_figure(fig, plot_dir / "sample_ranking", config)
    plt.close(fig)
    LOGGER.info(
        "QC complete: %d targets, %d samples; no automatic exclusion",
        len(results),
        len(samples),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        setup_logging(config)
        run_qc(config)
    except Exception:
        LOGGER.exception("QC failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
