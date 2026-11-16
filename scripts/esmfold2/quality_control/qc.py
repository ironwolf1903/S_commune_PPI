"""Stage 03: allele-level distributions and shared-reference AF3 comparison."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common import file_sha, load_manifest, lock, read_tsv, save_json, write_tsv
from ..prediction.predict import retire_selection, run_root, sample_fingerprint, valid_sample
from ..structures import (confidence_metrics, matched_slice, read_structure,
                        superposed_rmsd)

META = ["protein_id", "allele", "hd_class", "source", "length"]
METRICS = ["ptm", "mean_plddt", "median_plddt", "fraction_below_low",
           "fraction_below_very_low", "mean_offdiagonal_pae", "seconds", "peak_gpu_gb",
           "ca_chain_breaks_over_4_5A", "nonadjacent_ca_pairs_under_3A"]
COLORS = {"AaHD1": "#0072B2", "AaHD2": "#CC79A7", "AbHD1": "#009E73", "AbHD2": "#D55E00"}


def compare_reference(target, esm_cif, submitted, af3_root):
    row = {"protein_id": target["protein_id"], "status": "skipped", "reason": ""}
    if not target["af3_reference"]:
        row["reason"] = "not_a_reference_control"
        return row
    original = submitted.get(target["protein_id"])
    if original is None or original.get("build_status") != "success":
        row["reason"] = "not_in_successful_af3_submission"
        return row
    try:
        job = original["af3_job_name"]
        if Path(job).name != job:
            raise ValueError("Unsafe AF3 job name")
        af3_cif = Path(af3_root) / job / f"{job}_model.cif"
        data = json.loads(Path(original["raw_json_path"]).read_text())
        sequences = data["sequences"]
        if len(sequences) != 1:
            raise ValueError("AF3 submission is not monomeric")
        submitted_sequence = sequences[0]["protein"]["sequence"]
        if original["sequence_sha256"] != __import__("hashlib").sha256(
            submitted_sequence.encode()
        ).hexdigest():
            raise ValueError("AF3 submitted sequence hash mismatch")
        af3_seq, af3_ca, af3_plddt = read_structure(af3_cif.read_text())
        if af3_seq != submitted_sequence:
            raise ValueError("AF3 structure does not match its submission")
        esm_seq, esm_ca, esm_plddt = read_structure(Path(esm_cif).read_text())
        if esm_seq != target["sequence"]:
            raise ValueError("ESMFold2 structure does not match its submission")
        match = matched_slice(esm_seq, af3_seq)
        row.update({
            "status": "compared", "matched_start": match.start + 1, "matched_end": match.stop,
            "matched_residues": len(af3_seq),
            "ca_rmsd_A": superposed_rmsd(esm_ca[match], af3_ca),
            "esm_mean_plddt_matched": float(esm_plddt[match].mean()),
            "af3_mean_plddt_matched": float(af3_plddt.mean()),
            "esm_cif_sha256": file_sha(esm_cif), "af3_cif_sha256": file_sha(af3_cif),
            "af3_cif": str(af3_cif),
        })
    except (OSError, KeyError, ValueError) as exc:
        row["reason"] = str(exc)
    return row


def natural_key(value):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def allele_plots(rows, directory, config):
    """One point per selected protein; references are distinct diamonds."""
    directory.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("mean_plddt", "Mean residue pLDDT", (0, 100)),
        ("ptm", "pTM", (0, 1)),
        ("fraction_below_low", f"Fraction pLDDT < {config['low_plddt']}", (0, 1)),
        ("mean_offdiagonal_pae", "Mean off-diagonal PAE (Å)", None),
        ("sample_plddt_sd", "Across-model SD of mean pLDDT", None),
        ("mean_sample_pair_ca_rmsd_A", "Mean pairwise model CA RMSD (Å)", None),
    ]
    for locus in ["Aa", "Ab"]:
        subset = [r for r in rows if r["allele"].startswith(locus)]
        alleles = sorted({r["allele"] for r in subset}, key=natural_key)
        width = config["alleles_per_page"]
        for offset in range(0, len(alleles), width):
            page = alleles[offset:offset + width]
            for metric, label, limits in metrics:
                fig, axes = plt.subplots(2, 1, figsize=(max(7, len(page) * .8), 7), squeeze=False)
                for hd, ax in zip(["HD1", "HD2"], axes.flat):
                    color = COLORS[locus + hd]
                    counts = []
                    for x, allele in enumerate(page):
                        selected = [r for r in subset if r["allele"] == allele and r["hd_class"] == locus + hd]
                        predicted = [r for r in selected if r["source"] == "predicted"]
                        values = [r[metric] for r in predicted if r[metric] is not None]
                        counts.append(f"{allele}\nn={len(predicted)}, ref={len(selected)-len(predicted)}")
                        if values:
                            bp = ax.boxplot([values], positions=[x], widths=.5, showfliers=False,
                                            patch_artist=True, manage_ticks=False)
                            bp["boxes"][0].set(facecolor=color, alpha=.25)
                        for source, marker in [("predicted", "o"), ("reference", "D")]:
                            points = sorted([r for r in selected if r["source"] == source and r[metric] is not None],
                                            key=lambda r: r["protein_id"])
                            jitter = np.linspace(-.18, .18, len(points)) if len(points) > 1 else [0] * len(points)
                            ax.scatter(x + np.asarray(jitter), [r[metric] for r in points],
                                       marker=marker, s=20 if source == "predicted" else 42,
                                       color=color, edgecolor="black", linewidth=.5,
                                       alpha=.7 if source == "predicted" else 1, zorder=3)
                    ax.set_title(locus + hd)
                    ax.set_xticks(range(len(page)), counts, fontsize=8)
                    ax.set_xlim(-.6, len(page) - .4)
                    ax.set_ylabel(label)
                    if limits:
                        ax.set_ylim(*limits)
                    ax.grid(axis="y", alpha=.2)
                fig.suptitle("Allele-level quality · circles: predicted; diamonds: references\n"
                             "One selected model per protein; boxes summarize predictions only", fontsize=11)
                fig.tight_layout()
                fig.savefig(directory / f"{locus}_{metric}_{offset // width + 1:02d}.png", dpi=config["dpi"])
                plt.close(fig)


def collect(manifest_path):
    manifest = load_manifest(manifest_path)
    config = manifest["config"]
    root = run_root(manifest)
    with lock(root / "locks/qc.lock"):
        # Preserve old figures, but never expose stale successful-run plots as
        # current after a later QC detects incomplete/corrupt predictions.
        plots = root / "qc/plots"
        if plots.exists():
            archive = root / "qc/previous_plots" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive.parent.mkdir(parents=True, exist_ok=True)
            plots.rename(archive)
        samples, proteins, status, comparisons, regions, residues = [], [], [], [], [], []
        af3 = config["qc"]["af3"]
        submitted = {}
        if af3["enabled"]:
            # A missing comparison source is an explicit error, never an empty
            # "successful" benchmark.
            records = read_tsv(af3["submission_manifest"])
            for row in records:
                if row["sequence_id"] in submitted:
                    raise ValueError("Duplicate AF3 manifest ID")
                submitted[row["sequence_id"]] = row
        for target in manifest["targets"]:
            directory = root / "predictions" / target["target_key"]
            available = []
            for seed in config["model"]["seeds"]:
                sample = directory / f"seed_{seed}"
                valid = valid_sample(sample, sample_fingerprint(manifest, target, seed))
                state = "success" if valid else "missing_or_invalid"
                if not valid and (sample / "status.json").exists():
                    state = json.loads((sample / "status.json").read_text()).get("state", state)
                    if state == "success":
                        state = "invalid_output"
                status.append({**target, "seed": seed, "state": state})
                if valid:
                    metric = json.loads((sample / "metrics.json").read_text())
                    available.append(metric)
                    samples.append({**target, **metric})
            if len(available) != len(config["model"]["seeds"]):
                retire_selection(root, target)
                continue
            best = sorted(available, key=lambda r: (-r["ptm"], -r["mean_plddt"], r["seed"]))[0]
            sample = directory / f"seed_{best['seed']}"
            with np.load(sample / "confidence.npz") as archive:
                plddt, pae = archive["plddt"], archive["pae"]
            coords = []
            for item in available:
                with np.load(directory / f"seed_{item['seed']}" / "confidence.npz") as archive:
                    coords.append(archive["ca"])
            rmsds = [superposed_rmsd(a, b) for a, b in combinations(coords, 2)]
            protein = {
                **target, **best, "models": len(available),
                "sample_plddt_sd": float(np.std([a["mean_plddt"] for a in available])),
                "sample_ptm_min": min(a["ptm"] for a in available),
                "sample_ptm_max": max(a["ptm"] for a in available),
                "mean_sample_pair_ca_rmsd_A": float(np.mean(rmsds)) if rmsds else None,
                "selected_cif": str(sample / "model.cif"),
            }
            proteins.append(protein)
            residues.extend({"protein_id": target["protein_id"], "position": i + 1,
                             "amino_acid": aa, "plddt": float(p)}
                            for i, (aa, p) in enumerate(zip(target["sequence"], plddt)))
            for region in manifest["regions"]:
                if region["protein_id"] == target["protein_id"]:
                    sl = slice(region["start"] - 1, region["end"])
                    regions.append({**region, **confidence_metrics(
                        plddt[sl], pae[sl, sl], config["qc"]["low_plddt"], config["qc"]["very_low_plddt"])})
            if af3["enabled"]:
                comparisons.append(compare_reference(target, sample / "model.cif", submitted, af3["output_directory"]))
        tables = root / "qc/tables"
        write_tsv(tables / "sample_status.tsv", status, META + ["seed", "state"])
        write_tsv(tables / "samples.tsv", samples, META + ["seed"] + METRICS)
        write_tsv(tables / "proteins.tsv", proteins, META + ["target_key", "seed", "models"] + METRICS + [
            "sample_plddt_sd", "sample_ptm_min", "sample_ptm_max", "mean_sample_pair_ca_rmsd_A", "selected_cif"])
        write_tsv(tables / "residue_confidence.tsv", residues, ["protein_id", "position", "amino_acid", "plddt"])
        write_tsv(tables / "regions.tsv", regions, ["protein_id", "region", "start", "end"] + METRICS)
        write_tsv(tables / "af3_shared_references.tsv", comparisons, [
            "protein_id", "status", "reason", "matched_start", "matched_end", "matched_residues",
            "ca_rmsd_A", "esm_mean_plddt_matched", "af3_mean_plddt_matched",
            "esm_cif_sha256", "af3_cif_sha256", "af3_cif"])
        grouped = defaultdict(list)
        for row in proteins:
            grouped[(row["allele"], row["hd_class"], row["source"])].append(row)
        summaries = []
        for (allele, hd_class, source), group in sorted(grouped.items()):
            row = {"allele": allele, "hd_class": hd_class, "source": source, "proteins": len(group)}
            for metric in ["mean_plddt", "ptm", "fraction_below_low", "mean_offdiagonal_pae"]:
                values = [g[metric] for g in group]
                row.update({f"{metric}_median": float(np.median(values)),
                            f"{metric}_q25": float(np.quantile(values, .25)),
                            f"{metric}_q75": float(np.quantile(values, .75))})
            summaries.append(row)
        fields = ["allele", "hd_class", "source", "proteins"] + [
            f"{m}_{s}" for m in ["mean_plddt", "ptm", "fraction_below_low", "mean_offdiagonal_pae"]
            for s in ["median", "q25", "q75"]]
        write_tsv(tables / "allele_summary.tsv", summaries, fields)
        allele_plots(proteins, root / "qc/plots/alleles", config["qc"])
        compared = [r for r in comparisons if r["status"] == "compared"]
        if compared:
            fig, ax = plt.subplots(figsize=(6, 5))
            for row in compared:
                ax.scatter(row["af3_mean_plddt_matched"], row["esm_mean_plddt_matched"],
                           color=COLORS[next(t["hd_class"] for t in manifest["targets"]
                                             if t["protein_id"] == row["protein_id"])],
                           edgecolor="black")
            ax.plot([0, 100], [0, 100], "--", color="gray")
            ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="AF3 mean pLDDT · matched residues",
                   ylabel="ESMFold2 mean pLDDT · matched residues",
                   title=f"Shared reference controls only (n={len(compared)})\nConfidence agreement is not experimental validation")
            fig.tight_layout()
            plot = root / "qc/plots/af3"
            plot.mkdir(parents=True, exist_ok=True)
            fig.savefig(plot / "shared_reference_confidence.png", dpi=config["qc"]["dpi"])
            plt.close(fig)
        save_json(root / "qc/summary.json", {
            "expected_proteins": len(manifest["targets"]), "complete_proteins": len(proteins),
            "expected_samples": len(status), "valid_samples": len(samples),
            "incomplete_proteins": len(manifest["targets"]) - len(proteins),
            "af3_references_compared": len(compared), "af3_enabled": af3["enabled"],
            "region_qc": "provided" if manifest["regions"] else "not_configured",
            "confidence_units": "pLDDT 0–100; pTM 0–1; PAE Angstrom",
            "ranking": "pTM, then mean pLDDT, then lowest seed",
            "interpretation": "QC reports, not automatic biological acceptance; CA checks are not all-atom validation.",
        })
        print(f"QC: {len(proteins)}/{len(manifest['targets'])} complete proteins; {len(compared)} AF3 controls")
        return len(proteins) == len(manifest["targets"])
