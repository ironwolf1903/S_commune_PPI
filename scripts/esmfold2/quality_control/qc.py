"""Stage 03: per-run folding confidence, completeness and allele distributions."""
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

from ..common import (load_manifest, lock, save_json, write_tsv,
                      target_directory, model_rank)
from ..prediction.predict import retire_selection, run_root, sample_fingerprint, valid_sample
from ..structures import confidence_metrics, superposed_rmsd

META = ["protein_id", "allele", "hd_class", "source", "length", "member_count",
        "reference_count", "predicted_count", "cluster_label", "hd_gene"]
METRICS = ["ptm", "mean_plddt", "median_plddt", "fraction_below_low",
           "fraction_below_very_low", "mean_offdiagonal_pae", "seconds", "peak_gpu_gb",
           "ca_chain_breaks_over_4_5A", "nonadjacent_ca_pairs_under_3A"]
COLORS = {"AaHD1": "#0072B2", "AaHD2": "#CC79A7", "AbHD1": "#009E73", "AbHD2": "#D55E00"}


from ..af3_comparison.reference import compare_reference  # historical public import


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
                fig.suptitle("Allele-level quality · circles: predicted; diamonds: reference-containing groups\n"
                             "n = distinct folded variants after allele/cluster deduplication; boxes: prediction-only groups", fontsize=10)
                fig.tight_layout()
                fig.savefig(directory / f"{locus}_{metric}_{offset // width + 1:02d}.png", dpi=config["dpi"])
                plt.close(fig)


def collect(manifest_path):
    manifest = load_manifest(manifest_path, verify_code=False)
    config = manifest["config"]
    if config.get("run", {}).get("mode") == "multimer":
        from .multimer import collect_complexes
        labels = Path(manifest_path).parent / "pairs.tsv"
        if labels.is_file() or manifest.get("panel_variants"):
            from .contacts import apply_pair_labels
            apply_pair_labels(manifest, labels)
        complete = collect_complexes(manifest)
        if manifest.get("panel_variants"):
            from .contacts import analyze
            analyze(manifest)
        return complete
    root = run_root(manifest)
    with lock(root / "locks/qc.lock"):
        # Preserve old figures, but never expose stale successful-run plots as
        # current after a later QC detects incomplete/corrupt predictions.
        plots = root / "qc/plots"
        if plots.exists():
            archive = root / "qc/previous_plots" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive.parent.mkdir(parents=True, exist_ok=True)
            plots.rename(archive)
        samples, proteins, status, regions, residues = [], [], [], [], []
        for target in manifest["targets"]:
            directory = target_directory(root, target)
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
            best = sorted(available, key=model_rank)[0]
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
            if target.get("relative_directory"):
                plot_target_quality(directory, target, plddt, pae, best, config["qc"])
            residues.extend({"protein_id": target["protein_id"], "position": i + 1,
                             "amino_acid": aa, "plddt": float(p)}
                            for i, (aa, p) in enumerate(zip(target["sequence"], plddt)))
            for region in manifest["regions"]:
                if region["protein_id"] == target["protein_id"]:
                    sl = slice(region["start"] - 1, region["end"])
                    regions.append({**region, **confidence_metrics(
                        plddt[sl], pae[sl, sl], config["qc"]["low_plddt"], config["qc"]["very_low_plddt"])})
        tables = root / "qc/tables"
        write_tsv(tables / "sample_status.tsv", status, META + ["seed", "state"])
        write_tsv(tables / "samples.tsv", samples, META + ["seed"] + METRICS)
        write_tsv(tables / "proteins.tsv", proteins, META + ["target_key", "seed", "models"] + METRICS + [
            "sample_plddt_sd", "sample_ptm_min", "sample_ptm_max", "mean_sample_pair_ca_rmsd_A", "selected_cif"])
        write_tsv(tables / "residue_confidence.tsv", residues, ["protein_id", "position", "amino_acid", "plddt"])
        write_tsv(tables / "regions.tsv", regions, ["protein_id", "region", "start", "end"] + METRICS)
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
        save_json(root / "qc/summary.json", {
            "expected_proteins": len(manifest["targets"]), "complete_proteins": len(proteins),
            "expected_samples": len(status), "valid_samples": len(samples),
            "incomplete_proteins": len(manifest["targets"]) - len(proteins),
            "region_qc": "provided" if manifest["regions"] else "not_configured",
            "confidence_units": "pLDDT 0–100; pTM 0–1; PAE Angstrom",
            "ranking": "pTM, then mean pLDDT, then lowest seed",
            "interpretation": "QC reports, not automatic biological acceptance; CA checks are not all-atom validation.",
        })
        print(f"QC: {len(proteins)}/{len(manifest['targets'])} complete proteins")
        return len(proteins) == len(manifest["targets"])


def plot_target_quality(directory, target, plddt, pae, metrics, settings):
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ax.plot(np.arange(1, len(plddt) + 1), plddt, color="#0072B2", lw=1)
    ax.axhline(settings["low_plddt"], color="gray", ls="--", lw=.8)
    ax.set(xlabel="Full-length residue position", ylabel="pLDDT", ylim=(0, 100))
    img = matrix.imshow(pae, cmap="viridis_r", origin="lower", aspect="equal")
    matrix.set(xlabel="Residue index", ylabel="Residue index")
    fig.colorbar(img, ax=matrix, label="PAE (Å)")
    fig.suptitle(f"{target['allele']} · {target.get('hd_gene', target['hd_class'])} · "
                 f"pTM={metrics['ptm']:.3f}\nn=1 model; n={len(plddt)} residues; "
                 f"n={target.get('member_count', 1)} represented records")
    path = directory / "plots/quality.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=settings["dpi"])
    plt.close(fig)
