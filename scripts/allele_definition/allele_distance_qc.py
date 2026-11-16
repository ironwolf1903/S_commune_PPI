"""Descriptive allele-centroid QC in the saved full-dimensional embedding space.

Predictions with an assigned allele only. References anchor allele names upstream,
but do not contribute vectors here. These plots are not independent validation.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.distance import cdist, pdist


def natural_key(value):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def load_coordinates(path):
    with Path(path).open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        dimensions = [f"coordinate_{i}" for i in range(1, len(fields))]
        if fields != ["protein_id", *dimensions] or not dimensions:
            raise ValueError(f"Expected protein_id and contiguous coordinate_1..N columns: {path}")
        result = {}
        for row in reader:
            key = row["protein_id"]
            if not key or key in result:
                raise ValueError(f"Blank/duplicate coordinate ID in {path}: {key}")
            value = np.array([float(row[column]) for column in dimensions])
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite embedding for {key}")
            result[key] = value
    return result, len(dimensions)


def distances(a, b, metric):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    if metric == "cosine" and (np.any(np.linalg.norm(a, axis=1) == 0) or
                              np.any(np.linalg.norm(b, axis=1) == 0)):
        raise ValueError("Cosine distance is undefined for zero vectors/centroids")
    values = np.maximum(cdist(a, b, metric=metric), 0)
    values[values < 1e-12] = 0
    if not np.isfinite(values).all():
        raise ValueError("Non-finite centroid distance")
    return values


def compute_class(rows, vectors, metric):
    """Own centroid excludes the focal protein. Other centroids use all members."""
    alleles = sorted({row["assigned_allele"] for row in rows}, key=natural_key)
    grouped = {a: sorted([r for r in rows if r["assigned_allele"] == a],
                         key=lambda r: r["original_protein_id"]) for a in alleles}
    arrays = {}
    for allele, group in grouped.items():
        missing = [r["original_protein_id"] for r in group if r["original_protein_id"] not in vectors]
        if missing:
            raise ValueError(f"Assigned proteins missing from saved coordinates: {missing[:5]}")
        arrays[allele] = np.stack([vectors[r["original_protein_id"]] for r in group])
    centroids = {a: arrays[a].mean(axis=0) for a in alleles}
    comparisons, pairs, summary = [], [], []
    for i, allele in enumerate(alleles):
        group, array = grouped[allele], arrays[allele]
        own, nearest = [], []
        for j, row in enumerate(group):
            base = {"protein_id": row["original_protein_id"], "sample": row["sample"],
                    "instance": row["instance"], "allele": allele, "hd_type": row["hd_type"],
                    "sublocus": row["inferred_sublocus"], "metric": metric}
            if len(array) > 1:
                centroid = (array.sum(axis=0) - array[j]) / (len(array) - 1)
                value = float(distances(array[j], centroid, metric)[0, 0])
                own.append(value)
                comparisons.append({**base, "centroid_allele": allele, "comparison": "own_leave_one_out",
                                    "centroid_members": len(array) - 1, "distance": value})
            else:
                comparisons.append({**base, "centroid_allele": allele, "comparison": "own_singleton_undefined",
                                    "centroid_members": 0, "distance": ""})
            other_values = []
            for other in alleles:
                if other == allele:
                    continue
                value = float(distances(array[j], centroids[other], metric)[0, 0])
                other_values.append((value, other))
                comparisons.append({**base, "centroid_allele": other, "comparison": "other_allele",
                                    "centroid_members": len(arrays[other]), "distance": value})
            if other_values:
                value, other = min(other_values)
                nearest.append(value)
                comparisons.append({**base, "centroid_allele": other, "comparison": "nearest_other_allele",
                                    "centroid_members": len(arrays[other]), "distance": value})
        for other in alleles[i + 1:]:
            pairs.append({"allele_a": allele, "allele_b": other,
                          "distance": float(distances(centroids[allele], centroids[other], metric)[0, 0]),
                          "proteins_a": len(array), "proteins_b": len(arrays[other]), "metric": metric})
        within = pdist(array, metric=metric) if len(array) > 1 else np.array([])
        if not np.isfinite(within).all():
            raise ValueError("Non-finite within-allele pairwise distance")
        summary.append({
            "allele": allele, "proteins": len(group), "strains": len({r["sample"] for r in group}),
            "within_distinct_pairs": len(within),
            "within_pair_mean": float(np.maximum(within, 0).mean()) if len(within) else "",
            "own_centroid_loo_median": float(np.median(own)) if own else "",
            "nearest_other_centroid_median": float(np.median(nearest)) if nearest else "",
            "metric": metric,
        })
    return comparisons, pairs, summary, centroids


def write_tsv(path, rows, columns):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_class(comparisons, pairs, summary, stem, metric, output, formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    alleles = [r["allele"] for r in summary]
    labels = [f"{r['allele']}  (n={r['proteins']}, strains={r['strains']})" for r in summary]
    fig, ax = plt.subplots(figsize=(10, max(4.5, .65 * len(alleles) + 2)))
    styles = [("own_leave_one_out", -.16, "#0072B2"), ("nearest_other_allele", .16, "#D55E00")]
    for index, allele in enumerate(alleles):
        for kind, offset, color in styles:
            values = [r["distance"] for r in comparisons
                      if r["allele"] == allele and r["comparison"] == kind]
            if not values:
                ax.text(.01, index + offset, "not estimable", transform=ax.get_yaxis_transform(),
                        fontsize=8, color=color, va="center")
                continue
            box = ax.boxplot([values], positions=[index + offset], widths=.22,
                             orientation="horizontal", showfliers=False, patch_artist=True, manage_ticks=False)
            box["boxes"][0].set(facecolor=color, alpha=.22)
            jitter = np.linspace(-.055, .055, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(values, index + offset + jitter, s=13, color=color, edgecolor="black",
                       linewidth=.3, alpha=.65, zorder=3)
    ax.set_yticks(range(len(alleles)), labels)
    ax.set(xlabel=f"{metric.capitalize()} distance · full saved embedding space",
           title=f"{stem}: within-allele cohesion and nearest other allele",
           ylim=(-.6, max(len(alleles) - .4, .6)))
    if not alleles:
        ax.text(.5, .5, "No assigned proteins of this HD type", transform=ax.transAxes, ha="center")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color=s[2], label=label)
                       for s, label in zip(styles, ["Own allele centroid (leave-one-protein-out)",
                                                   "Nearest other allele centroid"])],
               loc="upper center", bbox_to_anchor=(.5, .99), fontsize=8, ncol=2)
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=.2)
    fig.text(.5, .01, "Each dot is one assigned predicted protein. Centroids exclude references.\n"
             "Descriptive QC of cluster-derived alleles, not independent validation.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, .89))
    for extension in formats:
        fig.savefig(output / f"{stem}_allele_distances.{extension}", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, max(4, .45 * len(alleles) + 2)))
    for index, allele in enumerate(alleles):
        others = sorted([(r["distance"], r["allele_b"] if r["allele_a"] == allele else r["allele_a"])
                         for r in pairs if allele in (r["allele_a"], r["allele_b"])])
        if others:
            values = [r[0] for r in others]
            ax.hlines(index, min(values), max(values), color="#94A3B8", linewidth=1.5)
            ax.scatter(values, np.full(len(values), index), color="#64748B", edgecolor="black", s=25)
            ax.scatter(values[0], index, color="#D55E00", marker="D", edgecolor="black", s=35, zorder=4)
            ax.annotate(f"nearest: {others[0][1]}", (values[0], index),
                        xytext=(4, 5), textcoords="offset points", fontsize=7)
    ax.set_yticks(range(len(alleles)), alleles)
    ax.set(xlabel=f"{metric.capitalize()} distance between allele centroids",
           title=f"{stem}: distances to all other same-HD allele centroids",
           ylim=(-.6, max(len(alleles) - .4, .6)))
    if len(alleles) < 2:
        ax.text(.5, .5, "Fewer than two alleles: no between-allele comparison",
                transform=ax.transAxes, ha="center")
    ax.grid(axis="x", alpha=.2)
    ax.set_xlim(left=0)
    fig.text(.5, .01, "Each dot represents another allele centroid; orange diamond marks the nearest.\n"
             "Zero distance is possible when different allele patterns share the same HD component.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    for extension in formats:
        fig.savefig(output / f"{stem}_centroid_distances.{extension}", dpi=300)
    plt.close(fig)


def write_distance_qc(assignments, config, output):
    tables = output / 'tables' / 'distances'
    plots = output / 'plots' / 'distances'
    provenance_dir = output / 'provenance'
    for directory in (tables, plots, provenance_dir):
        directory.mkdir(parents=True, exist_ok=True)
    dq = config["distance_qc"]
    all_comparisons, all_pairs, all_summary, centroid_rows, provenance = [], [], [], [], []
    for locus in config["inputs"]["subloci"]:
        for hd in ("HD1", "HD2"):
            cls = locus.removeprefix("mat_") + " " + hd
            path = Path(dq["coordinates"][cls])
            vectors, dimensions = load_coordinates(path)
            rows = [r for r in assignments if r["assigned_allele"]
                    and r["inferred_sublocus"] == locus and r["hd_type"] == hd]
            comparisons, pairs, summary, centroids = compute_class(rows, vectors, dq["metric"])
            all_comparisons.extend(comparisons)
            all_pairs.extend({**r, "sublocus": locus, "hd_type": hd} for r in pairs)
            all_summary.extend({**r, "sublocus": locus, "hd_type": hd} for r in summary)
            centroid_rows.extend({"sublocus": locus, "hd_type": hd, "allele": allele,
                                  "coordinates_json": json.dumps(vector.tolist())}
                                 for allele, vector in centroids.items())
            provenance.append({"class": cls, "coordinates": str(path),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "dimensions": dimensions, "assigned_proteins": len(rows)})
            plot_class(comparisons, pairs, summary, f"{locus.replace('_', '')}_{hd}",
                       dq["metric"], plots, config["output"]["plot_formats"])
    write_tsv(tables / "allele_distance_proteins.tsv", all_comparisons, [
        "protein_id", "sample", "instance", "sublocus", "hd_type", "allele",
        "centroid_allele", "comparison", "centroid_members", "distance", "metric"])
    write_tsv(tables / "allele_centroid_distances.tsv", all_pairs, [
        "sublocus", "hd_type", "allele_a", "allele_b", "proteins_a", "proteins_b", "distance", "metric"])
    write_tsv(tables / "allele_distance_summary.tsv", all_summary, [
        "sublocus", "hd_type", "allele", "proteins", "strains", "within_distinct_pairs",
        "within_pair_mean", "own_centroid_loo_median", "nearest_other_centroid_median", "metric"])
    write_tsv(tables / "allele_centroids.tsv", centroid_rows,
              ["sublocus", "hd_type", "allele", "coordinates_json"])
    (provenance_dir / "allele_distance_provenance.json").write_text(json.dumps({
        "inputs": provenance, "metric": dq["metric"], "members": "assigned predictions only",
        "own_centroid": "leave-one-protein-out", "other_centroid": "all assigned proteins of that allele/HD",
        "caveat": "Protein-weighted descriptive QC; not independent validation or independent strain replicates.",
    }, indent=2) + "\n")
