"""Static exploratory plots; biological/sample units and denominators are explicit."""
from textwrap import shorten

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..common import target_directory

COLORS = {"AaHD1": "#0072B2", "AaHD2": "#CC79A7", "AbHD1": "#009E73", "AbHD2": "#D55E00"}


def save(fig, path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=settings["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_protein(root, target, features, values, dictionary, plddt, regions, settings):
    n, length = len(features), target["length"]
    if not n:
        return
    fig, (ax, confidence) = plt.subplots(2, 1, figsize=(13, max(5, n * .42 + 2)),
                                        sharex=True, gridspec_kw={"height_ratios": [max(3, n * .45), 1]})
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="magma",
                      extent=[.5, length + .5, n - .5, -.5])
    ax.set_yticks(range(n), [f"F{i}: {shorten(str(dictionary[i]['summary']), width=65, placeholder='…')}"
                            for i in features], fontsize=8)
    ax.set_title(f"{target['allele']} · {target['hd_class']} · {target['source']}\n"
                 f"n=1 protein variant; n={target.get('member_count', 1)} represented records; "
                 f"n={length} residues; top {n} features")
    fig.colorbar(image, ax=ax, label="Activation / UniRef90 maximum × IDF", pad=.01)
    for row in regions:
        if row["protein_id"] == target["protein_id"]:
            for panel in (ax, confidence):
                panel.axvspan(int(row["start"]) - .5, int(row["end"]) + .5,
                              color="#56B4E9", alpha=.15)
            confidence.text((int(row["start"]) + int(row["end"])) / 2, 103,
                            row["region"], ha="center", va="bottom", fontsize=8)
    if plddt is None:
        confidence.text(.5, .5, "No selected structure available", transform=confidence.transAxes, ha="center")
    else:
        confidence.plot(np.arange(1, length + 1), plddt, color=COLORS[target["hd_class"]], lw=1.3)
    confidence.set(xlabel="Full-length sequence position (1-based)", ylabel="pLDDT", ylim=(0, 115))
    confidence.grid(alpha=.2)
    fig.text(.5, -.02, target["protein_id"] + "\nSAE features are exploratory, not confirmed functional annotations.",
             ha="center", fontsize=7, wrap=True)
    fig.tight_layout()
    path = (target_directory(root.parent, target) / "plots/quality_and_sae.png"
            if target.get("relative_directory") else root / "plots/proteins" / f"{target['target_key']}.png")
    save(fig, path, settings)


def plot_catalogue(root, records, dictionary, categories, pairs, overlap, total_residues, settings):
    proteins = len(records)
    if not proteins:
        return
    size = f"n={proteins} proteins; n={total_residues:,} residue instances"
    peaks = np.stack([r["peaks"] for r in records])
    prevalence = np.count_nonzero(np.stack([r["counts"] for r in records]), axis=0)
    selected = sorted(np.flatnonzero(prevalence),
                      key=lambda i: (-int(prevalence[i]), -float(peaks[:, i].max()), int(i)))[:settings["top_features"]]
    labels = [f"F{i}: {shorten(str(dictionary[i]['summary']), width=53, placeholder='…')}" for i in selected]
    # Every point is one protein, including zeros (absence), not one fold seed.
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(selected) * .48)), sharey=True)
    for y, i in enumerate(selected):
        for hd, color in COLORS.items():
            subset = [j for j, record in enumerate(records) if record["target"]["hd_class"] == hd]
            if not subset:
                continue
            jitter = np.linspace(-.15, .15, len(subset)) if len(subset) > 1 else [0]
            for ax, values in [(axes[0], peaks[subset, i]),
                               (axes[1], [records[j]["counts"][i] / records[j]["target"]["length"] for j in subset])]:
                ax.scatter(values, y + np.asarray(jitter), s=24, color=color, edgecolors="black", linewidths=.35,
                           alpha=.8, label=f"{hd} (n={len(subset)} proteins)" if y == 0 else None)
    axes[0].set_yticks(range(len(selected)), labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Peak normalized activation per protein (zeros included)")
    axes[1].set(xlabel="Fraction of protein residues with raw activation > 0", xlim=(-.02, 1.02))
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle(f"Feature activation strength and sequence coverage\n{size}; n={proteins * len(selected)} points per panel")
    fig.tight_layout()
    save(fig, root / "plots/feature_activation_distributions.png", settings)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = sorted(overlap)
    ax.bar(x, [overlap[i] for i in x], color="#0072B2", edgecolor="black", linewidth=.6)
    ax.set(xlabel="Distinct feature-description categories active at a residue",
           ylabel="Residue instances", xticks=x,
           title=f"Overlapping annotation categories · {size}\n"
                 f"Top {settings['top_features']} features per protein; raw activation > 0")
    ax.grid(axis="y", alpha=.2)
    save(fig, root / "plots/overlapping_category_counts.png", settings)

    names = sorted(categories)
    if names:
        matrix = np.array([[pairs[a, b] / (categories[a] + categories[b] - pairs[a, b])
                            for b in names] for a in names])
        fig, ax = plt.subplots(figsize=(max(8, len(names) * .8), max(6, len(names) * .65)))
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                ax.text(j, i, f"{matrix[i, j]:.2f}\n(n={pairs[a, b]:,})", ha="center", va="center",
                        fontsize=7, color="white" if matrix[i, j] > .55 else "black")
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(f"Category overlap at the same residue · {size}\n"
                     "Jaccard overlap; tiles show shared residue counts; diagonal = category coverage")
        fig.colorbar(im, ax=ax, label="Shared residues / union of occupied residues")
        save(fig, root / "plots/category_overlap.png", settings)

    fig, ax = plt.subplots(figsize=(9, 5))
    for hd, color in COLORS.items():
        subset = [r for r in records if r["target"]["hd_class"] == hd]
        if subset:
            values = [float(r["peaks"].max()) for r in subset]
            ax.hist(values, bins="auto", color=color, edgecolor="black", linewidth=.5, alpha=.65,
                    label=f"{hd} (n={len(subset)} proteins)")
    ax.set(xlabel="Largest normalized feature activation per protein", ylabel="Proteins",
           title=f"Per-protein peak SAE activation · {size}")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    save(fig, root / "plots/protein_peak_activation_distribution.png", settings)
