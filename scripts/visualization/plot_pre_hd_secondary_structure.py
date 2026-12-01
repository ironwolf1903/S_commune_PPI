"""Compare pre-homeodomain secondary structure in selected ESMFold2 monomers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esmfold2.common import file_sha, load_manifest, read_tsv, save_json, target_directory, write_tsv
from esmfold2.prediction.predict import run_root, sample_fingerprint, valid_sample
from esmfold2.visualization.cartoon import secondary_structure
from esmfold2.visualization.overlays import boundary


STATES = ("helix", "strand", "coil", "uncertain")
COLORS = dict(zip(STATES, ("#C54924", "#0072A8", "#82C4AB", "#DBDEE3")))
LOCUS_COLOR = {"Aa": "#0072A8", "Ab": "#B94D28"}
LABELS = {"Aa": "Aα", "Ab": "Aβ"}


def helix_count(mask, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.sum((edges[1::2] - edges[::2]) >= minimum))


def classify(ca, plddt, length, threshold, min_helix):
    assigned = secondary_structure(ca)[:length]
    confidence = plddt[:length]
    states = np.full(length, "uncertain", dtype="U9")
    for symbol, state in zip(("a", "b", "c"), STATES):
        states[(assigned == symbol) & (confidence >= threshold)] = state
    return states, {
        "pre_hd_length": length,
        "geometry_helix_residues": int(np.sum(assigned == "a")),
        "geometry_helix_runs": helix_count(assigned == "a", min_helix),
        "confident_helix_runs": helix_count(states == "helix", min_helix),
        **{f"{state}_residues": int(np.sum(states == state)) for state in STATES},
    }


def collect(manifest_path, annotations, threshold, min_helix):
    manifest = load_manifest(manifest_path, verify_code=False)
    run = manifest["config"].get("run", {})
    if run.get("mode") != "monomer" or manifest.get("smoke"):
        raise ValueError("Secondary structure requires a production monomer manifest")
    root = run_root(manifest)
    for target in manifest["targets"]:
        directory = target_directory(root, target)
        seed = json.loads((directory / "selection.json").read_text())["seed"]
        sample = directory / f"seed_{seed}"
        if not valid_sample(sample, sample_fingerprint(manifest, target, seed)):
            raise ValueError(f"Invalid selected sample for {target['protein_id']}")
        with np.load(sample / "confidence.npz", allow_pickle=False) as archive:
            ca, confidence = archive["ca"], archive["plddt"]
        expected = target["length"]
        if ca.shape != (expected, 3) or confidence.shape != (expected,) or not (
            np.isfinite(ca).all() and np.isfinite(confidence).all()
        ):
            raise ValueError(f"Invalid coordinate/confidence arrays for {target['protein_id']}")
        metadata = {key: target[key] for key in ("protein_id", "sublocus", "hd_type", "allele", "hd_gene")}
        try:
            length, _ = boundary(target, annotations)
            if not length:
                raise ValueError("Empty pre-homeodomain region")
        except ValueError as error:
            yield metadata, None, str(error)
            continue
        states, counts = classify(ca, confidence, length, threshold, min_helix)
        metrics = json.loads((sample / "metrics.json").read_text())
        yield {**metadata, "seed": seed, "represented_records": target.get("member_count", 1),
               "model_sha256": metrics["files"]["model.cif"], **counts}, states, None


def position_profiles(groups):
    profiles = {}
    for group, entries in groups.items():
        width = max(len(states) for _, states in entries)
        counts = np.zeros((len(STATES), width), dtype=int)
        for _, states in entries:
            for index, state in enumerate(STATES):
                counts[index, -len(states):] += states == state
        profiles[group] = np.arange(-width, 0), counts, counts.sum(axis=0)
    return profiles


def save_figure(fig, folder, name, dpi):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=dpi, facecolor="white")
    plt.close(fig)


def plot_summary(groups, folder, threshold, minimum, dpi):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), layout="constrained")
    for row, hd in enumerate(("HD1", "HD2")):
        models = [[record for record, _ in groups[locus, hd]] for locus in LABELS]
        labels = [f"{LABELS[locus]}\nn={len(records)}" for locus, records in zip(LABELS, models)]
        for axis, key, title in zip(axes[row, :2], ("pre_hd_length", "confident_helix_runs"),
                                    ("Pre-HD length (residues)", "Confident helix runs per model")):
            values = [[record[key] for record in records] for records in models]
            box = axis.boxplot(values, patch_artist=True, showfliers=False, widths=.44,
                               medianprops={"color": "#22272E", "linewidth": 1.7})
            for patch, color in zip(box["boxes"], LOCUS_COLOR.values()):
                patch.set(facecolor=color, alpha=.56)
            for pos, (counts, color) in enumerate(zip(values, LOCUS_COLOR.values()), 1):
                x = pos + np.random.default_rng(pos).uniform(-.15, .15, len(counts))
                axis.scatter(x, counts, s=9, color=color, alpha=.40, zorder=3, linewidths=0)
            axis.set(xticks=[1, 2], xticklabels=labels, title=f"{hd} · {title}", ylim=(0, None))
            axis.grid(axis="y", alpha=.2)
        axis = axes[row, 2]
        baseline = np.zeros(2)
        for state in STATES:
            fractions = np.array([np.mean([r[f"{state}_residues"] / r["pre_hd_length"]
                                           for r in records]) for records in models])
            axis.bar([1, 2], 100 * fractions, bottom=100 * baseline, color=COLORS[state], width=.53)
            baseline += fractions
        axis.set(xticks=[1, 2], xticklabels=labels, ylim=(0, 100), title=f"{hd} · Mean residue composition",
                 ylabel="Mean per-model share (%)")
    axes[0, 2].legend(handles=[Patch(color=COLORS[s], label=s.capitalize()) for s in STATES],
                      ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.32), frameon=False)
    fig.suptitle("Pre-homeodomain secondary structure in ESMFold2 monomers\n"
                 f"P-SEA assignments · confident at pLDDT ≥ {threshold:g} · helix runs ≥ {minimum} consecutive residues")
    save_figure(fig, folder, "pre_hd_secondary_structure_summary", dpi)


def plot_profiles(profiles, folder, threshold, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey=True, layout="constrained")
    left = min(positions[0] for positions, _, _ in profiles.values()) - 1
    for row, hd in enumerate(("HD1", "HD2")):
        for col, locus in enumerate(LABELS):
            ax = axes[row, col]
            position, counts, support = profiles[locus, hd]
            ax.stackplot(position, 100 * counts / support,
                         colors=[COLORS[state] for state in STATES], step="mid", alpha=.9)
            ax.plot(position, 100 * support / support[-1], color="#273341", lw=1.5, ls=":")
            ax.set(title=f"{LABELS[locus]} {hd} · n={support[-1]} models",
                   ylim=(0, 100), xlim=(left, 0))
            ax.axvline(0, color="#273341", lw=1.0)
            if col == 0:
                ax.set_ylabel("Models at position (%)")
    legend = [Patch(color=COLORS[s], label=s.capitalize()) for s in STATES]
    legend.append(plt.Line2D([], [], color="#273341", lw=1.5, ls=":", label="Model coverage"))
    axes[0, 0].legend(handles=legend, ncol=3, fontsize=8, frameon=False,
                      loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.supxlabel("Residues before the annotated homeodomain start")
    fig.suptitle("Secondary structure by distance upstream of the homeodomain\n"
                 f"Each position uses the models that reach it · uncertain includes pLDDT below {threshold:g}")
    save_figure(fig, folder, "pre_hd_secondary_structure_profiles", dpi)


def render(manifests, annotation_path, output, threshold, min_helix, dpi):
    annotations = defaultdict(list)
    for row in read_tsv(annotation_path):
        annotations[row["protein_id"]].append(row)
    groups, excluded = defaultdict(list), []
    for manifest in manifests:
        for record, states, reason in collect(manifest, annotations, threshold, min_helix):
            if states is None:
                excluded.append({**record, "reason": reason})
            else:
                groups[record["sublocus"], record["hd_type"]].append((record, states))
    expected = {(locus, hd) for locus in LABELS for hd in ("HD1", "HD2")}
    if set(groups) != expected:
        raise ValueError(f"Expected Aα/Aβ HD1/HD2 samples, found {sorted(groups)}")
    output.mkdir(parents=True, exist_ok=True)
    fields = ["protein_id", "sublocus", "hd_type", "allele", "hd_gene"]
    rows = [row for key in sorted(groups) for row, _ in groups[key]]
    write_tsv(output / "models.tsv", rows, list(rows[0]))
    write_tsv(output / "excluded.tsv", excluded, [*fields, "reason"])
    summaries = []
    for (locus, hd), entries in sorted(groups.items()):
        records = [row for row, _ in entries]
        stats = {"sublocus": locus, "hd_type": hd, "models": len(records),
                 "alleles": len({r["allele"] for r in records}),
                 "represented_records": sum(r["represented_records"] for r in records)}
        for key in ("pre_hd_length", "geometry_helix_runs", "confident_helix_runs",
                    *(f"{state}_residues" for state in STATES)):
            values = [r[key] for r in records]
            stats[f"median_{key}"] = float(np.median(values))
            stats[f"mean_{key}"] = float(np.mean(values))
        summaries.append(stats)
    write_tsv(output / "summary.tsv", summaries, list(summaries[0]))
    profiles = position_profiles(groups)
    rows = []
    for (locus, hd), (positions, counts, support) in sorted(profiles.items()):
        for pos, n, state_counts in zip(positions, support, counts.T):
            rows.append({"sublocus": locus, "hd_type": hd, "relative_position": int(pos),
                         "models_at_position": int(n), **dict(zip(STATES, map(int, state_counts)))})
    write_tsv(output / "position_profiles.tsv", rows, list(rows[0]))
    plot_summary(groups, output, threshold, min_helix, dpi)
    plot_profiles(profiles, output, threshold, dpi)
    save_json(output / "report.json", {"method": "P-SEA on full C-alpha trace, summarized before HD envelope",
              "manifests": [str(Path(p).resolve()) for p in manifests],
              "annotation_sha256": file_sha(annotation_path), "min_plddt": threshold,
              "min_helix_length": min_helix, "models_excluded": len(excluded), "groups": summaries})
    print(f"Saved {sum(map(len, groups.values()))} models and {len(excluded)} exclusions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aa", required=True, type=Path)
    parser.add_argument("--ab", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-plddt", type=float, default=70)
    parser.add_argument("--min-helix-length", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    if not 0 <= args.min_plddt <= 100 or args.min_helix_length < 1 or args.dpi < 1:
        parser.error("Expected pLDDT in [0,100], positive helix length and positive DPI")
    render((args.aa, args.ab), args.annotations, args.output, args.min_plddt, args.min_helix_length, args.dpi)


if __name__ == "__main__":
    main()
