"""Residue contacts in the two pre-HD regions of full-length literature models."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree

from ..common import read_tsv, load_manifest, lock, model_rank, target_directory, write_tsv
from ..prediction.predict import run_root, sample_fingerprint, valid_sample


def apply_pair_labels(manifest, path):
    """Overlay the editable report annotations after validating every pair identity."""
    targets = {t["protein_id"]: t for t in manifest["targets"]}
    variants = manifest.get("panel_variants")
    seen = set()
    updates = []
    for row in read_tsv(path):
        pid = row["pair_id"]
        if pid in seen or pid not in targets:
            raise ValueError(f"Duplicate or unknown pair in label table: {pid}")
        seen.add(pid)
        target = targets[pid]
        if variants:
            expected = sorted((c["protein_id"], variants[c["target_key"]]["gene"]) for c in target["chains"])
            supplied = sorted([(row["protein_a"], row["gene_a"]), (row["protein_b"], row["gene_b"])])
        else:
            expected = sorted(c["protein_id"] for c in target["chains"])
            supplied = sorted((row["protein_a"], row["protein_b"]))
        if expected != supplied:
            raise ValueError(f"Cannot relabel different proteins or genes: {pid}")
        if row["expected_label"] not in {"positive", "negative", "unknown"} or (
            variants and not row["evidence_basis"].strip()
        ):
            raise ValueError(f"Invalid expected label or empty evidence basis: {pid}")
        updates.append((target, row))
    if seen != targets.keys():
        raise ValueError("Label table is missing submitted pairs")
    for target, row in updates:
        target.update(expected_label=row["expected_label"], evidence_basis=row["evidence_basis"])


def residue_contacts(cif, chains, variants):
    model = MMCIFParser(QUIET=True).get_structure("complex", str(cif))[0]
    atom_sets = []
    for chain in chains:
        end = variants[chain["target_key"]]["pre_hd_length"]
        residues = [r for r in model[chain["chain_id"]] if r.id[0] == " "]
        if len(residues) != len(chain["sequence"]):
            raise ValueError(f"Chain length mismatch in {cif}")
        atoms = [(i + 1, a.coord) for i, r in enumerate(residues[:end])
                 for a in r if a.element not in {"H", "D"}]
        atom_sets.append((np.array([i for i, _ in atoms]), cKDTree([xyz for _, xyz in atoms])))
    (ia, tree_a), (ib, tree_b) = atom_sets
    neighbors = tree_a.query_ball_tree(tree_b, 5.5)
    return {(int(ia[i]), int(ib[j])) for i, hits in enumerate(neighbors) for j in hits}


def plot_matrix(order, counts, scores, labels, output):
    n = len(order)
    values = np.full((n, n), np.nan)
    fig, ax = plt.subplots(figsize=(n + 2, n + 1), layout="constrained")
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            key = tuple(sorted((a, b)))
            total = counts.get(key, 0)
            completed = scores.get(key, [])
            if completed:
                mean = np.mean(completed)
                values[i, j] = mean
                label = f"{mean:.0%}\n{len(completed)}/{total}"
                color = "white" if mean > .55 else "black"
            else:
                label, color = (f"0/{total}" if total else "—"), "black"
            if total:
                symbols = {"positive": "+", "negative": "−", "unknown": "?"}
                present = labels[key]
                tag = symbols[next(iter(present))] if len(present) == 1 else "mixed"
                label += f"\n[{tag}]"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    palette = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    img = ax.imshow(values, vmin=0, vmax=1, cmap=palette)
    ax.set_xticks(range(n), order)
    ax.set_yticks(range(n), order)
    ax.set_title(f"Pre-HD interchain contact coverage (n={sum(counts.values())} variant pairs)")
    ax.set_xlabel("Completed / submitted variant pairs per cell; — = unsubmitted\nExpected recognition: [+] positive    [−] negative    [?] unknown")
    fig.colorbar(img, ax=ax, label="Mean fraction of contacting pre-HD residues (chains equally weighted)")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def analyze(manifest):
    variants = manifest["panel_variants"]
    order = manifest["config"]["run"]["literature_test"]["matrix_order"]
    root = run_root(manifest)
    out = root / "contacts"
    counts, scores = defaultdict(int), defaultdict(list)
    labels = defaultdict(set)
    summaries, contacts = [], []
    observations, supports = defaultdict(list), defaultdict(Counter)
    with lock(root / "locks/contact_analysis.lock"):
        for t in manifest["targets"]:
            chains = t["chains"]
            a, b = [variants[c["target_key"]] for c in chains]
            key = tuple(sorted((a["gene"], b["gene"])))
            counts[key] += 1
            labels[key].add(t["expected_label"])
            row = dict(pair_id=t["protein_id"], gene_A=a["gene"], gene_B=b["gene"],
                       chain_A=chains[0]["protein_id"], chain_B=chains[1]["protein_id"],
                       expected_label=t["expected_label"], evidence_basis=t["evidence_basis"],
                       status="missing_or_invalid")
            summaries.append(row)
            directory = target_directory(root, t)
            samples = []
            for seed in manifest["config"]["model"]["seeds"]:
                sample = directory / f"seed_{seed}"
                if valid_sample(sample, sample_fingerprint(manifest, t, seed)):
                    samples.append(json.loads((sample / "metrics.json").read_text()))
            if len(samples) != len(manifest["config"]["model"]["seeds"]):
                continue
            best = min(samples, key=model_rank)
            pairs = residue_contacts(directory / f"seed_{best['seed']}/model.cif", chains, variants)
            frac_a = len({i for i, _ in pairs}) / a["pre_hd_length"]
            frac_b = len({j for _, j in pairs}) / b["pre_hd_length"]
            scores[key].append((frac_a + frac_b) / 2)
            row.update(status="complete", seed=best["seed"], n_contacts=len(pairs),
                       contacting_fraction_A=frac_a, contacting_fraction_B=frac_b)
            swapped = a["gene"] != key[0]
            same = a["gene"] == b["gene"]
            occupied = [frozenset(v["reference_positions"]) - {None} for v in (a, b)]
            observations[key].append(occupied[::-1] if swapped else occupied)
            aligned_contacts = set()
            for i, j in sorted(pairs):
                contacts.append((t["protein_id"], i, j, a["reference_positions"][i-1],
                                 b["reference_positions"][j-1]))
                u, v = a["reference_positions"][i-1], b["reference_positions"][j-1]
                if u is not None and v is not None:
                    aligned_contacts.add(tuple(sorted((u, v))) if same else ((v, u) if swapped else (u, v)))
            supports[key].update(aligned_contacts)
        frequency_rows = []
        for (a, b), support in sorted(supports.items()):
            for (i, j), n in sorted(support.items()):
                eligible = sum((i in x and j in y) or (a == b and j in x and i in y)
                               for x, y in observations[a, b])
                frequency_rows.append(dict(gene_A=a, gene_B=b, reference_A_position=i,
                    reference_B_position=j, contacting_variant_pairs=n, eligible_variant_pairs=eligible,
                    frequency=n / eligible))
        write_tsv(out / "tables/aligned_contact_frequencies.tsv", frequency_rows,
                  ["gene_A", "gene_B", "reference_A_position", "reference_B_position",
                   "contacting_variant_pairs", "eligible_variant_pairs", "frequency"])
        fields = ["pair_id", "gene_A", "gene_B", "chain_A", "chain_B", "expected_label",
                  "evidence_basis", "status", "seed", "n_contacts", "contacting_fraction_A",
                  "contacting_fraction_B"]
        write_tsv(out / "tables/variant_pairs.tsv", summaries, fields)
        fields = ["pair_id", "chain_A_position", "chain_B_position", "reference_A_position", "reference_B_position"]
        write_tsv(out / "tables/residue_contacts.tsv", (dict(zip(fields, row)) for row in contacts), fields)
        plots = out / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        plot_matrix(order, counts, scores, labels, plots / "contact_matrix.png")


def rerender(path):
    manifest = load_manifest(Path(path), verify_code=False)
    if not manifest.get("panel_variants"):
        raise ValueError("This manifest has no named literature contact panel")
    apply_pair_labels(manifest, Path(path).parent / "pairs.tsv")
    analyze(manifest)
