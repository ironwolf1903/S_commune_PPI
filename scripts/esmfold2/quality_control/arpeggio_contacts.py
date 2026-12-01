"""Classify predicted pre-HD interfaces with PDBe Arpeggio."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.SeqUtils import seq1

from ..common import load_manifest, lock, model_rank, save_json, target_directory, write_tsv
from ..prediction.predict import run_root, sample_fingerprint, valid_sample
from .contacts import apply_pair_labels

CONTACT_TYPES = {
    "Hydrogen bond": {"hbond"},
    "Ionic": {"ionic"},
    "Aromatic": {"aromatic", "cationpi", "donorpi", "carbonpi", "halogenpi", "metsulphurpi"},
    "Hydrophobic": {"hydrophobic"},
    "van der Waals": {"vdw"},
}
GEOMETRY_FLAGS = {"clash", "vdw_clash", "covalent"}
ANY_TYPE = "Any typed contact"


def read_model(path, chains, ends):
    cif = path.read_text()
    model = MMCIFParser(QUIET=True).get_structure("complex", path)[0]
    components, positions = set(), []
    for chain, end in zip(chains, ends, strict=True):
        residues = [r for r in model[chain["chain_id"]] if r.id[0] == " "]
        if "".join(seq1(r.resname) for r in residues) != chain["sequence"]:
            raise ValueError(f"Sequence mismatch in {path}, chain {chain['chain_id']}")
        if not 0 < end <= len(residues):
            raise ValueError(f"Invalid pre-HD boundary in {path}")
        ids = [r.id[1:] for r in residues[:end]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Ambiguous pre-HD residue IDs in {path}")
        positions.append({(int(number), insertion.strip()): index for index, (number, insertion) in enumerate(ids, 1)})
        components.update(r.resname for r in residues)
    if not re.search(r"(?m)^_chem_comp\.id\s", cif):
        if components - (set(protein_letters_3to1) | {"UNK"}):
            raise ValueError(f"Unsupported chemical components in {path}: {components}")
        types = ["loop_", "_chem_comp.id", "_chem_comp.type"]
        types.extend(f"{name} '{'peptide linking' if name == 'GLY' else 'L-peptide linking'}'"
                     for name in sorted(components))
        cif = "\n".join([cif.rstrip(), "#", *types, "#", ""])
    return cif, positions


def classify_contacts(records, chains, positions):
    left_id, right_id = (c["chain_id"] for c in chains)
    residue_pairs = defaultdict(lambda: {"min_distance": float("inf"), "types": set(), "flags": set(), "labels": set()})
    for record in records:
        a, b = record["bgn"], record["end"]
        if (a["auth_asym_id"], b["auth_asym_id"]) == (right_id, left_id):
            a, b = b, a
        if (a["auth_asym_id"], b["auth_asym_id"]) != (left_id, right_id):
            continue
        left, right = (mapping.get((int(atom["auth_seq_id"]), atom["pdbx_PDB_ins_code"].strip()))
                       for mapping, atom in zip(positions, (a, b), strict=True))
        if left is None or right is None:
            continue
        labels = {label.lower() for label in record["contact"]}
        if record["type"] == "plane-plane":
            labels.add("aromatic")
        pair = residue_pairs[left, right]
        if record["type"] == "atom-atom":
            pair["min_distance"] = min(pair["min_distance"], float(record["distance"]))
        pair["labels"].update(labels)
        flags = labels & GEOMETRY_FLAGS
        pair["flags"].update(flags)
        if not flags:
            pair["types"].update(name for name, names in CONTACT_TYPES.items() if labels & names)
    return residue_pairs


def analyze_model(target, manifest, root, executable, min_plddt, max_pae):
    directory = target_directory(root, target)
    models = []
    for seed in manifest["config"]["model"]["seeds"]:
        sample = directory / f"seed_{seed}"
        if valid_sample(sample, sample_fingerprint(manifest, target, seed)):
            models.append(json.loads((sample / "metrics.json").read_text()))
    if len(models) != len(manifest["config"]["model"]["seeds"]):
        return None
    best = min(models, key=model_rank)
    sample = directory / f"seed_{best['seed']}"
    chains = target["chains"]
    variants = [manifest["panel_variants"][c["target_key"]] for c in chains]
    ends = [v["pre_hd_length"] for v in variants]
    cif, positions = read_model(sample / "model.cif", chains, ends)
    with TemporaryDirectory(prefix="arpeggio-") as temp:
        path = Path(temp)
        (path / "model.cif").write_text(cif)
        (path / "selection.txt").write_text("".join(
            f"/{chains[0]['chain_id']}/{number}{insertion}/\n" for number, insertion in positions[0]
        ))
        result = subprocess.run([str(executable), "-m", "-sf", str(path / "selection.txt"),
                                 "-o", str(path), str(path / "model.cif")],
                                capture_output=True, text=True, timeout=600)
        if result.returncode:
            raise RuntimeError(f"{target['protein_id']}: {result.stderr.strip()[-3000:]}")
        records = json.loads((path / "model.json").read_text())
    pairs = classify_contacts(records, chains, positions)
    length_a, length_b = (len(c["sequence"]) for c in chains)
    with np.load(sample / "confidence.npz") as confidence:
        plddt, pae = confidence["plddt"], confidence["pae"]
    length = length_a + length_b
    if plddt.shape != (length,) or pae.shape != (length, length):
        raise ValueError(f"Invalid confidence shape in {sample}")
    rows = []
    for (left, right), pair in sorted(pairs.items()):
        i, j = left - 1, length_a + right - 1
        confidence_ok = min(plddt[i], plddt[j]) >= min_plddt and max(pae[i, j], pae[j, i]) <= max_pae
        rows.append(dict(pair_id=target["protein_id"],
                         gene_A=variants[0]["gene"], gene_B=variants[1]["gene"],
                         position_A=left, position_B=right,
                         residue_A=chains[0]["sequence"][i], residue_B=chains[1]["sequence"][right - 1],
                         reference_position_A=variants[0]["reference_positions"][i],
                         reference_position_B=variants[1]["reference_positions"][right - 1],
                         min_atom_distance_angstrom=(round(pair["min_distance"], 3)
                                                     if np.isfinite(pair["min_distance"]) else None),
                         arpeggio_labels="|".join(sorted(pair["labels"])),
                         interaction_types=sorted(pair["types"]), geometry_flags=sorted(pair["flags"]),
                         plddt_A=round(float(plddt[i]), 2), plddt_B=round(float(plddt[j]), 2),
                         pae_A_B=round(float(pae[i, j]), 2), pae_B_A=round(float(pae[j, i]), 2),
                         passes_confidence=bool(confidence_ok)))
    return best, rows


def plot_summary(order, completed, totals, hits, destination, min_plddt, max_pae):
    sections = [ANY_TYPE, *CONTACT_TYPES]
    n = len(order)
    tile_size = max(4.1, .56 * n)
    fig, axes = plt.subplots(2, 3, figsize=(3.3 * tile_size, 2.3 * tile_size), layout="constrained")
    palette = plt.get_cmap("Blues").with_extremes(bad="#e7e7e7")
    for axis, kind in zip(axes.flat, sections, strict=True):
        values = np.full((n, n), np.nan)
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                key = tuple(sorted((a, b)))
                count = completed[key]
                if count:
                    called = hits[key][kind]
                    values[i, j] = called / count
                    axis.text(j, i, f"{called}/{count}", ha="center", va="center", fontsize=8,
                              color="white" if values[i, j] >= .65 else "#142135")
                elif totals[key]:
                    axis.text(j, i, "pending", ha="center", va="center", fontsize=7, color="#444444")
        image = axis.imshow(values, vmin=0, vmax=1, cmap=palette)
        axis.set(xticks=range(n), yticks=range(n), xticklabels=order, yticklabels=order, title=kind)
        axis.tick_params(length=0, labelsize=9)
    fig.suptitle("Arpeggio contacts between the two pre-HD regions", fontsize=17)
    fig.supxlabel(f"Counts show models with a contact / analyzed models. Both pLDDT ≥{min_plddt:g} and both PAE ≤{max_pae:g} Å.")
    fig.colorbar(image, ax=axes, shrink=.65, label="Fraction of analyzed models")
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_residue_pairs(gene_pair, frequency_rows, extent, completed, destination):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), layout="constrained", sharex=True, sharey=True)
    kinds = [ANY_TYPE, *CONTACT_TYPES]
    first, second = gene_pair
    norm = Normalize(0, 1)
    for axis, kind in zip(axes.flat, kinds, strict=True):
        subset = [r for r in frequency_rows if r["contact_type"] == kind]
        axis.set(title=kind, xlim=(.5, extent[1] + .5), ylim=(.5, extent[0] + .5))
        axis.grid(alpha=.2)
        if subset:
            axis.scatter([r["reference_position_B"] for r in subset],
                         [r["reference_position_A"] for r in subset],
                         c=[r["frequency"] for r in subset], cmap="viridis", norm=norm,
                         s=[9 + 45 * r["frequency"] for r in subset], edgecolor="none")
        else:
            axis.text(.5, .5, "No qualifying contacts", transform=axis.transAxes, ha="center", color="#525b69")
    fig.suptitle(f"{first} × {second} · pre-HD residue contacts · n={completed} models", fontsize=16)
    fig.supxlabel(f"{second} reference residue")
    fig.supylabel(f"{first} reference residue")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=.75,
                 label="Contact frequency among models with both aligned residues")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def finalize(manifest, results, out, min_plddt, max_pae):
    order = manifest["config"]["run"]["literature_test"]["matrix_order"]
    totals, completed = Counter(), Counter()
    failures = 0
    hits, supports, aligned = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    pair_rows, contact_rows = [], []
    for target, result in zip(manifest["targets"], results, strict=True):
        variants = [manifest["panel_variants"][chain["target_key"]] for chain in target["chains"]]
        names = [variant["gene"] for variant in variants]
        key = tuple(sorted(names))
        totals[key] += 1
        summary = dict(pair_id=target["protein_id"], gene_A=names[0], gene_B=names[1],
                       expected_label=target["expected_label"], evidence_basis=target["evidence_basis"],
                       status="missing_or_invalid")
        pair_rows.append(summary)
        if result is None:
            continue
        if isinstance(result, str):
            summary.update(status="arpeggio_failed", error=result)
            failures += 1
            continue
        metrics, rows = result
        completed[key] += 1
        swapped = names[0] != key[0]
        homomer = key[0] == key[1]
        occupied = [set(v["reference_positions"]) - {None} for v in variants]
        aligned[key].append(occupied[::-1] if swapped else occupied)
        found = set()
        counts = Counter()
        for row in rows:
            types = row["interaction_types"]
            flags = row["geometry_flags"]
            contact_rows.append({**row, "interaction_types": "|".join(types), "geometry_flags": "|".join(flags)})
            if not types or not row["passes_confidence"]:
                continue
            categories = [ANY_TYPE, *types]
            counts.update(categories)
            left, right = row["reference_position_A"], row["reference_position_B"]
            if left is None or right is None:
                continue
            pos = tuple(sorted((left, right))) if homomer else ((right, left) if swapped else (left, right))
            found.update((kind, *pos) for kind in categories)
        hits[key].update(counts.keys())
        supports[key].update(found)
        summary.update(status="complete", seed=metrics["seed"], iptm=metrics.get("iptm"),
                       n_arpeggio_pairs=len(rows), n_flagged_pairs=sum(bool(r["geometry_flags"]) for r in rows),
                       n_confident_typed_pairs=counts[ANY_TYPE])
        summary.update({kind: counts[kind] for kind in CONTACT_TYPES})

    frequency_rows = []
    detail = out / "plots/residue_pairs"
    detail.mkdir(parents=True, exist_ok=True)
    for key, models in aligned.items():
        block = []
        for (kind, left, right), count in sorted(supports[key].items()):
            eligible = sum((left in a and right in b) or (key[0] == key[1] and right in a and left in b)
                           for a, b in models)
            block.append(dict(gene_A=key[0], gene_B=key[1], contact_type=kind,
                              reference_position_A=left, reference_position_B=right,
                              contacting_models=count, eligible_models=eligible, frequency=count / eligible))
        frequency_rows.extend(block)
        extent = tuple(max(set().union(*(model[index] for model in models)), default=1) for index in range(2))
        if key[0] == key[1]:
            extent = (max(extent),) * 2
        plot_residue_pairs(key, block, extent, completed[key], detail / f"{key[0]}_{key[1]}.png")
    tables = out / "tables"
    write_tsv(tables / "variant_pairs.tsv", pair_rows,
              ["pair_id", "gene_A", "gene_B", "expected_label", "evidence_basis", "status", "seed",
               "iptm", "error", "n_arpeggio_pairs", "n_flagged_pairs", "n_confident_typed_pairs", *CONTACT_TYPES])
    write_tsv(tables / "residue_contacts.tsv", contact_rows,
              ["pair_id", "gene_A", "gene_B", "position_A", "position_B", "residue_A", "residue_B",
               "reference_position_A", "reference_position_B", "min_atom_distance_angstrom", "arpeggio_labels", "interaction_types",
               "geometry_flags", "plddt_A", "plddt_B", "pae_A_B", "pae_B_A", "passes_confidence"])
    write_tsv(tables / "aligned_contact_frequencies.tsv", frequency_rows,
              ["gene_A", "gene_B", "contact_type", "reference_position_A", "reference_position_B",
               "contacting_models", "eligible_models", "frequency"])
    plot_summary(order, completed, totals, hits, out / "plots/contact_types.png", min_plddt, max_pae)
    return dict(analyzed_models=sum(completed.values()), submitted_models=sum(totals.values()),
                arpeggio_failed_models=failures,
                models_with_confident_typed_contacts=sum(values[ANY_TYPE] for values in hits.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arpeggio", type=Path, required=True, help="path to the pdbe-arpeggio executable")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-plddt", type=float, default=70)
    parser.add_argument("--max-pae", type=float, default=10)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.min_plddt <= 100 or not 0 <= args.max_pae <= 32:
        parser.error("Specify valid workers, pLDDT (0–100), and PAE (0–32 Å)")
    executable = args.arpeggio.resolve()
    if not executable.is_file():
        parser.error(f"Arpeggio executable does not exist: {executable}")
    manifest = load_manifest(args.manifest, verify_code=False)
    apply_pair_labels(manifest, args.manifest.parent / "pairs.tsv")
    root = run_root(manifest)
    out = root / "contacts/arpeggio"
    with lock(root / "locks/arpeggio_contacts.lock"):
        def run(target):
            try:
                return analyze_model(target, manifest, root, executable, args.min_plddt, args.max_pae)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(run, manifest["targets"]))
        summary = finalize(manifest, results, out, args.min_plddt, args.max_pae)
        summary.update(min_plddt=args.min_plddt, max_directional_pae_A=args.max_pae,
                       arpeggio_executable=str(executable), arpeggio_default_neighbor_distance_A=5.0,
                       reported_types=list(CONTACT_TYPES),
                       excluded_atom_contact_flags=sorted(GEOMETRY_FLAGS))
        save_json(out / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        if summary["arpeggio_failed_models"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
