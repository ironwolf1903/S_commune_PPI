"""Stage 01: residue restraints, normalized molecules, and triangular pair matrix."""
from collections import defaultdict
import numpy as np

from ..core.common import atomic_text, pairs, proteins, read_tsv, run_stage, write_json, write_tsv
from ..core.structure import atoms, normalize_pdb


def validate_settings(settings):
    for key in ["active_probability", "passive_probability",
                "passive_min_relative_accessibility",
                "overflow_min_relative_accessibility"]:
        if not 0 <= settings[key] <= 1:
            raise ValueError(f"{key} must lie in [0, 1]")
    for key in ["active_plddt", "passive_plddt"]:
        if not 0 <= settings[key] <= 100:
            raise ValueError(f"{key} must lie in [0, 100]")
    if (settings["passive_radius_angstrom"] <= 0 or settings["min_active"] < 1 or
            settings["max_active_residues"] < settings["min_active"]):
        raise ValueError("passive radius and active residue limits must be positive and consistent")
    for key in ["passive_neighbor_enabled", "overflow_passive_enabled"]:
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if any(settings[k] < 0 for k in ["air_distance", "air_lower", "air_upper"]):
        raise ValueError("AIR distance/tolerances cannot be negative")


def select_residues(protein, rows, dssp_rows, settings):
    validate_settings(settings)
    atom_list = [a for a in atoms(protein["pdb_path"]) if a["chain"] == protein["chain_id"]]
    if not atom_list:
        raise ValueError(f"Chain absent in {protein['pdb_path']}: {protein['chain_id']}")
    rows = sorted(rows, key=lambda r: int(r["sequence_index"]))
    if [int(r["sequence_index"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Non-contiguous PeSTo sequence_index: {protein['protein_id']}")
    by_key = defaultdict(list)
    for atom in atom_list:
        by_key[(atom["resid"], atom["icode"])].append(atom)
    mapping = {(int(r["residue_number"]), r["insertion_code"]): int(r["sequence_index"]) for r in rows}
    if len(mapping) != len(rows) or set(mapping) != set(by_key):
        raise ValueError(f"PeSTo/PDB residue keys disagree: {protein['protein_id']}")
    dssp_by_index = {int(r["sequence_index"]): r for r in dssp_rows}
    if len(dssp_by_index) != len(rows) or set(dssp_by_index) != set(range(1, len(rows) + 1)):
        raise ValueError(f"DSSP/PeSTo sequence indices disagree: {protein['protein_id']}")
    hd_start, offset = int(protein["hd_start"]), int(protein["sequence_offset"])
    if not offset < hd_start <= offset + len(rows):
        raise ValueError(f"Homeodomain start is outside the modeled sequence: {protein['protein_id']}")
    audit, eligible = [], []
    for row in rows:
        key = (int(row["residue_number"]), row["insertion_code"])
        dssp = dssp_by_index[int(row["sequence_index"])]
        probability, plddt = float(row["p_protein"]), float(row["mean_atom_plddt"])
        accessibility = float(dssp["relative_accessibility"])
        if not 0 <= probability <= 1 or not 0 <= plddt <= 100 or not 0 <= accessibility <= 1:
            raise ValueError(f"Invalid probability/pLDDT: {protein['protein_id']} {key}")
        if any(a["aa"] != row["amino_acid"] for a in by_key[key]):
            raise ValueError(f"PeSTo/PDB sequence mismatch: {protein['protein_id']} {key}")
        if (dssp["amino_acid"] != row["amino_acid"] or
                int(dssp["pdb_residue_number"]) != key[0] or
                dssp["pdb_insertion_code"] != key[1]):
            raise ValueError(f"DSSP/PDB sequence mismatch: {protein['protein_id']} {key}")
        pdb_plddt = float(np.mean([a["bfactor"] for a in by_key[key]]))
        if abs(plddt - pdb_plddt) > settings["plddt_consistency_tolerance"]:
            raise ValueError(f"AF3 pLDDT mismatch (wrong/probability PDB?): {protein['protein_id']} {key}")
        before = int(row["sequence_index"]) + offset < hd_start
        item = dict(row, protein_id=protein["protein_id"],
                    original_sequence_index=int(row["sequence_index"]) + offset,
                    docking_resid=int(row["sequence_index"]), hd_start=hd_start,
                    before_homeodomain=before, relative_accessibility=accessibility,
                    eligible_active_rank="", selection="excluded")
        audit.append(item)
        if before and probability >= settings["active_probability"] and plddt >= settings["active_plddt"]:
            eligible.append(item)
    eligible.sort(key=lambda r: (-float(r["p_protein"]), -float(r["mean_atom_plddt"]),
                                 int(r["docking_resid"])))
    for rank, row in enumerate(eligible, 1):
        row["eligible_active_rank"] = rank
        if rank <= settings["max_active_residues"]:
            row["selection"] = "active"
    active_ids = [r["docking_resid"] for r in audit if r["selection"] == "active"]
    active_xyz = np.asarray([a["xyz"] for a in atom_list if a["heavy"] and
                             mapping[(a["resid"], a["icode"])] in active_ids])
    for row in audit:
        distance = None
        if len(active_xyz):
            xyz = np.asarray([a["xyz"] for a in by_key[(int(row["residue_number"]), row["insertion_code"])]
                              if a["heavy"]])
            distance = float(np.sqrt(((xyz[:, None] - active_xyz[None, :]) ** 2).sum(axis=2).min()))
        row["nearest_active_angstrom"] = distance
        if row["selection"] == "active":
            row["reason"] = "strict_active_thresholds_within_cap"
        elif not row["before_homeodomain"]:
            row["reason"] = "at_or_after_homeodomain"
        else:
            accessible_neighbor = bool(
                settings["passive_neighbor_enabled"] and
                float(row["p_protein"]) >= settings["passive_probability"] and
                float(row["mean_atom_plddt"]) >= settings["passive_plddt"] and
                float(row["relative_accessibility"]) >= settings["passive_min_relative_accessibility"] and
                distance is not None and distance <= settings["passive_radius_angstrom"])
            accessible_overflow = bool(
                settings["overflow_passive_enabled"] and row in eligible and
                float(row["relative_accessibility"]) >= settings["overflow_min_relative_accessibility"])
            if accessible_overflow:
                row["selection"], row["reason"] = "passive", "active_cap_overflow_and_accessible"
            elif accessible_neighbor:
                row["selection"], row["reason"] = "passive", "accessible_active_neighbor"
            elif row in eligible:
                row["reason"] = "active_cap_overflow_not_accessible"
            else:
                row["reason"] = "below_passive_thresholds_accessibility_or_radius"
    selected = {key: [r["docking_resid"] for r in audit if r["selection"] == key]
                for key in ["active", "passive"]}
    selected["dockable"] = len(active_ids) >= settings["min_active"]
    return audit, selected, atom_list, mapping


def air_table(a, b, settings):
    lines = ["! Bidirectional active-to-(active+passive) AIRs; chains/segids A and B\n"]
    for source, target, left, right in [("A", "B", a, b), ("B", "A", b, a)]:
        targets = sorted(set(right["active"] + right["passive"]))
        for resid in left["active"]:
            selection = "\n        or ".join(f"(segid {target} and resid {r})" for r in targets)
            lines.append(f"assign (segid {source} and resid {resid})\n       ({selection}) "
                         f"{settings['air_distance']:.3f} {settings['air_lower']:.3f} "
                         f"{settings['air_upper']:.3f}\n")
    return "".join(lines)


def run_preprocessing(config, force=False):
    metadata, settings = proteins(config), config["01_preprocessing"]
    inputs = [config.inputs["proteins"], config.inputs["pesto"], config.inputs["dssp"],
              *[p["pdb_path"] for p in metadata.values()]]

    def work(out):
        pesto = read_tsv(config.inputs["pesto"], ["structure_id", "chain_id", "residue_number",
                         "insertion_code", "sequence_index", "amino_acid", "p_protein", "mean_atom_plddt"])
        grouped = defaultdict(list)
        for row in pesto:
            grouped[(row["structure_id"], row["chain_id"])].append(row)
        dssp = read_tsv(config.inputs["dssp"], ["structure_id", "chain_id", "sequence_index",
                        "amino_acid", "pdb_residue_number", "pdb_insertion_code",
                        "relative_accessibility"])
        dssp_grouped = defaultdict(list)
        for row in dssp:
            dssp_grouped[(row["structure_id"], row["chain_id"])].append(row)
        artifacts, selections, summary = [], {}, []
        for pid, protein in sorted(metadata.items()):
            audit, selected, atom_list, mapping = select_residues(
                protein, grouped[(protein["structure_id"], protein["chain_id"])],
                dssp_grouped[(protein["structure_id"], protein["chain_id"])], settings)
            folder = out / "proteins" / pid
            write_tsv(folder / "residues.tsv", audit)
            write_json(folder / "restraints.json", selected)
            artifacts.extend([folder / "residues.tsv", folder / "restraints.json"])
            for chain in "AB":
                path = folder / f"molecule_{chain}.pdb"
                atomic_text(path, normalize_pdb(atom_list, mapping, chain))
                artifacts.append(path)
            selections[pid] = selected
            summary.append({"protein_id": pid, "active_count": len(selected["active"]),
                            "passive_count": len(selected["passive"]), "dockable": selected["dockable"]})
        rows = []
        for pair in pairs(metadata):
            a, b = selections[pair["protein_a"]], selections[pair["protein_b"]]
            air = out / "airs" / f"{pair['pair_id']}.tbl"
            if a["dockable"] and b["dockable"]:
                atomic_text(air, air_table(a, b, settings))
                artifacts.append(air)
            pair.update(air_path=str(air), dockable=air.is_file(),
                        block_reason="" if air.is_file() else "insufficient_active_residues",
                        molecule_a=str(out / "proteins" / pair["protein_a"] / "molecule_A.pdb"),
                        molecule_b=str(out / "proteins" / pair["protein_b"] / "molecule_B.pdb"),
                        output_dir=str(config.stage("02_docking") / pair["pair_id"]))
            rows.append(pair)
        if len({r["pair_id"] for r in rows}) != len(rows):
            raise ValueError("Pair identifier collision")
        write_tsv(out / "protein_summary.tsv", summary)
        write_tsv(out / "pairs.tsv", rows)
        write_json(out / "matrix_summary.json", {"proteins": len(metadata), "pairs": len(rows),
                   "self_pairs": len(metadata), "dockable_pairs": sum(r["dockable"] for r in rows),
                   "ordering": "lexical protein_id; unordered with replacement; zero-based pair index"})
        return artifacts + [out / "protein_summary.tsv", out / "pairs.tsv", out / "matrix_summary.json"]

    run_stage(config, "01_preprocessing", inputs, work, force=force)
