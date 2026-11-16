"""Stage 01: pilot validation, residue selection, restraints and pair matrix."""
from __future__ import annotations

from collections import defaultdict
import json
import math

import numpy as np

from scripts.docking.common import atomic_text, write_tsv
from scripts.docking.structure import atoms, normalize_pdb
from .core import pairs, proteins, run_stage


def validate_settings(settings):
    for key in ["active_probability", "passive_probability"]:
        if not 0 <= settings[key] <= 1:
            raise ValueError(f"{key} must be in [0,1]")
    for key in ["active_plddt", "passive_plddt"]:
        if not 0 <= settings[key] <= 100:
            raise ValueError(f"{key} must be in [0,100]")
    if settings["passive_mode"] not in {"all_pre_hd", "threshold_neighbor"}:
        raise ValueError("passive_mode must be all_pre_hd or threshold_neighbor")
    if settings["mvn_target_mode"] not in {"all_pre_hd", "selected_candidates"}:
        raise ValueError("mvn_target_mode must be all_pre_hd or selected_candidates")
    if settings["min_active_residues"] < 1 or settings["max_active_residues"] < settings["min_active_residues"]:
        raise ValueError("active residue limits are inconsistent")
    if not 0 < settings["mvn_required_fraction"] <= 1:
        raise ValueError("mvn_required_fraction must be in (0,1]")


def select_residues(protein, rows, settings):
    atom_list = [atom for atom in atoms(protein["pdb_path"])
                 if atom["chain"] == protein["chain_id"]]
    if not atom_list:
        raise ValueError(f"Missing chain {protein['chain_id']} in {protein['pdb_path']}")
    rows = sorted(rows, key=lambda row: int(row["sequence_index"]))
    if [int(row["sequence_index"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Non-contiguous PeSTo sequence indices: {protein['protein_id']}")
    by_key = defaultdict(list)
    for atom in atom_list:
        by_key[(atom["resid"], atom["icode"])].append(atom)
    mapping = {(int(row["residue_number"]), row["insertion_code"]): int(row["sequence_index"])
               for row in rows}
    if len(mapping) != len(rows) or set(mapping) != set(by_key):
        raise ValueError(f"PeSTo/PDB residue keys disagree: {protein['protein_id']}")
    hd_start, offset = int(protein["hd_start"]), int(protein["sequence_offset"])
    audit = []
    eligible = []
    pre_hd = []
    for row in rows:
        key = (int(row["residue_number"]), row["insertion_code"])
        probability = float(row["p_protein"])
        plddt = float(row["mean_atom_plddt"])
        pdb_plddt = float(np.mean([atom["bfactor"] for atom in by_key[key]]))
        if abs(plddt - pdb_plddt) > settings["plddt_consistency_tolerance"]:
            raise ValueError(f"pLDDT mismatch: {protein['protein_id']} residue {key}")
        if any(atom["aa"] != row["amino_acid"] for atom in by_key[key]):
            raise ValueError(f"PeSTo/PDB sequence mismatch: {protein['protein_id']} residue {key}")
        docking_resid = int(row["sequence_index"])
        before = docking_resid + offset < hd_start
        item = dict(row, protein_id=protein["protein_id"], docking_resid=docking_resid,
                    original_sequence_index=docking_resid + offset, hd_start=hd_start,
                    before_homeodomain=before, nearest_active_angstrom="",
                    selection="excluded", reason="below_thresholds")
        audit.append(item)
        if before:
            pre_hd.append(docking_resid)
        if before and probability >= settings["active_probability"] and plddt >= settings["active_plddt"]:
            eligible.append(item)
        elif not before:
            item["reason"] = "at_or_after_homeodomain"

    eligible.sort(key=lambda row: (-float(row["p_protein"]), -float(row["mean_atom_plddt"]),
                                   int(row["docking_resid"])))
    active_rows = eligible[:settings["max_active_residues"]]
    active = sorted(int(row["docking_resid"]) for row in active_rows)
    active_set = set(active)
    for row in audit:
        if int(row["docking_resid"]) in active_set:
            row["selection"], row["reason"] = "active", "strict_active_thresholds"
        elif row in eligible:
            row["reason"] = "active_cap"

    active_xyz = np.asarray([atom["xyz"] for atom in atom_list if atom["heavy"] and
                             mapping[(atom["resid"], atom["icode"])] in active_set])
    passive = []
    for row in audit:
        if row["selection"] == "active" or not row["before_homeodomain"]:
            continue
        key = (int(row["residue_number"]), row["insertion_code"])
        distance = None
        if len(active_xyz):
            xyz = np.asarray([atom["xyz"] for atom in by_key[key] if atom["heavy"]])
            distance = float(np.sqrt(((xyz[:, None] - active_xyz[None, :]) ** 2).sum(axis=2).min()))
            row["nearest_active_angstrom"] = distance
        threshold_ok = (float(row["p_protein"]) >= settings["passive_probability"] and
                        float(row["mean_atom_plddt"]) >= settings["passive_plddt"])
        if settings["passive_mode"] == "all_pre_hd":
            selected = threshold_ok
            reason = "confident_pre_hd_candidate"
        else:
            selected = threshold_ok and distance is not None and distance <= settings["passive_radius_angstrom"]
            reason = "threshold_and_active_neighbor"
        if selected:
            row["selection"], row["reason"] = "passive", reason
            passive.append(int(row["docking_resid"]))
    candidate = sorted(set(active + passive))
    dockable = len(active) >= settings["min_active_residues"] and bool(candidate)
    return audit, {"active": active, "passive": passive, "candidate": candidate,
                   "pre_hd": pre_hd,
                   "dockable": dockable, "length": len(rows)}, atom_list, mapping


def pair_restraints(selection_a, selection_b, settings):
    if not selection_a["dockable"] or not selection_b["dockable"]:
        return [], 0
    offset_b = selection_a["length"]
    anchors = []
    target_key = "pre_hd" if settings["mvn_target_mode"] == "all_pre_hd" else "candidate"
    target_b = [offset_b + residue for residue in selection_b[target_key]]
    target_a = selection_a[target_key]
    anchors.extend([[residue, target_b] for residue in selection_a["active"]])
    anchors.extend([[offset_b + residue, target_a] for residue in selection_b["active"]])
    required = max(1, min(len(anchors), math.ceil(len(anchors) * settings["mvn_required_fraction"])))
    return anchors, required


def run_input_preparation(config, force=False):
    metadata = proteins(config)
    settings = config["01_input_preparation"]
    validate_settings(settings)
    inputs = [config.inputs["proteins"], config.inputs["pesto"],
              *[row["pdb_path"] for row in metadata.values()]]

    def work(out):
        from scripts.docking.common import read_tsv

        pesto_rows = read_tsv(config.inputs["pesto"],
                              ["structure_id", "chain_id", "residue_number", "insertion_code",
                               "sequence_index", "amino_acid", "p_protein", "mean_atom_plddt"])
        grouped = defaultdict(list)
        for row in pesto_rows:
            grouped[(row["structure_id"], row["chain_id"])].append(row)
        selections, audits, protein_rows, artifacts = {}, [], [], []
        monomer_dir = out / "pair_inputs" / "monomers"
        for protein_id, protein in sorted(metadata.items()):
            key = (protein["structure_id"], protein["chain_id"])
            if not grouped[key]:
                raise ValueError(f"No PeSTo rows for {protein_id}")
            audit, selection, atom_list, mapping = select_residues(protein, grouped[key], settings)
            selections[protein_id] = selection
            audits.extend(audit)
            monomer = monomer_dir / f"{protein_id}.pdb"
            atomic_text(monomer, normalize_pdb(atom_list, mapping, "A"))
            artifacts.append(monomer)
            protein_rows.append({**protein, "pdb_path": str(monomer.resolve()),
                                 "sequence_length": selection["length"],
                                 "active_count": len(selection["active"]),
                                 "passive_count": len(selection["passive"]),
                                 "pre_hd_count": len(selection["pre_hd"]),
                                 "active_residues": json.dumps(selection["active"]),
                                 "passive_residues": json.dumps(selection["passive"]),
                                 "candidate_residues": json.dumps(selection["candidate"]),
                                 "pre_hd_residues": json.dumps(selection["pre_hd"]),
                                 "dockable": selection["dockable"]})

        pair_rows, restraint_rows = [], []
        for pair in pairs(config):
            a, b = pair["protein_a"], pair["protein_b"]
            anchors, required = pair_restraints(selections[a], selections[b], settings)
            dockable = bool(anchors)
            reason = "ready" if dockable else "one_or_both_proteins_lack_strict_active_residues"
            pair_rows.append({**pair,
                              "hd_type_a": metadata[a]["hd_type"], "hd_type_b": metadata[b]["hd_type"],
                              "allele_a": metadata[a]["allele"], "allele_b": metadata[b]["allele"],
                              "sublocus_a": metadata[a]["sublocus"], "sublocus_b": metadata[b]["sublocus"],
                              "length_a": selections[a]["length"], "length_b": selections[b]["length"],
                              "dockable": dockable, "status_reason": reason})
            restraint_rows.append({"pair_index": pair["pair_index"], "pair_id": pair["pair_id"],
                                   "protein_a": a, "protein_b": b,
                                   "mvn_anchors": json.dumps(anchors),
                                   "mvn_required": required,
                                   "restraint_count": len(anchors),
                                   "distance_threshold_angstrom": settings["restraint_distance_angstrom"]})

        paths = {
            "proteins": out / "manifests" / "proteins.tsv",
            "pairs": out / "manifests" / "pairs.tsv",
            "audit": out / "audit_tables" / "residues.tsv",
            "protein_restraints": out / "restraints" / "protein_restraints.tsv",
            "pair_restraints": out / "restraints" / "pair_restraints.tsv",
        }
        write_tsv(paths["proteins"], protein_rows)
        write_tsv(paths["pairs"], pair_rows)
        write_tsv(paths["audit"], audits)
        write_tsv(paths["protein_restraints"], protein_rows,
                  ["protein_id", "hd_type", "allele", "sublocus", "sequence_length",
                   "pre_hd_count", "active_count", "passive_count", "pre_hd_residues",
                   "active_residues", "passive_residues", "candidate_residues", "dockable"])
        write_tsv(paths["pair_restraints"], restraint_rows)
        return [*artifacts, *paths.values()]

    run_stage(config, "01_input_preparation", inputs, work, force=force)
