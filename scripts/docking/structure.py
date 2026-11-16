"""Shared PDB parsing and geometry for docking backends.

PeSTo PDB B-factors must never be interpreted as pLDDT.
"""
from __future__ import annotations
import gzip
from pathlib import Path
import re
import numpy as np

AA = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
              "ARNDCQEGHILKMFPSTWYV"))


def pdb_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return handle.readlines()


def atoms(path):
    result = []
    for line in pdb_lines(path):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[16:17] not in {" ", "A"}:
            continue
        chain = line[21:22].strip() or line[72:76].strip()
        result.append({"chain": chain, "resid": int(line[22:26]), "icode": line[26:27].strip(),
                       "name": line[12:16].strip(), "aa": AA.get(line[17:20], "X"),
                       "xyz": [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                       "bfactor": float(line[60:66]), "line": line,
                       "heavy": (line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]) not in {"H", "D"}})
    if not result:
        raise ValueError(f"No protein ATOM records: {path}")
    return result


def normalize_pdb(atom_list, residue_map, chain):
    lines = []
    for i, atom in enumerate(atom_list, 1):
        key = (atom["resid"], atom["icode"])
        if key not in residue_map:
            raise ValueError(f"Residue missing from PeSTo mapping: {key}")
        index = residue_map[key]
        if index > 9999 or i > 99999:
            raise ValueError("Legacy PDB numbering limit exceeded")
        line = atom["line"].rstrip().ljust(80)
        lines.append(f"{line[:6]}{i:5d}{line[11:16]} {line[17:21]}{chain}{index:4d} {line[27:72]}{chain:<4}{line[76:]}\n")
    return "".join(lines) + "TER\nEND\n"


def contacts_and_air(path, restraints, cutoff, air_upper, violation_tolerance):
    from scipy.spatial import cKDTree
    atom_list = atoms(path)
    chain_atoms = {c: [a for a in atom_list if a["chain"] == c] for c in "AB"}
    if any(not a for a in chain_atoms.values()):
        raise ValueError(f"Expected complex chains A and B in {path}")
    heavy = {c: [a for a in chain_atoms[c] if a["heavy"]] for c in "AB"}
    trees = {c: cKDTree([a["xyz"] for a in heavy[c]]) for c in "AB"}
    contacts = {(heavy['A'][i]['resid'], heavy['B'][j]['resid'])
                for i, neighbors in enumerate(trees['A'].query_ball_tree(trees['B'], cutoff)) for j in neighbors}
    distances = []
    for source, target in [("A", "B"), ("B", "A")]:
        target_resids = set(restraints[target]["active"] + restraints[target]["passive"])
        target_xyz = np.asarray([a["xyz"] for a in chain_atoms[target] if a["resid"] in target_resids])
        if not len(target_xyz):
            raise ValueError(f"Missing AIR target atoms: {path}")
        for resid in restraints[source]["active"]:
            source_xyz = np.asarray([a["xyz"] for a in chain_atoms[source] if a["resid"] == resid])
            if not len(source_xyz):
                raise ValueError(f"Missing AIR active residue {source}:{resid}: {path}")
            d2 = ((source_xyz[:, None, :] - target_xyz[None, :, :]) ** 2).sum(axis=2)
            effective = float(np.maximum(d2, 1e-12).astype(float).reshape(-1).__pow__(-3).sum() ** (-1 / 6))
            distances.append(max(0.0, effective - air_upper))
    return contacts, {"air_violation_count": sum(d > violation_tolerance for d in distances),
                      "air_violation_max": max(distances, default=0),
                      "air_restraint_count": len(distances)}


def energies(path):
    result = {}
    for line in pdb_lines(path):
        if not line.startswith("REMARK"):
            continue
        if "energies:" in line:
            values = [float(x) for x in line.split(":", 1)[1].strip().split(",")]
            if len(values) >= 8:
                result.update(zip(["total_energy", "bonds", "angles", "improper", "dihedral",
                                   "vdw", "elec", "air_energy"], values[:8]))
        for marker, key in [("Desolvation energy:", "desolv"), ("Buried Surface Area:", "bsa")]:
            if marker.lower() in line.lower():
                result[key] = float(line.rsplit(":", 1)[1].strip())
    return result
