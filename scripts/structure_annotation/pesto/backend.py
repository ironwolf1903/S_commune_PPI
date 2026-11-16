"""Adapter for upstream PeSTo i_v4_1; preserves original PDB residue identity."""

from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser
from Bio.Data.PDBData import protein_letters_3to1

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import StructureAnnotationError, sha256

CHANNELS = ("protein", "nucleic_acid", "ion", "ligand", "lipid")


def read_protein(path):
    """Encode heavy atoms in residue order, retaining keys independently of PeSTo."""
    structure = PDBParser(QUIET=True).get_structure(Path(path).stem, str(path))
    models = list(structure)
    if len(models) != 1 or len(list(models[0])) != 1:
        raise StructureAnnotationError(
            f"PeSTo stage expects a single-chain protein monomer: {path}"
        )
    features = {k: [] for k in ("xyz", "resid", "element", "resname", "name")}
    rows = []
    for index, residue in enumerate(models[0].get_residues(), 1):
        if (
            residue.id[0] != " "
            or residue.resname not in protein_letters_3to1
            or "CA" not in residue
        ):
            raise StructureAnnotationError(
                f"unsupported nonstandard/incomplete protein residue: {residue.full_id}"
            )
        atoms = [a for a in residue if a.element not in {"H", "D"}]
        if any(a.is_disordered() for a in atoms):
            raise StructureAnnotationError(
                "alternate atom locations are unsupported in standardized AF3 PDBs"
            )
        plddt = float(np.mean([a.bfactor for a in atoms]))
        if not 0 <= plddt <= 100:
            raise StructureAnnotationError(
                "input PDB must retain AF3 pLDDT in B-factors"
            )
        rows.append(
            dict(
                structure_id=Path(path).stem,
                chain_id=residue.parent.id,
                residue_number=residue.id[1],
                insertion_code=residue.id[2].strip(),
                sequence_index=index,
                amino_acid=protein_letters_3to1[residue.resname],
                mean_atom_plddt=plddt,
            )
        )
        for atom in atoms:
            features["xyz"].append(atom.coord)
            features["resid"].append(index)
            features["element"].append(atom.element)
            features["resname"].append(residue.resname)
            features["name"].append(atom.name)
    if not rows:
        raise StructureAnnotationError(f"empty protein: {path}")
    arrays = {k: np.asarray(v) for k, v in features.items()}
    if not np.isfinite(arrays["xyz"]).all():
        raise StructureAnnotationError("non-finite atom coordinates")
    return structure, rows, arrays


def code_fingerprint(config):
    repo, model = Path(config["repository"]), Path(config["model_dir"])
    paths = sorted(set((repo / "src").glob("*.py")) | set(model.glob("*.py")))
    if (
        not (repo / "src/data_encoding.py").is_file()
        or not (model / "config.py").is_file()
        or not (model / "model.py").is_file()
    ):
        raise StructureAnnotationError(
            "PeSTo repository/model not found; configure pesto.repository and pesto.model_dir"
        )
    return {
        "checkpoint": sha256(config["checkpoint"]),
        "code": {str(p): sha256(p) for p in paths},
    }


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PestoPredictor:
    """Follow upstream element-only encoding, 64-neighbor topology and sink collation."""

    def __init__(self, config):
        import torch

        self.torch = torch
        torch.set_num_threads(config["threads"])
        if config["device"] == "cuda" and not torch.cuda.is_available():
            raise StructureAnnotationError("CUDA requested but unavailable")
        self.device = torch.device(config["device"])
        repo = Path(config["repository"])
        model_dir = Path(config["model_dir"])
        sys.path.insert(0, str(repo))
        from src.data_encoding import (
            encode_structure,
            encode_features,
            extract_topology,
            categ_to_resnames,
        )
        from src.dataset import collate_batch_features

        cfg = _module("_pesto_saved_config", model_dir / "config.py")
        expected = [
            categ_to_resnames["protein"],
            categ_to_resnames["dna"] + categ_to_resnames["rna"],
            categ_to_resnames["ion"],
            categ_to_resnames["ligand"],
            categ_to_resnames["lipid"],
        ]
        if (
            cfg.config_data["r_types"] != expected
            or cfg.config_model["em"]["N0"] != 30
            or cfg.config_model["dm"]["N2"] != 5
        ):
            raise StructureAnnotationError(
                "adapter requires the five-channel, element-only i_v4_1 model"
            )
        self.model = _module("_pesto_saved_model", model_dir / "model.py").Model(
            cfg.config_model
        )
        self.model.load_state_dict(
            torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
        )
        self.model.eval().to(self.device)
        self.encode_structure = encode_structure
        self.encode_features = encode_features
        self.extract_topology = extract_topology
        self.collate = collate_batch_features

    def predict(self, features):
        torch = self.torch
        with torch.no_grad():
            X, M = self.encode_structure(features)
            q = self.encode_features(features)[0]
            neighbors, *_ = self.extract_topology(X, 64)
            packed = self.collate([[X, neighbors, q, M]])
            logits = self.model(*(v.to(self.device) for v in packed))
            return torch.sigmoid(logits).cpu().numpy()
