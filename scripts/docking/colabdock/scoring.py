"""Stage 03: interface geometry and PRODIGY scoring for ranked models."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from scripts.docking.common import finish, number, read_json, read_tsv, write_tsv
from scripts.docking.scoring import delta_g_to_pkd
from scripts.docking.structure import atoms
from .core import prediction_pair_directory, require_stage, run_stage


def interface_geometry(path, cutoff):
    atom_list = [atom for atom in atoms(path) if atom["heavy"] and atom["chain"] in {"A", "B"}]
    by_chain = {chain: [atom for atom in atom_list if atom["chain"] == chain] for chain in "AB"}
    if any(not values for values in by_chain.values()):
        raise ValueError(f"Model lacks protein chains A/B: {path}")
    trees = {chain: cKDTree([atom["xyz"] for atom in values]) for chain, values in by_chain.items()}
    pairs = {(by_chain["A"][i]["resid"], by_chain["B"][j]["resid"])
             for i, neighbors in enumerate(trees["A"].query_ball_tree(trees["B"], cutoff))
             for j in neighbors}
    interface = {"A": {a for a, _ in pairs}, "B": {b for _, b in pairs}}
    values = [atom["bfactor"] for chain in "AB" for atom in by_chain[chain]
              if atom["resid"] in interface[chain]]
    return {"contact_count": len(pairs),
            "interface_residue_count": sum(map(len, interface.values())),
            "interface_plddt_mean": float(np.mean(values)) if values else float("nan")}


def restraint_geometry(path, anchors, length_a, threshold):
    residues = {}
    residue_order = {"A": [], "B": []}
    for atom in atoms(path):
        if atom["chain"] not in {"A", "B"}:
            continue
        key = (atom["chain"], atom["resid"], atom["icode"])
        if key not in residues:
            residue_order[atom["chain"]].append(key)
            residues[key] = []
        residues[key].append(atom)

    representatives = {}
    for chain in "AB":
        for local_index, key in enumerate(residue_order[chain], 1):
            values = residues[key]
            preferred = [atom for atom in values if atom["name"] == "CB"] or [
                atom for atom in values if atom["name"] == "CA"]
            if preferred:
                representatives[(chain, local_index)] = np.asarray(preferred[0]["xyz"])

    if len(residue_order["A"]) != length_a:
        raise ValueError(
            f"Chain A length mismatch in {path}: expected {length_a}, "
            f"found {len(residue_order['A'])}"
        )

    def coordinate(index):
        key = ("A", index) if index <= length_a else ("B", index - length_a)
        try:
            return representatives[key]
        except KeyError:
            raise ValueError(
                f"Restraint index {index} is absent from {path}; "
                f"chain lengths are A={len(residue_order['A'])}, B={len(residue_order['B'])}"
            ) from None

    errors, distances = [], []
    for anchor, candidates in anchors:
        origin = coordinate(int(anchor))
        distance = min(float(np.linalg.norm(origin - coordinate(int(candidate)))) for candidate in candidates)
        distances.append(distance)
        errors.append(max(0.0, distance - threshold))
    return {"restraint_satisfied_geometry": sum(error == 0 for error in errors),
            "restraint_count_geometry": len(errors),
            "restraint_distance_mean": float(np.mean(distances)) if distances else float("nan"),
            "restraint_error_mean": float(np.mean(errors)) if errors else float("nan"),
            "restraint_error_max": max(errors, default=float("nan"))}


def buried_surface_area(path):
    """Return SASA(A)+SASA(B)-SASA(AB) with Biopython's Shrake-Rupley."""
    from Bio.PDB import PDBIO, PDBParser, Select
    from Bio.PDB.SASA import ShrakeRupley
    import tempfile

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(path))
    calculator = ShrakeRupley()
    calculator.compute(structure, level="R")
    complex_sasa = sum(residue.sasa for residue in structure.get_residues())

    class ChainSelect(Select):
        def __init__(self, chain):
            self.chain = chain

        def accept_chain(self, chain):
            return chain.id == self.chain

    isolated = 0.0
    with tempfile.TemporaryDirectory(prefix="colabdock_bsa_") as temporary:
        for chain in "AB":
            target = Path(temporary) / f"{chain}.pdb"
            writer = PDBIO()
            writer.set_structure(structure)
            writer.save(str(target), ChainSelect(chain))
            monomer = parser.get_structure(chain, str(target))
            calculator.compute(monomer, level="R")
            isolated += sum(residue.sasa for residue in monomer.get_residues())
    return isolated - complex_sasa


def prodigy(path, settings):
    command = [settings["prodigy_command"], str(path), "--selection", "A", "B",
               "--temperature", str(settings["temperature_c"]),
               "--distance-cutoff", str(settings["prodigy_distance_cutoff_angstrom"]),
               "--acc-threshold", str(settings["prodigy_accessibility_cutoff"]), "--quiet"]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    try:
        delta_g = float(result.stdout.strip().split()[-1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"Cannot parse PRODIGY output for {path}: {result.stdout!r}") from error
    return delta_g, delta_g_to_pkd(delta_g, settings["temperature_c"])


def score_model(row, pair, restraint, settings):
    path = Path(row["model_path"])
    geometry = interface_geometry(path, settings["contact_cutoff_angstrom"])
    anchors = json.loads(restraint["mvn_anchors"])
    restraint_metrics = restraint_geometry(path, anchors, int(pair["length_a"]),
                                            float(restraint["distance_threshold_angstrom"]))
    delta_g, pkd = prodigy(path, settings)
    try:
        bsa = buried_surface_area(path)
    except Exception:
        bsa = float("nan")
    return {**row, **geometry, **restraint_metrics, "buried_surface_area": bsa,
            "delta_g": delta_g, "pkd": pkd, "temperature_c": settings["temperature_c"],
            "affinity_kind": "PRODIGY_prediction"}


def summarize_pair(pair, rows):
    def values(key):
        return [number(row[key]) for row in rows if math.isfinite(number(row[key]))]

    delta_g, pkd = values("delta_g"), values("pkd")
    best = min(rows, key=lambda row: number(row["delta_g"]))
    result = {**pair, "scoring_status": "completed", "scored_models": len(rows),
              "representative_model_rank": best["model_rank"],
              "representative_model_path": best["model_path"],
              "delta_g_best": min(delta_g), "delta_g_median": float(np.median(delta_g)),
              "delta_g_std": float(np.std(delta_g)), "pkd_best": max(pkd),
              "pkd_median": float(np.median(pkd)), "pkd_std": float(np.std(pkd))}
    for key in ["iptm", "restraint_satisfaction_fraction", "interface_plddt_mean",
                "contact_count", "interface_residue_count", "buried_surface_area",
                "restraint_error_mean", "restraint_error_max"]:
        metric = values(key)
        result[f"{key}_best"] = max(metric) if metric and key not in {"restraint_error_mean", "restraint_error_max"} else min(metric) if metric else ""
        result[f"{key}_median"] = float(np.median(metric)) if metric else ""
    return result


def run_scoring(config, force=False):
    require_stage(config, "02_prediction")
    prediction = config.stage("02_prediction")
    pair_rows = read_tsv(prediction / "manifests" / "prediction_status.tsv", ["pair_id", "prediction_status"])
    model_rows = read_tsv(prediction / "manifests" / "model_metrics.tsv", ["pair_id", "model_path", "model_rank"])
    restraints = {row["pair_id"]: row for row in read_tsv(
        config.stage("01_input_preparation") / "restraints" / "pair_restraints.tsv")}
    inputs = [prediction / "complete.json", config.stage("01_input_preparation") / "restraints" / "pair_restraints.tsv"]
    settings = config["03_scoring"]

    def work(out):
        models_by_pair = {}
        for row in model_rows:
            models_by_pair.setdefault(row["pair_id"], []).append(row)
        scored, summaries = [], []
        for pair in pair_rows:
            if pair["prediction_status"] != "completed":
                summaries.append({**pair, "scoring_status": pair["prediction_status"], "scored_models": 0})
                continue
            candidates = sorted(models_by_pair[pair["pair_id"]], key=lambda row: int(row["model_rank"]))[
                :settings["top_models"]]
            with ThreadPoolExecutor(max_workers=min(settings["workers"], len(candidates))) as executor:
                rows = list(executor.map(lambda row: score_model(
                    row, pair, restraints[pair["pair_id"]], settings), candidates))
            scored.extend(rows)
            summaries.append(summarize_pair(pair, rows))
        model_path = out / "model_tables" / "model_metrics.tsv"
        pair_path = out / "pair_tables" / "pair_metrics.tsv"
        write_tsv(model_path, scored, [
            "pair_id", "protein_a", "protein_b", "model_rank", "model_path", "iptm",
            "satisfied_restraints", "total_restraints", "restraint_satisfaction_fraction",
            "contact_count", "interface_residue_count", "interface_plddt_mean",
            "restraint_satisfied_geometry", "restraint_count_geometry", "restraint_distance_mean",
            "restraint_error_mean", "restraint_error_max", "buried_surface_area",
            "delta_g", "pkd", "temperature_c", "affinity_kind"])
        write_tsv(pair_path, summaries)

        if settings["cleanup"]["enabled"]:
            scored_by_pair = defaultdict(list)
            for row in scored:
                scored_by_pair[row["pair_id"]].append(row)
            for summary in summaries:
                if summary["scoring_status"] != "completed":
                    continue
                pair_id = summary["pair_id"]
                keep_count = int(settings["cleanup"]["retain_models_per_pair"])
                retained_rows = sorted(scored_by_pair[pair_id], key=lambda row: number(row["delta_g"]))[:keep_count]
                keep_ranks = {int(row["model_rank"]) for row in retained_rows}
                pair_dir = prediction_pair_directory(config, pair_id)
                for model in models_by_pair[pair_id]:
                    if int(model["model_rank"]) not in keep_ranks:
                        Path(model["model_path"]).unlink(missing_ok=True)
                receipt = read_json(pair_dir / "complete.json")
                native = prediction / "metrics" / pair_id[5:7] / f"{pair_id}.tsv"
                log = config.root / "logs" / "02_prediction" / "pairs" / pair_id[5:7] / f"{pair_id}.log.gz"
                retained = [native, log, *[row["model_path"] for row in retained_rows]]
                finish(pair_dir, receipt["signature"], retained)
        return [model_path, pair_path]

    run_stage(config, "03_scoring", inputs, work, force=force)
