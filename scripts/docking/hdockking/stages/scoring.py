"""Per-pair HADDOCK score, cluster, contact, and AIR geometry extraction."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import numpy as np

from ..core.common import number, read_json, read_tsv, write_tsv
from .docking import model_path
from ..core.structure import contacts_and_air, energies

METRICS = ["haddock_score", "vdw", "elec", "desolv", "air_energy", "bsa", "contact_count",
           "air_violation_count", "air_violation_max"]


def stats(values, prefix):
    values = np.asarray([number(x) for x in values], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {prefix + "_" + key: None for key in ["min", "max", "mean", "median", "std", "q25", "q75"]}
    return {prefix + "_" + key: float(value) for key, value in zip(
        ["min", "max", "mean", "median", "std", "q25", "q75"],
        [np.min(values), np.max(values), np.mean(values), np.median(values), np.std(values),
         np.quantile(values, .25), np.quantile(values, .75)])}


def extract_pair(config, pair, table, out):
    settings = config["02_docking"]["scoring"]
    rows = read_tsv(table, ["model", "score"])
    models = []
    for row in rows:
        if not math.isfinite(number(row["score"])):
            continue
        pdb = model_path(table, row["model"])
        values = energies(pdb)
        for src, dst in [("vdw", "vdw"), ("elec", "elec"), ("desolv", "desolv"), ("air", "air_energy"), ("bsa", "bsa")]:
            if math.isfinite(number(row.get(src))):
                values[dst] = number(row[src])
        models.append({"pair_id": pair["pair_id"], "model_path": str(pdb), "model": pdb.name,
                       "haddock_score": number(row["score"]), "cluster_id": row.get("cluster_id", ""),
                       "cluster_rank": number(row.get("cluster_ranking")),
                       "model_cluster_rank": number(row.get("model-cluster_ranking")),
                       **{k: values.get(k) for k in ["vdw", "elec", "desolv", "air_energy", "bsa"]}})
    models.sort(key=lambda r: (r["haddock_score"], r["model_path"]))
    if not models:
        raise ValueError("No finite HADDOCK scores")
    if len({r["model_path"] for r in models}) != len(models):
        raise ValueError("Duplicate model paths in CAPRI table")
    restraints = {c: read_json(config.stage("01_preprocessing") / "proteins" / pair[p] / "restraints.json")
                  for c, p in [("A", "protein_a"), ("B", "protein_b")]}
    contact_sets, contact_counts = [], Counter()
    top = models[:settings["top_models"]]
    for rank, row in enumerate(models, 1):
        row.update(model_rank=rank, geometry_computed=rank <= settings["top_models"])
        if row["geometry_computed"]:
            contacts, air = contacts_and_air(row["model_path"], restraints, settings["contact_cutoff_angstrom"],
                                            config["01_preprocessing"]["air_distance"] + config["01_preprocessing"]["air_upper"],
                                            settings["air_violation_tolerance_angstrom"])
            row.update(contact_count=len(contacts), **air)
            contact_sets.append(contacts)
            contact_counts.update(contacts)
    clusters = []
    clt_table = table.parent / "capri_clt.tsv"
    if clt_table.exists():
        for cluster in read_tsv(clt_table):
            # Missing cluster IDs denote unclustered models, never a real cluster.
            if cluster.get("cluster_id", "") in {"", "None", "nan", "-", "0"}:
                continue
            clusters.append({"pair_id": pair["pair_id"], **cluster})
    clusters.sort(key=lambda r: (number(r.get("cluster_rank"), float("inf")), number(r.get("score"), float("inf"))))
    summary = {"pair_id": pair["pair_id"], "scoring_status": "completed", "model_count": len(models),
               "top_model_count": len(top), "haddock_score_best": models[0]["haddock_score"],
               "best_model": models[0]["model"], "cluster_count": len(clusters),
               "largest_cluster_fraction": max([number(c.get("n"), 0) for c in clusters], default=0) / len(models)}
    if clusters:
        summary.update(best_cluster_rank=number(clusters[0].get("cluster_rank")),
                       best_cluster_size=number(clusters[0].get("n")), best_cluster_score=number(clusters[0].get("score")))
    for metric in METRICS:
        summary.update(stats([r.get(metric) for r in top], metric + "_top"))
        summary[metric + "_best_model"] = models[0].get(metric)
    summary.update(stats([r["haddock_score"] for r in models], "haddock_score_all"))
    jaccards = [len(a & b) / len(a | b) for i, a in enumerate(contact_sets) for b in contact_sets[i + 1:] if a | b]
    summary["contact_jaccard_mean"] = float(np.mean(jaccards)) if jaccards else None
    frequencies = [{"pair_id": pair["pair_id"], "residue_a": a, "residue_b": b,
                    "model_count": count, "models_evaluated": len(top), "frequency": count / len(top)}
                   for (a, b), count in sorted(contact_counts.items())]
    write_tsv(out / "models.tsv", models)
    write_tsv(out / "clusters.tsv", clusters, list(dict.fromkeys(k for c in clusters for k in c)) or ["pair_id", "cluster_id", "cluster_rank", "n", "score"])
    write_tsv(out / "contact_frequencies.tsv", frequencies, ["pair_id", "residue_a", "residue_b", "model_count", "models_evaluated", "frequency"])
    write_tsv(out / "pair_metrics.tsv", [summary])
    return summary, models, clusters, frequencies
