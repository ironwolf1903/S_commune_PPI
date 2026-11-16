"""PRODIGY helpers executed inside each docking pair transaction."""
from __future__ import annotations
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

from ..core.common import number, read_json, read_tsv, write_json
from scripts.docking.scoring import delta_g_to_pkd


def choose_models(rows, settings):
    rows = sorted(rows, key=lambda r: (number(r["haddock_score"]), r["model_path"]))
    if settings["selection"] == "top_clusters":
        rows = [r for r in rows
                if 1 <= number(r.get("cluster_rank"), float("inf")) <= settings["top_clusters"]
                and 1 <= number(r.get("model_cluster_rank"), float("inf")) <= settings["models_per_cluster"]]
    elif settings["selection"] != "top_models":
        raise ValueError("affinity.selection must be top_models or top_clusters")
    return rows[:settings["top_n"]]


def evaluate_pair(config, pair, models, workdir):
    """Run native prodigyprotein and return compact model rows plus a summary."""
    settings = config["02_docking"]["affinity"]
    selected = choose_models(models, settings)
    if not selected:
        raise ValueError("No docking models selected for affinity")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    request = workdir / "request.json"
    write_json(request, {"output_dir": str(workdir), "models": selected,
                         "params": settings["params"], "ncores": settings["ncores"]})
    with (workdir / "prodigy.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "scripts.docking.hdockking.stages.affinity_worker", str(request)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    table = workdir / "0_prodigyprotein/prodigyprotein.tsv"
    raw = read_tsv(table, ["structure", "score"])
    mapping = read_json(workdir / "model_mapping.json")
    if len(raw) != len(selected) or {r["structure"] for r in raw} != set(mapping):
        raise ValueError("PRODIGY result identity/count mismatch")
    results = []
    for row in raw:
        dg = number(row["score"])
        if not math.isfinite(dg):
            raise ValueError(f"PRODIGY returned non-finite affinity for {row['structure']}")
        results.append({"pair_id": pair["pair_id"], "model_path": mapping[row["structure"]],
                        "delta_g": dg, "pkd": delta_g_to_pkd(dg, settings["params"]["temperature"]),
                        "temperature_c": settings["params"]["temperature"],
                        "affinity_kind": "PRODIGY_prediction"})
    dgs, pkds = [r["delta_g"] for r in results], [r["pkd"] for r in results]
    summary = {"pair_id": pair["pair_id"], "affinity_status": "completed",
               "affinity_models": len(results), "affinity_requested_top_n": settings["top_n"],
               "affinity_selection": settings["selection"], "delta_g_best": min(dgs),
               "delta_g_median": float(np.median(dgs)), "pkd_best": max(pkds),
               "pkd_median": float(np.median(pkds)), "delta_g_std": float(np.std(dgs)),
               "pkd_definition": "-log10(Kd/M)", "affinity_kind": "PRODIGY_prediction"}
    return summary, results
