"""Complex-specific confidence QC; no positive/negative classification."""
import json
import numpy as np

from ..common import lock, model_rank, save_json, target_directory, write_tsv
from ..prediction.predict import run_root, sample_fingerprint, valid_sample


def collect_complexes(manifest):
    from .qc import plot_target_quality
    root = run_root(manifest)
    rows, status = [], []
    with lock(root / "locks/qc.lock"):
        for target in manifest["targets"]:
            directory = target_directory(root, target)
            available = []
            for seed in manifest["config"]["model"]["seeds"]:
                sample = directory / f"seed_{seed}"
                valid = valid_sample(sample, sample_fingerprint(manifest, target, seed))
                status.append({"pair_id": target["protein_id"], "seed": seed,
                               "state": "success" if valid else "missing_or_invalid"})
                if valid:
                    available.append(json.loads((sample / "metrics.json").read_text()))
            if len(available) != len(manifest["config"]["model"]["seeds"]):
                from ..prediction.predict import retire_selection
                retire_selection(root, target)
                continue
            best = sorted(available, key=model_rank)[0]
            with np.load(directory / f"seed_{best['seed']}" / "confidence.npz") as archive:
                plot_target_quality(directory, target, archive["plddt"], archive["pae"],
                                    best, manifest["config"]["qc"])
            rows.append({**best, "pair_id": target["protein_id"], "expected_label": target.get("expected_label", "unknown"),
                         "evidence_basis": target.get("evidence_basis", ""),
                         "chain_A": target["chains"][0]["protein_id"],
                         "chain_B": target["chains"][1]["protein_id"]})
        write_tsv(root / "qc/tables/complexes.tsv", rows,
                  ["pair_id", "chain_A", "chain_B", "expected_label", "evidence_basis", "seed", "ptm", "iptm",
                   "mean_interchain_pae", "mean_plddt", "seconds", "peak_gpu_gb"])
        write_tsv(root / "qc/tables/sample_status.tsv", status, ["pair_id", "seed", "state"])
        complete = len(rows) == len(manifest["targets"])
        save_json(root / "qc/summary.json", {"expected_complexes": len(manifest["targets"]),
                                             "complete_complexes": len(rows), "complete": complete})
    return complete
