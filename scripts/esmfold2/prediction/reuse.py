"""Validated cross-run reuse; QC/SAE settings never change a folding identity."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from ..common import digest, file_sha, load_manifest, save_json, target_directory
from ..structures import read_chains


def folding_signature(config, sequence_sha256, seed):
    model = {key: value for key, value in config["model"].items() if key not in {"directory", "seeds"}}
    if model.get("esmc_transformer_engine") is None:
        model.pop("esmc_transformer_engine", None)
    return digest({"model": model, "sequence_sha256": sequence_sha256, "seed": seed})


def reuse_predictions(manifest, root, targets):
    """Only import checked monomer samples from authentic pipeline manifests."""
    from .predict import run_root, sample_fingerprint, valid_sample
    from .capture import cache_directory, save_capture, valid_capture
    index = {}
    capture_index = {}
    roots = [Path(manifest["config"]["output"]["directory"]),
             *map(Path, manifest["config"]["execution"].get("reuse_from", []))]
    for old_root in sorted(set(roots)):
        for path in sorted((old_root / "manifests").glob("*/manifest.json")):
            try:
                old = load_manifest(path, verify_code=False)
                if old["fingerprint"] == manifest["fingerprint"]:
                    continue
                previous_run = run_root(old)
                for target in old["targets"]:
                    if valid_capture(previous_run, target, manifest["config"]):
                        capture_index.setdefault(target["sequence_sha256"],
                                                 cache_directory(previous_run, target))
                    for seed in old["config"]["model"]["seeds"]:
                        sample = target_directory(previous_run, target) / f"seed_{seed}"
                        if valid_sample(sample, sample_fingerprint(old, target, seed)):
                            key = folding_signature(old["config"], target["sequence_sha256"], seed)
                            index.setdefault(key, (sample, old["fingerprint"]))
            except (OSError, ValueError, KeyError):
                continue
    reused = 0
    for target in targets:
        if (manifest["config"].get("sae", {}).get("enabled", False)
                and not valid_capture(root, target, manifest["config"])
                and target["sequence_sha256"] in capture_index):
            source = capture_index[target["sequence_sha256"]]
            with np.load(source / "layer60.npz", allow_pickle=False) as saved:
                save_capture(root, target, manifest["config"], saved["embeddings"], source=str(source))
        for seed in manifest["config"]["model"]["seeds"]:
            destination = target_directory(root, target) / f"seed_{seed}"
            if valid_sample(destination, sample_fingerprint(manifest, target, seed)):
                continue
            key = folding_signature(manifest["config"], target["sequence_sha256"], seed)
            if key not in index:
                continue
            source, old_fingerprint = index[key]
            observed = [(c[0], c[1]) for c in read_chains((source / "model.cif").read_text())]
            expected = [(c["chain_id"], c["sequence"]) for c in target.get(
                "chains", [{"chain_id": "A", "sequence": target["sequence"]}])]
            if observed != expected:
                raise ValueError(f"Reusable structure sequence mismatch: {source}")
            destination.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination) as temporary:
                for name in ["model.cif", "confidence.npz"]:
                    copied = Path(temporary) / name
                    shutil.copyfile(source / name, copied)
                    copied.replace(destination / name)
            metrics = json.loads((source / "metrics.json").read_text())
            metrics.update(protein_id=target["protein_id"],
                           sample_fingerprint=sample_fingerprint(manifest, target, seed),
                           reused_from=str(source), reused_manifest=old_fingerprint,
                           folding_signature=key)
            # Re-check copied files; never trust a source modified during copy.
            if any(file_sha(destination / name) != sha for name, sha in metrics["files"].items()):
                raise ValueError(f"Reusable prediction changed during copying: {source}")
            save_json(destination / "metrics.json", metrics)
            save_json(destination / "status.json", {"state": "success", "seed": seed, "reused_from": str(source)})
            reused += 1
    return reused
