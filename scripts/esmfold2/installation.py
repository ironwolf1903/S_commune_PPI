"""Record/verify the Conda-hosted ESMFold2 installation and checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2] / "data/esmfold2/model"


def optimization_versions():
    versions = {}
    for name in ('triton', 'xformers', 'flash-attn'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def checkpoint_inventory(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if not config.get("esmc_config"):
        raise ValueError("This pipeline requires a checkpoint with bundled ESMC weights")
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    files = ["config.json", index_path.name, "ccd.pkl", *sorted(set(index["weight_map"].values()))]
    inventory = {}
    for name in files:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty checkpoint file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        inventory[name] = {"size": path.stat().st_size, "sha256": digest.hexdigest()}
    return inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    import torch
    from esm.models.esmfold2 import EsmFold2Model, ESMFold2InputBuilder  # noqa: F401
    data = {
        "optimizations": optimization_versions(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available_here": torch.cuda.is_available(),
        "esm": importlib.metadata.version("esm"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "esm_direct_url": json.loads(importlib.metadata.distribution("esm").read_text("direct_url.json")),
        "checkpoint": checkpoint_inventory(ROOT / "weights"),
    }
    if args.record:
        model_dir = ROOT / "weights"
        revisions = {
            (model_dir / ".cache/huggingface/download" / f"{name}.metadata").read_text().splitlines()[0]
            for name in data["checkpoint"]
        }
        if len(revisions) != 1:
            raise ValueError(f"Mixed checkpoint revisions: {revisions}")
        (model_dir / "pipeline_revision.json").write_text(
            json.dumps({"repository": "biohub/ESMFold2", "revision": revisions.pop()}, indent=2) + "\n"
        )
        (ROOT / "installation.json").write_text(json.dumps(data, indent=2) + "\n")
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
        (ROOT / "requirements.lock.txt").write_text(freeze)
    elif (ROOT / "installation.json").exists():
        previous = json.loads((ROOT / "installation.json").read_text())
        if previous["checkpoint"] != data["checkpoint"]:
            raise ValueError("Checkpoint checksum audit failed")
    print(json.dumps({k: v for k, v in data.items() if k != "checkpoint"}, indent=2))


if __name__ == "__main__":
    main()
