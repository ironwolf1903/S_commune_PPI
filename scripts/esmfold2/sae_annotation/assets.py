"""Pinned local-only SAE and feature dictionary; no downloads on workers."""
import json
from pathlib import Path

from ..common import file_sha, save_json

MODEL = "biohub/ESMC-6B-sae-layer60-k64-codebook16384"
ANNOTATIONS = "biohub/ESMC-SAE-Features"


def install(config):
    from huggingface_hub import snapshot_download
    root = Path(config["directory"])
    snapshot_download(MODEL, revision=config["model_revision"],
                      allow_patterns=["config.json", "layer_60.safetensors", "README.md"],
                      local_dir=root / "weights")
    snapshot_download(ANNOTATIONS, repo_type="dataset", revision=config["annotations_revision"],
                      allow_patterns=["uniref90_feature_table.parquet", "README.md"],
                      local_dir=root / "annotations")
    files = ["weights/config.json", "weights/layer_60.safetensors",
             "annotations/uniref90_feature_table.parquet"]
    save_json(root / "installation.json", {
        "model": MODEL, "model_revision": config["model_revision"],
        "annotations": ANNOTATIONS, "annotations_revision": config["annotations_revision"],
        "files": {name: file_sha(root / name) for name in files},
    })
    validate(config)
    print(root / "installation.json")


def validate(config):
    root = Path(config["directory"])
    record = json.loads((root / "installation.json").read_text())
    for key, expected in [("model", MODEL), ("annotations", ANNOTATIONS),
                          ("model_revision", config["model_revision"]),
                          ("annotations_revision", config["annotations_revision"])]:
        if record.get(key) != expected:
            raise ValueError(f"SAE installation mismatch: {key}")
    expected_files = {"weights/config.json", "weights/layer_60.safetensors",
                      "annotations/uniref90_feature_table.parquet"}
    if set(record["files"]) != expected_files:
        raise ValueError("Incomplete SAE installation inventory")
    for name, sha in record["files"].items():
        if file_sha(root / name) != sha:
            raise ValueError(f"SAE asset checksum mismatch: {name}")
    params = json.loads((root / "weights/config.json").read_text())
    for key, expected in [("d_model", 2560), ("codebook_dim", 16384), ("k", 64),
                          ("available_layers", [60])]:
        if params.get(key) != expected:
            raise ValueError(f"Incompatible SAE checkpoint: {key}")
    if params.get("use_residual_update_instead_of_states", False):
        raise ValueError("Expected hidden states, not residual updates")
    return record
