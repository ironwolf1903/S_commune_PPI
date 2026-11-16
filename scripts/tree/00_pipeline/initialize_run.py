#!/usr/bin/env python3
"""Initialize/archive only the configured named scientific tree output directory."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.tree.shared.common import load_config, output_root, write_json
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("tree_submitter", Path(__file__).with_name("submit_pipeline.py"))
submitter = module_from_spec(spec)
spec.loader.exec_module(submitter)


def initialize(config: dict) -> dict:
    submitter.validate_inputs(config)
    root = output_root(config)
    policy = config["execution"]["existing_output"]
    archived = None
    digest = submitter.config_digest(config)
    if root.exists() and any(root.iterdir()):
        if policy == "error":
            raise ValueError(f"Tree output exists: {root}; choose archive or resume explicitly")
        if policy == "archive":
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            destination = root.parent / "archive" / (root.name + "_" + stamp)
            destination.parent.mkdir(parents=True, exist_ok=True)
            root.rename(destination)
            archived = str(destination)
        elif policy == "resume":
            metadata = root / "provenance/initialization.json"
            if not metadata.is_file() or json.loads(metadata.read_text()).get("config_sha256") != digest:
                raise ValueError("Resume requires an existing run with identical resolved scientific configuration")
    root.mkdir(parents=True, exist_ok=True)
    provenance = root / "provenance"
    provenance.mkdir(exist_ok=True)
    (provenance / "config.resolved.yaml").write_text(yaml.safe_dump(submitter.public_config(config), sort_keys=False))
    summary = dict(config_sha256=digest, output_directory=str(root), archived_previous_output=archived,
        policy=policy, initialized_at=datetime.now(timezone.utc).isoformat())
    write_json(provenance / "initialization.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(initialize(load_config(args.config)), indent=2))
