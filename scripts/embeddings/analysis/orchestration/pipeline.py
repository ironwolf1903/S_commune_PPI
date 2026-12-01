"""Named pooled embedding analyses: cluster, diagnose, then visualize."""
import argparse
import logging
from pathlib import Path

from scripts.embeddings.analysis.shared.config import load_config
from scripts.embeddings.analysis.clustering.pipeline import run as execute_run
from scripts.embeddings.analysis.shared.common import write_json


def run(config, stage="all", names=None):
    selected = list(names) if names else [name for name, item in config["runs"].items() if item["enabled"]]
    unknown = set(selected) - set(config["runs"])
    if unknown:
        raise ValueError(f"Unknown runs: {sorted(unknown)}")
    if not selected:
        raise ValueError("No analysis runs selected")
    for name in selected:
        item = config["runs"][name]
        logging.info("Run %s: view=%s, space=%s, stage=%s", name, item["embedding_view"], item["space"]["method"], stage)
        execute_run(item, stage)
    root = Path(config["output_dir"])
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    write_json({"stage": stage, "completed_runs": selected, "config_path": config["config_path"]},
               metadata / "latest_invocation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", "cluster", "plot"], default="all")
    parser.add_argument("--run", action="append", help="Named run; repeat to select several. Omit for all enabled runs.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(args.config), args.stage, args.run)


if __name__ == "__main__":
    main()
