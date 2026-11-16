"""Command-line interface for the four-stage ColabDock pilot."""
import argparse
import logging
import os
from pathlib import Path

from scripts.docking.common import read_tsv, sha256
from .core import Config, STAGES, proteins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all", "validate", "collect", "slurm"])
    parser.add_argument("--config", default="configs/docking/colabdock/pipeline.yaml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair-id")
    group.add_argument("--pair-index", type=int)
    group.add_argument("--batch-file")
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--with-setup", action="store_true")
    parser.add_argument("--allow-local-gpu", action="store_true")
    args = parser.parse_args()
    config = Config(args.config)
    if bool(args.batch_file) != (args.batch_index is not None):
        parser.error("--batch-file and --batch-index must be used together")
    if any([args.pair_id, args.pair_index is not None, args.batch_file]) and args.stage != "02_prediction":
        parser.error("Pair selection applies only to 02_prediction")
    if args.submit and args.stage != "slurm":
        parser.error("--submit applies only to slurm")
    if args.collect_only and args.stage != "02_prediction":
        parser.error("--collect-only applies only to 02_prediction")
    indices = None
    if args.batch_file:
        matches = [row for row in read_tsv(args.batch_file)
                   if int(row["batch_index"]) == args.batch_index]
        if len(matches) != 1:
            raise ValueError("Unknown prediction batch")
        row = matches[0]
        if row["protein_table_sha256"] != sha256(config.inputs["proteins"]):
            raise ValueError("Pilot protein table changed after the array manifest was created")
        indices = [int(value) for value in row["pair_indices"].split(",")]

    suffix = args.pair_id or (str(args.pair_index) if args.pair_index is not None else
                              f"batch_{args.batch_index}" if args.batch_file else
                              "collector" if args.collect_only else "all")
    log_dir = config.root / "logs" / args.stage
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / f"{suffix}.log")])
    if args.stage == "slurm":
        from .slurm import plan
        plan(config, submit=args.submit, with_setup=args.with_setup,
             force_prediction=args.force)
        return
    if args.stage == "validate":
        metadata = proteins(config)
        for path in [*config.inputs.values(), *config.stage_files.values()]:
            if not path.is_file():
                raise ValueError(f"Required file is missing: {path}")
        for row in metadata.values():
            if not Path(row["pdb_path"]).is_file():
                raise ValueError(f"Protein structure is missing: {row['pdb_path']}")
        logging.info("Validated %d A-alpha proteins and %d unordered pairs",
                     len(metadata), len(metadata) * (len(metadata) + 1) // 2)
        return
    if args.stage == "collect":
        from .prediction import collect_prediction
        collect_prediction(config, force=args.force)
        return

    prediction_requested = args.stage in {"02_prediction", "all"} and not args.collect_only
    if prediction_requested and not args.allow_local_gpu and not os.environ.get("SLURM_JOB_ID"):
        parser.error("Prediction is GPU work. Submit with the Slurm planner, or explicitly use --allow-local-gpu")
    selected = STAGES if args.stage == "all" else [args.stage]
    for stage in selected:
        if stage == "02_prediction" and args.collect_only:
            from .prediction import collect_prediction
            collect_prediction(config, force=args.force)
        elif stage == "02_prediction":
            from .prediction import collect_prediction, run_prediction
            run_prediction(config, pair_id=args.pair_id, pair_index=args.pair_index,
                           indices=indices, force=args.force)
            if args.stage == "all":
                collect_prediction(config, force=args.force)
        elif stage == "01_input_preparation":
            from .preparation import run_input_preparation
            run_input_preparation(config, force=args.force)
        elif stage == "03_scoring":
            from .scoring import run_scoring
            run_scoring(config, force=args.force)
        else:
            from .analysis import run_analysis
            run_analysis(config, force=args.force)
        logging.info("Finished %s", stage)
