"""CLI for the three-stage HD docking pipeline."""
import argparse
import logging
from pathlib import Path

from ..core.common import Config, STAGES, proteins, read_tsv, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all", "validate", "collect", "slurm"])
    parser.add_argument("--config", default="configs/docking/hdockking/pipeline.yaml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair-id")
    group.add_argument("--pair-index", type=int)
    group.add_argument("--batch-file", help="Immutable array batch table")
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--collect-only", action="store_true",
                        help="Aggregate completed pair outputs without docking")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--submit", action="store_true",
                        help="Submit the printed Slurm plan; dry-run is the default")
    parser.add_argument("--with-setup", action="store_true")
    args = parser.parse_args()
    config = Config(args.config)
    selected = args.pair_id is not None or args.pair_index is not None or args.batch_file
    if selected and args.stage != "02_docking":
        parser.error("Pair selection applies only to 02_docking")
    if bool(args.batch_file) != (args.batch_index is not None):
        parser.error("--batch-file and --batch-index must be supplied together")
    if args.prepare_only and args.stage != "02_docking":
        parser.error("--prepare-only applies only to 02_docking")
    if args.collect_only and args.stage != "02_docking":
        parser.error("--collect-only applies only to 02_docking")
    if args.submit and args.stage != "slurm":
        parser.error("--submit applies only to slurm")
    indices = None
    if args.batch_file:
        batches = [r for r in read_tsv(args.batch_file) if int(r["batch_index"]) == args.batch_index]
        if len(batches) != 1:
            raise ValueError("Unknown docking batch")
        row = batches[0]
        if row["protein_table_sha256"] != sha256(config.inputs["proteins"]):
            raise ValueError("Protein table changed after docking batches were created")
        indices = [int(value) for value in row["pair_indices"].split(",")]
    logs = config.root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    suffix = args.pair_id or (str(args.pair_index) if args.pair_index is not None else
                              f"batch_{args.batch_index}" if args.batch_file else
                              "collector" if args.collect_only else "all")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(logs / f"{args.stage}_{suffix}.log")])
    logging.info("Stage=%s config=%s output=%s", args.stage, config.path, config.root)
    if args.stage == "slurm":
        from .slurm import plan
        plan(config, submit=args.submit, with_setup=args.with_setup)
        return
    if args.stage == "validate":
        from ..stages.preprocessing import validate_settings
        metadata = proteins(config)
        validate_settings(config["01_preprocessing"])
        for path in [*config.inputs.values(), *config.stage_files.values()]:
            if not path.is_file():
                raise ValueError(f"Input/configuration file missing: {path}")
        for row in metadata.values():
            if not Path(row["pdb_path"]).is_file():
                raise ValueError(f"Protein structure missing: {row['pdb_path']}")
        logging.info("Validated %d proteins, %d unordered pairs",
                     len(metadata), len(metadata) * (len(metadata) + 1) // 2)
        return
    if args.stage == "collect":
        from ..stages.docking import collect_docking
        collect_docking(config, force=args.force)
        return
    from ..stages.preprocessing import run_preprocessing
    from ..stages.docking import collect_docking, run_docking
    from ..stages.analysis import run_analysis
    functions = {"01_preprocessing": run_preprocessing, "02_docking": run_docking,
                 "03_analysis": run_analysis}
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "02_docking" and args.collect_only:
            collect_docking(config, force=args.force)
        else:
            kwargs = {"force": args.force}
            if stage == "02_docking":
                kwargs.update(pair=args.pair_id, index=args.pair_index, indices=indices,
                              prepare_only=args.prepare_only)
            functions[stage](config, **kwargs)
            if args.stage == "all" and stage == "02_docking":
                collect_docking(config, force=args.force)
        logging.info("Finished %s", stage)


if __name__ == "__main__":
    main()
