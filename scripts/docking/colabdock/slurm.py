"""Create or submit a dependency-linked Slurm plan for ColabDock."""
from pathlib import Path
import shlex
import subprocess

from scripts.docking.common import completed, digest, now, sha256, write_json, write_tsv
from .core import proteins, prediction_pair_directory, prediction_signature
from .prediction import prepared_tables


def resource_args(resource):
    result = [f"--cpus-per-task={resource['cpus']}", f"--mem={resource['memory']}",
              f"--time={resource['time']}"]
    for key, flag in [("partition", "--partition"), ("qos", "--qos"),
                      ("gres", "--gres")]:
        if resource.get(key):
            result.append(f"{flag}={resource[key]}")
    return result


def plan(config, submit=False, with_setup=False, force_prediction=False):
    repo = Path(__file__).resolve().parents[3]
    base = ["sbatch", "--parsable", "--mail-type=NONE"]
    for key, flag in [("cluster", "--clusters"), ("account", "--account")]:
        if config["slurm"].get(key):
            base.append(f"{flag}={config['slurm'][key]}")
    resources = config.stage_slurm
    settings = config["02_prediction"]
    try:
        pair_rows, restraints, protein_rows = prepared_tables(config)
        queued = []
        for pair in pair_rows:
            if pair["dockable"].lower() != "true":
                continue
            prepared = [config.stage("01_input_preparation") / "manifests" / "pairs.tsv",
                        config.stage("01_input_preparation") / "restraints" / "pair_restraints.tsv",
                        Path(protein_rows[pair["protein_a"]]["pdb_path"]),
                        Path(protein_rows[pair["protein_b"]]["pdb_path"])]
            signature = prediction_signature(config, pair, prepared)
            if force_prediction or not completed(prediction_pair_directory(config, pair["pair_id"]), signature):
                queued.append(pair)
        action = "forced regeneration" if force_prediction else "prediction resume"
        print(f"# {action}: {len(pair_rows) - len(queued)} blocked or verified pairs excluded; "
              f"{len(queued)} pairs queued", flush=True)
    except (OSError, ValueError):
        metadata = proteins(config)
        from scripts.docking.common import unordered_pairs
        queued = list(unordered_pairs(metadata))
        print("# preparation has not completed; planning all pilot pairs", flush=True)
    size = settings["array"]["pairs_per_task"]
    indices = [int(row["pair_index"]) for row in queued]
    batches = [{"batch_index": offset // size,
                "pair_indices": ",".join(map(str, indices[offset:offset + size])),
                "protein_table_sha256": sha256(config.inputs["proteins"])}
               for offset in range(0, len(indices), size)]
    batch_file = None
    if batches:
        batch_dir = config.root / "submissions" / ("batches_" + digest(batches)[:12])
        batch_file = batch_dir / "prediction_batches.tsv"
        write_tsv(batch_file, batches)
    jobs, commands = {}, []

    def dispatch(name, script, resource, dependency=None, extra=(), array=None):
        log_dir = config.root / "logs" / name / "slurm"
        log_dir.mkdir(parents=True, exist_ok=True)
        command = [*base, *resource_args(resource), f"--chdir={repo}",
                   f"--output={log_dir}/%A_%a.out" if array else f"--output={log_dir}/%j.out"]
        if array:
            command.append(f"--array={array}")
        if dependency:
            command.append(f"--dependency={dependency}")
        command += [str(script), str(config.path), *map(str, extra)]
        print(shlex.join(command), flush=True)
        if submit:
            response = subprocess.run(command, text=True, capture_output=True, check=True)
            job_id = response.stdout.strip().split(";")[0]
            if not job_id.isdigit():
                raise ValueError(f"Unexpected sbatch job ID: {response.stdout}")
        else:
            job_id = "JOB_" + name
        jobs[name] = job_id
        commands.append({"stage": name, "job_id": job_id, "command": command})
        return job_id

    scripts = repo / "scripts" / "docking" / "colabdock"
    previous = None
    if with_setup:
        previous = dispatch("setup_colabdock", scripts / "environment" / "setup_environment.sh",
                            {"cpus": 4, "memory": "8G", "time": "02:00:00",
                             "partition": "lrz-cpu", "qos": "cpu"})
    prepared = dispatch("01_input_preparation", scripts / "01_input_preparation" / "run_input_preparation.sh",
                        resources["01_input_preparation"], f"afterok:{previous}" if previous else None)
    if batches:
        array = f"0-{len(batches) - 1}%{settings['array']['max_concurrent_tasks']}"
        predicted = dispatch("02_prediction", scripts / "02_prediction" / "run_prediction.sh",
                             resources["02_prediction"], f"afterok:{prepared}",
                             [batch_file, "force" if force_prediction else "resume"], array)
        dependency = f"afterany:{predicted}"
    else:
        dependency = f"afterok:{prepared}"
    collected = dispatch("02_prediction_collect", scripts / "02_prediction" / "run_collect.sh",
                         resources["02_prediction"]["collector"], dependency)
    scored = dispatch("03_scoring", scripts / "03_scoring" / "run_scoring.sh",
                      resources["03_scoring"], f"afterok:{collected}")
    dispatch("04_analysis", scripts / "04_analysis" / "run_analysis.sh",
             resources["04_analysis"], f"afterok:{scored}")
    record = {"time": now(), "submitted": submit, "config": str(config.path),
              "force_prediction": force_prediction,
              "batch_file": str(batch_file) if batch_file else None, "jobs": commands}
    write_json(config.root / "submissions" / ("latest.json" if submit else "latest_plan.json"), record)
    return commands
