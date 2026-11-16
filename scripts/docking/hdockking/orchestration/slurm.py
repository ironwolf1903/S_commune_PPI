"""Build or submit preprocessing → docking → labeled descriptive analysis."""
from pathlib import Path
import shlex
import subprocess

from ..core.common import completed, digest, manifest, now, pairs, proteins, sha256, write_json, write_tsv
from ..stages.docking import pair_signature


def scheduler_args(settings):
    args = ["sbatch", "--parsable", "--mail-type=NONE"]
    for key, flag in [("cluster", "--clusters"), ("partition", "--partition"),
                      ("qos", "--qos"), ("account", "--account")]:
        if settings.get(key):
            args.append(f"{flag}={settings[key]}")
    return args


def resource_args(resource):
    return [f"--cpus-per-task={resource['cpus']}", f"--mem={resource['memory']}",
            f"--time={resource['time']}"]


def plan(config, submit=False, with_setup=False):
    repo = Path(__file__).resolve().parents[4]
    scheduler = config["slurm"]
    docking = config["02_docking"]
    resources = config.stage_slurm
    per_pair = max([docking["general"]["ncores"], docking["affinity"]["ncores"],
                    *[module.get("params", {}).get("ncores", 1)
                      for module in docking["modules"]]])
    required = docking["pair_workers"] * per_pair
    if resources["02_docking"]["cpus"] < required:
        raise ValueError("02_docking CPUs are below pair_workers × maximum per-pair workers")
    matrix = list(pairs(proteins(config)))
    try:
        prepared = manifest(config)
    except (ValueError, OSError):
        prepared = None
    if prepared is not None:
        dockable = [row for row in prepared if row["dockable"].lower() == "true"]
        matrix = [row for row in dockable
                  if not completed(config.stage("02_docking") / row["pair_id"],
                                   pair_signature(config, row))]
        print(f"# docking resume: {len(dockable) - len(matrix)} verified pairs reused; "
              f"{len(matrix)} pairs queued", flush=True)
    indices = [int(row["pair_index"]) for row in matrix]
    array = docking["array"]
    if not indices:
        batches = []
        batch_file = None
        print("# docking resume: no unfinished pairs; skip array and refresh downstream stages", flush=True)
    elif not array["enabled"]:
        batches = [{"batch_index": 0, "pair_indices": ",".join(map(str, indices)),
                    "protein_table_sha256": sha256(config.inputs["proteins"])}]
    else:
        size = array["pairs_per_task"]
        batches = [{"batch_index": i // size, "pair_indices": ",".join(map(str, indices[i:i + size])),
                    "protein_table_sha256": sha256(config.inputs["proteins"])}
                   for i in range(0, len(indices), size)]
    # Content-address the immutable batch assignment. A dry-run followed by a
    # real submission therefore references the same folder instead of creating
    # duplicate manifests.
    if batches:
        batch_dir = config.root / "submissions" / ("batches_" + digest(batches)[:12])
        batch_file = batch_dir / "docking_batches.tsv"
        write_tsv(batch_file, batches)
    log_dir = config.root / "logs/slurm"
    log_dir.mkdir(parents=True, exist_ok=True)
    base = scheduler_args(scheduler)
    jobs, commands = {}, []

    def dispatch(name, script, resource, dependency=None, extra=(), array_spec=None):
        command = [*base, *resource_args(resource), f"--chdir={repo}",
                   f"--output={log_dir}/{name}_%A_%a.out" if array_spec else
                   f"--output={log_dir}/{name}_%j.out"]
        if array_spec:
            command.append(f"--array={array_spec}")
        if dependency:
            command.append(f"--dependency={dependency}")
        command += [str(script), str(config.path), *map(str, extra)]
        print(shlex.join(command), flush=True)
        if submit:
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                details = (result.stderr or result.stdout or "no scheduler diagnostic").strip()
                raise RuntimeError(f"Slurm rejected {name}: {details}")
            job_id = result.stdout.strip().split(";")[0]
            if not job_id.isdigit():
                raise ValueError(f"Unexpected sbatch job ID: {result.stdout}")
        else:
            job_id = "JOB_" + name
        jobs[name] = job_id
        commands.append({"stage": name, "job_id": job_id, "command": command})
        if submit:
            write_json(config.root / "submissions/latest.json",
                       {"time": now(), "config": str(config.path), "jobs": commands,
                        "batch_file": str(batch_file) if batch_file else None})
        return job_id

    previous = None
    if with_setup:
        previous = dispatch("setup_environment", repo / "scripts/docking/hdockking/environment/setup_environment.sh",
                            {"cpus": 2, "memory": "4G", "time": "01:00:00"})
    pre = dispatch("01_preprocessing", repo / "scripts/docking/hdockking/01_preprocessing/run_preprocessing.sh",
                   resources["01_preprocessing"], f"afterok:{previous}" if previous else None)
    if batches:
        spec = (f"0-{len(batches) - 1}%{array['max_concurrent_tasks']}" if array["enabled"] else None)
        dock = dispatch("02_docking", repo / "scripts/docking/hdockking/02_docking/run_docking.sh",
                        resources["02_docking"], f"afterok:{pre}", [batch_file], spec)
        collector_dependency = f"afterany:{dock}"
    else:
        collector_dependency = f"afterok:{pre}"
    collector = dispatch("02_docking_collect", repo / "scripts/docking/hdockking/02_docking/run_collect.sh",
                         resources["02_docking"]["collector"], collector_dependency)
    analysis = dispatch("03_analysis", repo / "scripts/docking/hdockking/03_analysis/run_analysis.sh",
                        resources["03_analysis"], f"afterok:{collector}")
    return commands
