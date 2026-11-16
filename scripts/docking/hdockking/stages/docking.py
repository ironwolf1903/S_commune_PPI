"""Stage 02: pair-isolated docking, scoring, affinity, compaction, and collection."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from ..core.common import (LOG, atomic_text, completed, digest, finish, lock, manifest, now,
                           read_json, read_tsv, require_receipt, run_stage, select_pairs, sha256,
                           write_json, write_tsv)


PAIR_RESULT_SCHEMA = 1


def cfg_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (str, list, int, float)):
        return json.dumps(value)
    raise ValueError(f"Unsupported HADDOCK parameter: {value!r}")


def render_section(name, params):
    if not re.fullmatch(r"[A-Za-z0-9_.]+", name):
        raise ValueError(f"Invalid HADDOCK section: {name}")
    text = [f"\n[{name}]\n"]
    for key, value in params.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+", key):
            raise ValueError(f"Invalid HADDOCK parameter name: {key}")
        if not isinstance(value, dict):
            text.append(f"{key} = {cfg_value(value)}\n")
    for key, value in params.items():
        if isinstance(value, dict):
            text.append(render_section(f"{name}.{key}", value))
    return "".join(text)


def render_recipe(config, pair, run_dir):
    settings = config["02_docking"]
    general = dict(settings["general"])
    if general.get("mode") != "local":
        raise ValueError("Use mode: local; the pipeline manages pair and Slurm-array concurrency")
    cpus = int(general["ncores"])
    if cpus < 1 or cpus > int(os.environ.get("SLURM_CPUS_PER_TASK", cpus)):
        raise ValueError("HADDOCK ncores exceeds the Slurm CPU allocation")
    general.update(run_dir=str(run_dir), molecules=[pair["molecule_a"], pair["molecule_b"]])
    modules = settings["modules"]
    names = [m["name"] for m in modules]
    if names[0] != "topoaa" or names[-1] != "caprieval" or not any(n.startswith("clust") for n in names):
        raise ValueError("Docking recipe must start with topoaa, include clustering, and finish with caprieval")
    text = "".join(f"{key} = {cfg_value(value)}\n" for key, value in general.items())
    for module in modules:
        params = dict(module.get("params", {}))
        if params.get("mode", "local") != "local":
            raise ValueError("Module execution must remain local inside the allocation")
        if int(params.get("ncores", cpus)) > int(os.environ.get("SLURM_CPUS_PER_TASK", cpus)):
            raise ValueError(f"Module {module['name']} requests more CPUs than allocated")
        if module["name"] in settings["restraint_modules"]:
            params["ambig_fname"] = pair["air_path"]
        text += render_section(module["name"], params)
    return text


def module_dirs(run_dir):
    return sorted((p for p in Path(run_dir).glob("[0-9]*_*")
                   if p.is_dir() and re.match(r"^\d+_", p.name)),
                  key=lambda p: int(p.name.split("_", 1)[0]))


def capri_table(run_dir):
    tables = [p / "capri_ss.tsv" for p in module_dirs(run_dir)
              if p.name.endswith("_caprieval") and (p / "capri_ss.tsv").is_file()]
    if not tables:
        raise ValueError(f"No completed CAPRI table in {run_dir}")
    return tables[-1]


def model_path(table, value):
    path = Path(value)
    if not path.is_absolute():
        path = Path(table).parent / path
    path = path.resolve()
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    raise ValueError(f"CAPRI model is missing: {path}")


def validate_run(config, run_dir):
    final_index = len(config["02_docking"]["modules"]) - 1
    candidates = [p for p in module_dirs(run_dir) if int(p.name.split("_")[0]) == final_index]
    if len(candidates) != 1:
        raise ValueError("Final configured HADDOCK module has not completed")
    final = candidates[0]
    table = final / "capri_ss.tsv"
    rows = read_tsv(table, ["model", "score"])
    if not rows or not (final / "io.json").is_file():
        raise ValueError("Empty/incomplete final HADDOCK output")
    models = [model_path(table, r["model"]) for r in rows]
    result = [table, final / "io.json", *models]
    if (final / "capri_clt.tsv").is_file():
        result.append(final / "capri_clt.tsv")
    return result


def next_restart(run_dir):
    dirs = module_dirs(run_dir)
    for expected, folder in enumerate(dirs):
        if int(folder.name.split("_")[0]) != expected or not (folder / "io.json").is_file():
            return expected
    return max(0, len(dirs) - 1)


def pair_result_settings(config):
    """Return settings that can change a successful pair's scientific result.

    Scheduler concurrency, CPU allocation, cleanup of failed attempts, and a
    HADDOCK module's missing-output tolerance only decide how work is executed
    or whether a partially successful ensemble may continue. They do not alter
    structures that were produced successfully. Excluding these controls lets
    a cancelled run resume after an operational policy change without marking
    completed pair results as stale.
    """
    settings = copy.deepcopy(config["02_docking"])
    settings.pop("array", None)
    settings.pop("pair_workers", None)
    for key in ["mode", "ncores", "max_cpus", "clean", "postprocess"]:
        settings.get("general", {}).pop(key, None)
    for module in settings.get("modules", []):
        for key in ["mode", "ncores", "tolerance"]:
            module.get("params", {}).pop(key, None)
    settings.get("affinity", {}).pop("ncores", None)
    settings.get("cleanup", {}).pop("cleanup_failed_attempts", None)
    return settings


def pair_code_hash():
    """Hash code that creates or interprets a completed pair result."""
    stage_dir = Path(__file__).resolve().parent
    package_dir = stage_dir.parent
    paths = [Path(__file__).resolve(), stage_dir / "scoring.py", stage_dir / "affinity.py",
             stage_dir / "affinity_worker.py", package_dir / "core/structure.py"]
    return digest({str(path.relative_to(package_dir)): sha256(path) for path in paths})


def pair_signature(config, pair):
    candidates = [pair["air_path"], pair["molecule_a"], pair["molecule_b"]]
    # A preprocessing-blocked pair intentionally has no AIR file.  Its full
    # manifest row still enters the signature, so changing the block reason or
    # restraint selection invalidates the receipt without hashing a non-file.
    files = [path for path in candidates if Path(path).is_file()]
    return digest({"schema": PAIR_RESULT_SCHEMA, "stage": "02_docking_pair",
                   "settings": pair_result_settings(config), "code": pair_code_hash(),
                   "pair": dict(pair),
                   "files": {str(Path(path)): sha256(path) for path in sorted(map(Path, files))}})


def _gzip_copy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rb") as handle, gzip.open(destination, "wb") as target:
        shutil.copyfileobj(handle, target)


def _compact_success(config, pair, out, attempt, recipe, summary, models, affinity_rows,
                     clusters, contacts):
    cleanup = config["02_docking"]["cleanup"]
    shutil.copyfile(recipe, out / "workflow.cfg")
    artifacts = [out / "workflow.cfg"]
    if cleanup["retain_compressed_logs"]:
        for source, name in [(attempt / "haddock.log", "haddock.log.gz"),
                             (attempt / "affinity/prodigy.log", "prodigy.log.gz")]:
            if source.is_file():
                _gzip_copy(source, out / name)
                artifacts.append(out / name)
    retained = {}
    for rank, row in enumerate(models[:int(cleanup["retain_top_models"])], 1):
        destination = out / "retained_models" / f"model_{rank:03d}.pdb.gz"
        _gzip_copy(row["model_path"], destination)
        retained[row["model_path"]] = str(destination)
        artifacts.append(destination)
    affinity_by_path = {r["model_path"]: r for r in affinity_rows}
    compact_models = []
    for row in models:
        source = row["model_path"]
        record = dict(row, source_model=Path(source).name,
                      retained_model_path=retained.get(source, ""))
        record.update({k: v for k, v in affinity_by_path.get(source, {}).items()
                       if k not in {"pair_id", "model_path"}})
        if cleanup["enabled"]:
            record.pop("model_path", None)
        compact_models.append(record)
    write_tsv(out / "models.tsv", compact_models)
    write_tsv(out / "clusters.tsv", clusters,
              list(dict.fromkeys(k for row in clusters for k in row)) or
              ["pair_id", "cluster_id", "cluster_rank", "n", "score"])
    write_tsv(out / "contact_frequencies.tsv", contacts,
              ["pair_id", "residue_a", "residue_b", "model_count", "models_evaluated", "frequency"])
    write_tsv(out / "pair_metrics.tsv", [summary])
    versions = read_json(attempt / "affinity/versions.json")
    write_json(out / "provenance.json", {"pair_id": pair["pair_id"], "completed_at": now(),
               "software": versions, "cleanup": cleanup, "attempt_name": attempt.name})
    artifacts += [out / "models.tsv", out / "clusters.tsv", out / "contact_frequencies.tsv",
                  out / "pair_metrics.tsv", out / "provenance.json"]
    if cleanup["enabled"]:
        shutil.rmtree(attempt)
    return artifacts


def run_pair(config, pair, force=False, prepare_only=False):
    from .affinity import evaluate_pair
    from .scoring import extract_pair

    out = config.stage("02_docking") / pair["pair_id"]
    signature = pair_signature(config, pair)
    with lock(out):
        status = {"pair_id": pair["pair_id"], "updated_at": now()}
        if not force and completed(out, signature):
            LOG.info("%s: skip completed pair transaction", pair["pair_id"])
            return
        (out / "complete.json").unlink(missing_ok=True)
        if pair["dockable"].lower() != "true":
            summary = {"pair_id": pair["pair_id"], "docking_status": "blocked",
                       "scoring_status": "blocked", "affinity_status": "blocked",
                       "error": pair["block_reason"]}
            write_tsv(out / "pair_metrics.tsv", [summary])
            write_json(out / "provenance.json", {"pair_id": pair["pair_id"], "blocked_at": now()})
            finish(out, signature, [out / "pair_metrics.tsv", out / "provenance.json"])
            write_json(out / "status.json", dict(status, status="blocked", error=pair["block_reason"]))
            return
        state_path = out / "state.json"
        state = read_json(state_path) if state_path.exists() else {}
        if state.get("signature") != signature or force or not Path(state.get("attempt", "")).is_dir():
            attempts = out / "attempts"
            attempts.mkdir(exist_ok=True)
            # Successful cleanup removes attempt directories, so count from
            # persistent state as well as any directories that remain.
            prior_name = Path(state.get("attempt", "attempt_0000")).name
            try:
                prior_number = int(prior_name.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                prior_number = 0
            directory_numbers = []
            for candidate in attempts.glob("attempt_[0-9][0-9][0-9][0-9]"):
                try:
                    directory_numbers.append(int(candidate.name.rsplit("_", 1)[1]))
                except ValueError:
                    continue
            attempt_number = max([prior_number, *directory_numbers], default=0) + 1
            attempt = attempts / f"attempt_{attempt_number:04d}"
            attempt.mkdir()
            state = {"signature": signature, "attempt": str(attempt),
                     "attempt_number": attempt_number,
                     "run_dir": str(attempt / "run"), "created_at": now()}
            write_json(state_path, state)
        attempt, run_dir = Path(state["attempt"]), Path(state["run_dir"])
        recipe = attempt / "workflow.cfg"
        atomic_text(recipe, render_recipe(config, pair, run_dir))
        if prepare_only:
            write_json(out / "status.json", dict(status, status="prepared", attempt=str(attempt)))
            return
        write_json(out / "status.json", dict(status, status="running", phase="docking", attempt=str(attempt)))
        command = [*config["02_docking"]["command"], str(recipe)]
        if run_dir.exists():
            try:
                validate_run(config, run_dir)
            except (ValueError, OSError):
                command += ["--restart", str(next_restart(run_dir))]
            else:
                command = None
        try:
            if command:
                write_json(attempt / "execution.json", {"command": command, "time": now(),
                           "job_id": os.environ.get("SLURM_JOB_ID"),
                           "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")})
                with (attempt / "haddock.log").open("a") as log:
                    log.write(f"\n{now()} command={shlex.join(command)}\n")
                    log.flush()
                    subprocess.run(command, cwd=attempt, stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_run(config, run_dir)
            write_json(out / "status.json", dict(status, status="running", phase="scoring", attempt=str(attempt)))
            score_summary, models, clusters, contacts = extract_pair(config, pair, capri_table(run_dir), attempt / "metrics")
            write_json(out / "status.json", dict(status, status="running", phase="affinity", attempt=str(attempt)))
            affinity_summary, affinity_rows = evaluate_pair(config, pair, models, attempt / "affinity")
            summary = {"pair_id": pair["pair_id"], "docking_status": "completed",
                       **{k: v for k, v in score_summary.items() if k != "pair_id"},
                       **{k: v for k, v in affinity_summary.items() if k != "pair_id"}}
            artifacts = _compact_success(config, pair, out, attempt, recipe, summary, models,
                                         affinity_rows, clusters, contacts)
            finish(out, signature, artifacts)
            write_json(out / "status.json", dict(status, status="completed", phase="complete",
                                                  cleanup_enabled=config["02_docking"]["cleanup"]["enabled"]))
        except Exception as error:
            write_json(out / "status.json", dict(status, status="failed", error=str(error),
                                                  attempt=str(attempt)))
            if config["02_docking"]["cleanup"]["cleanup_failed_attempts"] and attempt.exists():
                shutil.rmtree(attempt)
            raise


def collect_docking(config, force=False):
    pairs, inputs = collection_inputs(config)

    def work(out):
        summaries, models, clusters, contacts, statuses, failures = [], [], [], [], [], []
        for pair in pairs:
            folder = out / pair["pair_id"]
            status_path = folder / "status.json"
            status = read_json(status_path) if status_path.exists() else {
                "status": "blocked" if pair["dockable"].lower() != "true" else "not_started",
                "error": pair.get("block_reason", "")}
            state = status["status"]
            valid = completed(folder, pair_signature(config, pair))
            if valid:
                pair_summaries = read_tsv(folder / "pair_metrics.tsv")
                summaries.extend(pair_summaries)
                state = pair_summaries[0].get("docking_status", "completed")
                status["error"] = ""
                if (folder / "models.tsv").is_file():
                    models.extend(read_tsv(folder / "models.tsv"))
                    clusters.extend(read_tsv(folder / "clusters.tsv"))
                    contacts.extend(read_tsv(folder / "contact_frequencies.tsv"))
            elif pair["dockable"].lower() != "true":
                state = "blocked"
                status["error"] = pair.get("block_reason", "insufficient_active_residues")
                summaries.append({"pair_id": pair["pair_id"], "docking_status": "blocked",
                                  "scoring_status": "blocked", "affinity_status": "blocked",
                                  "error": status["error"]})
            else:
                summaries.append({"pair_id": pair["pair_id"], "docking_status": state,
                                  "scoring_status": state, "affinity_status": state})
                failures.append({"pair_id": pair["pair_id"], "status": state,
                                 "error": status.get("error", "incomplete_pair_transaction")})
            statuses.append({"pair_id": pair["pair_id"], "status": state,
                             "error": status.get("error", ""), "receipt_valid": valid,
                             "updated_at": status.get("updated_at", "")})
        write_tsv(out / "pair_metrics.tsv", summaries)
        write_tsv(out / "models.tsv", models,
                  list(dict.fromkeys(k for row in models for k in row)) or
                  ["pair_id", "model", "haddock_score", "model_rank"])
        write_tsv(out / "clusters.tsv", clusters,
                  list(dict.fromkeys(k for row in clusters for k in row)) or
                  ["pair_id", "cluster_id", "cluster_rank", "n", "score"])
        write_tsv(out / "contact_frequencies.tsv", contacts,
                  ["pair_id", "residue_a", "residue_b", "model_count", "models_evaluated", "frequency"])
        write_tsv(out / "status.tsv", statuses)
        write_tsv(out / "failures.tsv", failures, ["pair_id", "status", "error"])
        return [out / name for name in ["pair_metrics.tsv", "models.tsv", "clusters.tsv",
                                        "contact_frequencies.tsv", "status.tsv", "failures.tsv"]]

    run_stage(config, "02_docking", inputs, work, force=force, extra={"mode": "collector"})


def collection_inputs(config):
    pairs = manifest(config)
    inputs = [require_receipt(config.stage("01_preprocessing"))]
    for pair in pairs:
        folder = config.stage("02_docking") / pair["pair_id"]
        path = folder / ("complete.json" if (folder / "complete.json").is_file() else "status.json")
        if path.is_file():
            inputs.append(path)
    return pairs, inputs


def require_docking_collection(config):
    _, inputs = collection_inputs(config)
    receipt = require_receipt(config.stage("02_docking"))
    expected = config.signature("02_docking", inputs, extra={"mode": "collector"})
    if read_json(receipt)["signature"] != expected:
        raise ValueError("Pair state/configuration changed: rerun the 02_docking collector")
    return receipt


def run_docking(config, pair=None, index=None, force=False, prepare_only=False, indices=None):
    if not prepare_only:
        # A targeted retry must invalidate the previous aggregate before any
        # downstream stage can consume it.
        (config.stage("02_docking") / "complete.json").unlink(missing_ok=True)
    selected = select_pairs(manifest(config), pair, index, indices)
    rows = [row for row in selected if row["dockable"].lower() == "true"]
    blocked = len(selected) - len(rows)
    if blocked:
        LOG.info("Skipping %d preprocessing-blocked pairs; the collector records them without pair directories",
                 blocked)
    if not rows:
        return
    failures = []
    workers = min(config["02_docking"]["pair_workers"], max(1, len(rows)))
    per_pair = max([config["02_docking"]["general"]["ncores"],
                    config["02_docking"]["affinity"]["ncores"],
                    *[m.get("params", {}).get("ncores", 1) for m in config["02_docking"]["modules"]]])
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", workers * per_pair))
    if not prepare_only and workers * per_pair > allocated:
        raise ValueError("Concurrent pairs x HADDOCK ncores exceeds the Slurm CPU allocation")
    LOG.info("Processing %d pairs with %d concurrent pairs and %d HADDOCK workers per pair",
             len(rows), workers, per_pair)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_pair, config, row, force, prepare_only): row for row in rows}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                LOG.exception("Pair transaction failed for %s", futures[future]["pair_id"])
                failures.append(str(error))
    if failures:
        raise RuntimeError(f"{len(failures)} pair transactions failed; inspect pair status and compressed logs")
