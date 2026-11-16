"""Stage 02: one-GPU-per-pair ColabDock inference with verified resume."""
from __future__ import annotations

import gzip
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from scripts.docking.common import (atomic_text, completed, finish, now, read_tsv, sha256,
                                    write_json, write_tsv)
from scripts.docking.structure import atoms, pdb_lines
from .core import (prediction_pair_directory, prediction_signature, require_stage,
                   run_stage)

LOG = logging.getLogger("colabdock")


def archive_runtime_log(source, target):
    """Preserve engine output for both successful and failed pair attempts."""
    source, target = Path(source), Path(target)
    if not source.is_file():
        return ""
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as handle, gzip.open(target, "wb") as compressed:
        shutil.copyfileobj(handle, compressed)
    lines = source.read_text(errors="replace").splitlines()
    return "\n".join(lines[-80:])


def prepared_tables(config):
    require_stage(config, "01_input_preparation")
    base = config.stage("01_input_preparation")
    pairs = read_tsv(base / "manifests" / "pairs.tsv", ["pair_index", "pair_id", "protein_a", "protein_b"])
    restraints = {row["pair_id"]: row for row in read_tsv(
        base / "restraints" / "pair_restraints.tsv", ["pair_id", "mvn_anchors", "mvn_required"])}
    proteins = {row["protein_id"]: row for row in read_tsv(
        base / "manifests" / "proteins.tsv", ["protein_id", "pdb_path", "sequence_length"])}
    return pairs, restraints, proteins


def select_pairs(rows, pair_id=None, pair_index=None, indices=None):
    if indices is not None:
        wanted = set(indices)
        selected = [row for row in rows if int(row["pair_index"]) in wanted]
        if len(selected) != len(wanted):
            raise ValueError("Prediction batch references an unknown pair index")
        return selected
    if pair_id is not None:
        selected = [row for row in rows if row["pair_id"] == pair_id]
    elif pair_index is not None:
        selected = [row for row in rows if int(row["pair_index"]) == pair_index]
    else:
        return rows
    if len(selected) != 1:
        raise ValueError("Expected exactly one selected pair")
    return selected


def complex_pdb(monomer_a, monomer_b):
    output = []
    for source, chain in [(monomer_a, "A"), (monomer_b, "B")]:
        for line in pdb_lines(source):
            if not line.startswith("ATOM  "):
                continue
            line = line.rstrip("\n").ljust(80)
            output.append(f"{line[:21]}{chain}{line[22:72]}{chain:<4}{line[76:]}\n")
        output.append("TER\n")
    return "".join(output) + "END\n"


def config_source(template, result_dir, model_dir, restraint, settings):
    anchors = json.loads(restraint["mvn_anchors"])
    mvn = [*anchors, int(restraint["mvn_required"])]
    values = {
        "save_path": str(result_dir), "template": str(template), "native": None,
        "chains": "A,B", "fixed_chains": None,
        "rest_1v1": None, "rest_1vN": None, "rest_MvN": mvn, "rest_rep": None,
        "res_thres": float(settings["restraint_distance_angstrom"]),
        "rep_thres": float(settings["repulsive_distance_angstrom"]),
        "crop_len": settings["crop_length"], "rounds": int(settings["rounds"]),
        "steps": int(settings["steps"]), "save_every_n_step": int(settings["save_every_n_step"]),
        "data_dir": str(model_dir), "bfloat": bool(settings["bfloat"]),
        "use_multimer": bool(settings["use_multimer"]), "seed": int(settings["seed"]),
    }
    return "import ml_collections\nconfig = ml_collections.ConfigDict(" + repr(values) + ")\n"


def parse_summary(path, pair_id, protein_a, protein_b, model_dir):
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith("pdb"):
        raise ValueError(f"Malformed ColabDock summary: {path}")
    header = lines[0].split("\t")
    rows = []
    for rank, line in enumerate(lines[1:], 1):
        values = line.split("\t")
        record = dict(zip(header, values))
        pdb_name = record["pdb"]
        source = Path(path).parent / pdb_name
        target = model_dir / f"rank_{rank}.pdb"
        shutil.copy2(source, target)
        chains = {atom["chain"] for atom in atoms(target)}
        if not {"A", "B"}.issubset(chains):
            raise ValueError(f"Ranked model lacks chains A/B: {target}")
        satisfied, total = record["# of satisfied restraints"].split("/", 1)
        rows.append({"pair_id": pair_id, "protein_a": protein_a, "protein_b": protein_b,
                     "model_rank": rank, "model_path": str(target.resolve()),
                     "iptm": float(record["iptm"]), "satisfied_restraints": int(satisfied),
                     "total_restraints": int(total),
                     "restraint_satisfaction_fraction": int(satisfied) / max(int(total), 1)})
    if len(rows) != 5:
        raise ValueError(f"Expected five ranked ColabDock models, found {len(rows)}")
    return rows


def run_pair(config, pair, restraint, proteins, force=False):
    settings = config["02_prediction"]
    pair_dir = prediction_pair_directory(config, pair["pair_id"])
    metric_path = config.stage("02_prediction") / "metrics" / pair["pair_id"][5:7] / f"{pair['pair_id']}.tsv"
    log_path = config.root / "logs" / "02_prediction" / "pairs" / pair["pair_id"][5:7] / f"{pair['pair_id']}.log.gz"
    prepared = [config.stage("01_input_preparation") / "manifests" / "pairs.tsv",
                config.stage("01_input_preparation") / "restraints" / "pair_restraints.tsv",
                Path(proteins[pair["protein_a"]]["pdb_path"]),
                Path(proteins[pair["protein_b"]]["pdb_path"])]
    signature = prediction_signature(config, pair, prepared)
    if not force and completed(pair_dir, signature):
        return "reused"
    if pair["dockable"].lower() != "true":
        return "blocked"
    colabdock_root = Path(os.environ.get("COLABDOCK_ROOT",
                                        Path(os.environ.get("CONDA_PREFIX", "")) / "opt" / "ColabDock"))
    main = colabdock_root / "main.py"
    if not main.is_file():
        raise ValueError(f"ColabDock source is missing: {main}")
    if not config.models["af2"].is_dir():
        raise ValueError(f"AF2 model directory is missing: {config.models['af2']}")
    pair_dir.mkdir(parents=True, exist_ok=True)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failure = config.stage("02_prediction") / "failures" / pair["pair_id"][5:7] / f"{pair['pair_id']}.json"
    failure.unlink(missing_ok=True)
    scratch_root = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    scratch = Path(tempfile.mkdtemp(prefix=f"colabdock_{pair['pair_id']}_", dir=scratch_root))
    raw_log = scratch / "colabdock.log"
    try:
        template = scratch / "template.pdb"
        atomic_text(template, complex_pdb(proteins[pair["protein_a"]]["pdb_path"],
                                          proteins[pair["protein_b"]]["pdb_path"]))
        result = scratch / "result"
        config_py = scratch / "config.py"
        atomic_text(config_py, config_source(template, result, config.models["af2"], restraint, settings))
        environment = dict(os.environ, PYTHONHASHSEED=str(settings["seed"]),
                           XLA_PYTHON_CLIENT_PREALLOCATE="false")
        with raw_log.open("w") as handle:
            subprocess.run([settings["python_command"], str(main), "--config", str(config_py)],
                           cwd=colabdock_root, env=environment, stdout=handle,
                           stderr=subprocess.STDOUT, check=True)
        rows = parse_summary(result / "docked" / "summary.txt", pair["pair_id"],
                             pair["protein_a"], pair["protein_b"], pair_dir)
        write_tsv(metric_path, rows)
        archive_runtime_log(raw_log, log_path)
        finish(pair_dir, signature, [metric_path, log_path, *[row["model_path"] for row in rows]])
        write_json(pair_dir / "status.json", {"status": "completed", "time": now()})
        return "completed"
    except Exception as error:
        log_tail = archive_runtime_log(raw_log, log_path)
        failure.parent.mkdir(parents=True, exist_ok=True)
        write_json(failure, {**pair, "status": "failed", "time": now(), "error": str(error),
                             "runtime_log": str(log_path.resolve()),
                             "runtime_log_tail": log_tail})
        write_json(pair_dir / "status.json", {"status": "failed", "time": now(), "error": str(error)})
        raise
    finally:
        if settings["cleanup"]["scratch"]:
            shutil.rmtree(scratch, ignore_errors=True)


def run_prediction(config, pair_id=None, pair_index=None, indices=None, force=False):
    pair_rows, restraints, protein_rows = prepared_tables(config)
    selected = select_pairs(pair_rows, pair_id, pair_index, indices)
    failures = []
    for pair in selected:
        try:
            run_pair(config, pair, restraints[pair["pair_id"]], protein_rows, force=force)
        except Exception as error:
            LOG.exception("Prediction failed for %s", pair["pair_id"])
            failures.append((pair["pair_id"], str(error)))
    if failures:
        summary = "; ".join(f"{pair_id}: {error}" for pair_id, error in failures)
        raise RuntimeError(f"{len(failures)}/{len(selected)} pair predictions failed: {summary}")


def collect_prediction(config, force=False):
    pair_rows, _, _ = prepared_tables(config)
    inputs = [config.stage("01_input_preparation") / "complete.json"]
    pair_state = []
    for pair in pair_rows:
        pair_id = pair["pair_id"]
        metric = config.stage("02_prediction") / "metrics" / pair_id[5:7] / f"{pair_id}.tsv"
        failure = config.stage("02_prediction") / "failures" / pair_id[5:7] / f"{pair_id}.json"
        if pair["dockable"].lower() != "true":
            pair_state.append((pair_id, "blocked", ""))
        elif metric.is_file() and (prediction_pair_directory(config, pair_id) / "complete.json").is_file():
            pair_state.append((pair_id, "completed", sha256(metric)))
        elif failure.is_file():
            pair_state.append((pair_id, "failed", sha256(failure)))
        else:
            pair_state.append((pair_id, "missing", ""))

    def work(out):
        statuses, metrics, failures = [], [], []
        for pair in pair_rows:
            pair_dir = prediction_pair_directory(config, pair["pair_id"])
            metric = out / "metrics" / pair["pair_id"][5:7] / f"{pair['pair_id']}.tsv"
            if pair["dockable"].lower() != "true":
                status = "blocked"
            elif (pair_dir / "complete.json").is_file() and metric.is_file():
                status = "completed"
                metrics.extend(read_tsv(metric))
            else:
                failure = out / "failures" / pair["pair_id"][5:7] / f"{pair['pair_id']}.json"
                status = "failed" if failure.is_file() else "missing"
                if failure.is_file():
                    failures.append(json.loads(failure.read_text()))
            statuses.append({**pair, "prediction_status": status})
        status_path = out / "manifests" / "prediction_status.tsv"
        metric_path = out / "manifests" / "model_metrics.tsv"
        failure_path = out / "manifests" / "failures.tsv"
        write_tsv(status_path, statuses)
        write_tsv(metric_path, metrics,
                  ["pair_id", "protein_a", "protein_b", "model_rank", "model_path", "iptm",
                   "satisfied_restraints", "total_restraints", "restraint_satisfaction_fraction"])
        write_tsv(failure_path, failures,
                  ["pair_index", "pair_id", "protein_a", "protein_b", "status", "time", "error"])
        return [status_path, metric_path, failure_path]

    run_stage(config, "02_prediction", inputs, work, force=force,
              extra={"collection": True, "pair_state": pair_state})
