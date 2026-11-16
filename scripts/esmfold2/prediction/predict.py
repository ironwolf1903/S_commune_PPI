"""Stage 02: one loaded native model per array task; resumable seeded folds."""
from __future__ import annotations

import gc
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from ..common import (INSTALLATION, atomic_text, digest, file_sha, finite_float,
                    load_manifest, lock, save_json)
from ..structures import ca_geometry, confidence_metrics, read_structure
from .capture import capture_during_fold, extract_without_folding, valid_capture
from .reuse import folding_signature, reuse_predictions


def run_root(manifest):
    return Path(manifest["config"]["output"]["directory"]) / "runs" / manifest["fingerprint"][:16]


def valid_sample(directory, fingerprint):
    try:
        data = json.loads((directory / "metrics.json").read_text())
        return data["sample_fingerprint"] == fingerprint and all(
            file_sha(directory / name) == sha for name, sha in data["files"].items()
        ) and set(data["files"]) == {"model.cif", "confidence.npz"}
    except (OSError, ValueError, KeyError):
        return False


def sample_fingerprint(manifest, target, seed):
    return digest([manifest["fingerprint"], target["protein_id"], target["sequence_sha256"], seed])


def retire_selection(root, target):
    """Do not leave an old representative published for an incomplete target."""
    directory = root / "predictions" / target["target_key"]
    files = [directory / "selection.json", root / "selected" / f"{target['target_key']}.cif"]
    existing = [path for path in files if path.exists()]
    if existing:
        archive = directory / "previous_selection" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive.mkdir(parents=True, exist_ok=True)
        for path in existing:
            path.rename(archive / path.name)


def validate_installation(config):
    """Quick immutable inventory check; full checksums recorded during install."""
    path = INSTALLATION / "installation.json"
    record = json.loads(path.read_text())
    commit = record["esm_direct_url"]["vcs_info"]["commit_id"]
    if commit != config["model"]["source_commit"]:
        raise ValueError("Installed ESM source does not match configured commit")
    dist = importlib.metadata.distribution("esm")
    actual = json.loads(dist.read_text("direct_url.json"))
    if actual != record["esm_direct_url"]:
        raise ValueError("ESM installation changed after recording")
    model_dir = Path(config["model"]["directory"])
    pin = json.loads((model_dir / "pipeline_revision.json").read_text())
    if pin["revision"] != config["model"]["revision"]:
        raise ValueError("Checkpoint revision differs from configuration")
    for name, entry in record["checkpoint"].items():
        if (model_dir / name).stat().st_size != entry["size"]:
            raise ValueError(f"Checkpoint file changed: {name}")
    for name in ["config.json", "model.safetensors.index.json"]:
        if file_sha(model_dir / name) != record["checkpoint"][name]["sha256"]:
            raise ValueError(f"Checkpoint metadata changed: {name}")
    return record


def predict(manifest_path, task_index):
    manifest = load_manifest(manifest_path)
    config = manifest["config"]
    targets = [t for t in manifest["targets"] if t["task_index"] == task_index]
    if not targets:
        raise ValueError(f"No targets for array index {task_index}")
    root = run_root(manifest)
    with lock(root / "locks" / f"task_{task_index}.lock"):
        installation = validate_installation(config)
        # Offline inference must not fetch unpinned chemistry/model files.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["ESMCFOLD_CCD_PATH"] = str(Path(config["model"]["directory"]) / "ccd.pkl")
        import torch
        from esm.models.esmfold2 import (EsmFold2Model, ESMFold2InputBuilder,
                                        ProteinInput, StructurePredictionInput)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use the GPU array wrapper")
        if torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError("This configuration requires Ampere (A100) or newer")
        reused = reuse_predictions(manifest, root, targets)
        pending = [
            (t, seed) for t in targets for seed in config["model"]["seeds"]
            if not valid_sample(root / "predictions" / t["target_key"] / f"seed_{seed}",
                                sample_fingerprint(manifest, t, seed))
        ]
        model = None
        missing_capture = config.get("sae", {}).get("enabled", False) and any(
            not valid_capture(root, target, config) for target in targets)
        if pending or missing_capture:
            started = time.perf_counter()
            model = EsmFold2Model.from_pretrained(
                config["model"]["directory"], device="cuda", esmc_precision="bf16"
            ).eval()
            model.set_kernel_backend(config["model"]["kernel_backend"])
            save_json(root / "tasks" / f"task_{task_index}_environment.json", {
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "cuda_build": torch.version.cuda, "model_load_seconds": time.perf_counter() - started,
                "installation": installation, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            })
        builder = ESMFold2InputBuilder()
        failures = []
        for target in targets:
            directory = root / "predictions" / target["target_key"]
            if any(t["target_key"] == target["target_key"] for t, _ in pending):
                retire_selection(root, target)
            metrics = []
            for seed in config["model"]["seeds"]:
                sample = directory / f"seed_{seed}"
                fingerprint = sample_fingerprint(manifest, target, seed)
                if valid_sample(sample, fingerprint):
                    metrics.append(json.loads((sample / "metrics.json").read_text()))
                    continue
                save_json(sample / "status.json", {"state": "running", "seed": seed})
                result = None
                try:
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    with capture_during_fold(model, root, target, config):
                        result = builder.fold(
                            model,
                            StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=target["sequence"])]),
                            num_loops=config["model"]["num_loops"],
                            num_sampling_steps=config["model"]["num_sampling_steps"],
                            num_diffusion_samples=1, seed=seed,
                            lm_dropout=config["model"]["lm_dropout"],
                            lm_mask_pct=config["model"]["lm_mask_pct"],
                            complex_id=target["target_key"],
                        )
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    raw = result.plddt.detach().cpu().numpy()
                    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
                        raise ValueError("Native pLDDT API no longer uses the expected [0,1] scale")
                    cif = result.complex.to_mmcif()
                    sequence, ca, plddt = read_structure(cif)
                    if sequence != target["sequence"]:
                        raise ValueError("Predicted structure sequence differs from input")
                    # Native writer scales atom pLDDT by 100; average those atoms
                    # per residue. Do not multiply the resulting values again.
                    pae = result.pae.detach().cpu().numpy()
                    stat = {
                        "protein_id": target["protein_id"], "seed": seed,
                        "folding_signature": folding_signature(config, target["sequence_sha256"], seed),
                        "sample_fingerprint": fingerprint, "ptm": finite_float(result.ptm),
                        "seconds": elapsed, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                        **confidence_metrics(plddt, pae, config["qc"]["low_plddt"],
                                             config["qc"]["very_low_plddt"]),
                        **ca_geometry(ca),
                    }
                    if not 0 <= stat["ptm"] <= 1:
                        raise ValueError("pTM must lie in [0,1]")
                    atomic_text(sample / "model.cif", cif)
                    # Write the binary archive atomically, using the same helper's
                    # directory-local replacement contract.
                    from tempfile import NamedTemporaryFile
                    with NamedTemporaryFile(dir=sample, suffix=".npz", delete=False) as handle:
                        tmp = Path(handle.name)
                        np.savez_compressed(handle, plddt=plddt, pae=pae, ca=ca)
                    try:
                        os.replace(tmp, sample / "confidence.npz")
                    finally:
                        tmp.unlink(missing_ok=True)
                    stat["files"] = {name: file_sha(sample / name)
                                     for name in ["model.cif", "confidence.npz"]}
                    save_json(sample / "metrics.json", stat)
                    save_json(sample / "status.json", {"state": "success", "seed": seed})
                    metrics.append(stat)
                    del result
                except Exception as exc:
                    failures.append((target["protein_id"], seed, str(exc)))
                    save_json(sample / "status.json", {
                        "state": "failed", "seed": seed, "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                finally:
                    result = None
                    gc.collect()
                    torch.cuda.empty_cache()
            if config.get("sae", {}).get("enabled", False) and not valid_capture(root, target, config):
                try:
                    extract_without_folding(model, root, target, config)
                except Exception as exc:
                    failures.append((target["protein_id"], "sae_capture", str(exc)))
                    save_json(root / "sae/capture_errors" / f"{target['target_key']}.json", {
                        "error": str(exc), "traceback": traceback.format_exc()})
            if len(metrics) == len(config["model"]["seeds"]):
                best = sorted(metrics, key=lambda r: (-r["ptm"], -r["mean_plddt"], r["seed"]))[0]
                selected = directory / f"seed_{best['seed']}" / "model.cif"
                atomic_text(root / "selected" / f"{target['target_key']}.cif", selected.read_text())
                save_json(directory / "selection.json", {
                    "protein_id": target["protein_id"], "seed": best["seed"],
                    "criterion": "highest pTM; tie: mean residue pLDDT, then lowest seed",
                    "manifest_fingerprint": manifest["fingerprint"],
                    "selected_cif": str(selected), "selected_cif_sha256": file_sha(selected),
                })
        save_json(root / "tasks" / f"task_{task_index}_status.json", {
            "state": "failed" if failures else "success", "failures": failures,
            "reused_samples": reused,
        })
        if failures:
            raise RuntimeError(f"{len(failures)} seeded predictions failed; see per-sample status.json")
