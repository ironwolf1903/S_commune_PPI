"""Read-only ESMC hook; never modify folding tensors or random-number state."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..common import file_sha, save_json

LAYER = 60
DIMENSION = 2560


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, **arrays)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_directory(root, target):
    return Path(root) / "sae/embeddings" / target["sequence_sha256"]


def valid_capture(root, target, config):
    directory = cache_directory(root, target)
    try:
        metadata = json.loads((directory / "metadata.json").read_text())
        return (metadata["sequence_sha256"] == target["sequence_sha256"]
                and metadata["model_revision"] == config["model"]["revision"]
                and metadata["source_commit"] == config["model"]["source_commit"]
                and metadata.get("esmc_transformer_engine") == config["model"].get("esmc_transformer_engine")
                and metadata["layer"] == LAYER
                and metadata["shape"] == [target["length"], DIMENSION]
                and metadata["sha256"] == file_sha(directory / "layer60.npz"))
    except (OSError, ValueError, KeyError):
        return False


def save_capture(root, target, config, states, *, source):
    states = np.asarray(states, dtype=np.float32)
    if states.shape != (target["length"], DIMENSION) or not np.isfinite(states).all():
        raise ValueError("Invalid layer-60 residue states (shape or non-finite values)")
    directory = cache_directory(root, target)
    directory.mkdir(parents=True, exist_ok=True)
    # Identical sequences can occur in different simultaneous array tasks.
    with (directory / ".write.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if valid_capture(root, target, config):
            return
        atomic_npz(directory / "layer60.npz", embeddings=states)
        save_json(directory / "metadata.json", {
            "sequence_sha256": target["sequence_sha256"],
            "sequence": target["sequence"], "shape": list(states.shape),
            "layer": LAYER, "representation": "ESMC hidden state; embedding output is layer 0",
            "model_revision": config["model"]["revision"],
            "source_commit": config["model"]["source_commit"],
            "esmc_transformer_engine": config["model"].get("esmc_transformer_engine"),
            "source": source, "lm_mask_pct": 0, "dtype": "float32",
            "sha256": file_sha(directory / "layer60.npz"),
        })


def residue_states(output, input_ids, sequence):
    """Require the exact unmasked monomer tokens; strip only verified BOS/EOS."""
    from esm.models.esmc.tokenizer import SEQUENCE_VOCAB
    expected = [0, *[SEQUENCE_VOCAB.index(aa) for aa in sequence], 2]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("SAE capture currently requires a single monomer")
    tokens = input_ids[0].detach().cpu().tolist()
    while tokens and tokens[-1] == 1:
        tokens.pop()
    if tokens != expected:
        raise ValueError("ESMC tokens differ from the unmasked target sequence")
    hs = output.hidden_states
    if hs is None or hs.ndim != 4 or hs.shape[0] != 81 or hs.shape[1] != 1:
        raise ValueError("Expected native ESMC hidden states [81, 1, tokens, 2560]")
    return hs[LAYER, 0, 1:len(sequence) + 1].detach().float().cpu().numpy()


@contextmanager
def capture_during_fold(model, root, target, config):
    if not config.get("sae", {}).get("enabled", False) or valid_capture(root, target, config):
        yield
        return
    if config["model"]["lm_mask_pct"] != 0:
        raise ValueError("Cannot annotate masked ESMC inputs")
    if model.esmc.training:
        raise ValueError("ESMC must be in evaluation mode for reproducible SAE capture")
    def hook(module, args, kwargs, output):
        tokens = kwargs.get("input_ids", args[0] if args else None)
        states = residue_states(output, tokens, target["sequence"])
        save_capture(root, target, config, states, source="captured_during_folding")
        # Returning None leaves the forward output untouched.
    handle = model.esmc.register_forward_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def extract_without_folding(model, root, target, config):
    """Reuse a loaded bundled ESMC; no trunk/diffusion and no stochastic masking."""
    import torch
    from esm.models.esmc import EsmcTokenizer
    if valid_capture(root, target, config):
        return
    esmc = model.esmc
    if esmc is None:
        raise ValueError("Checkpoint has no bundled ESMC")
    tokens = EsmcTokenizer()(target["sequence"], return_tensors="pt")
    device = next(esmc.parameters()).device
    with torch.inference_mode():
        output = esmc(input_ids=tokens["input_ids"].to(device), output_hidden_states=True)
    save_capture(root, target, config,
                 residue_states(output, tokens["input_ids"], target["sequence"]),
                 source="esmc_only_no_refolding")


def extract_existing(manifest_path, config_path, task_index):
    """Explicit GPU command for legacy runs; never calls the structure predictor."""
    import torch
    from esm.models.esmfold2 import EsmFold2Model
    from ..sae_annotation.annotate import load_annotation_manifest
    from .predict import run_root, validate_installation
    from ..common import lock
    manifest = load_annotation_manifest(manifest_path, config_path)
    config = manifest["config"]
    validate_installation(config)
    root = run_root(manifest)
    targets = [t for t in manifest["targets"] if t["task_index"] == task_index]
    if not targets:
        raise ValueError("No targets for task index")
    with lock(root / "locks" / f"task_{task_index}.lock"):
        missing = [t for t in targets if not valid_capture(root, t, config)]
        if not missing:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("extract-sae needs a GPU allocation")
        os.environ["HF_HUB_OFFLINE"] = "1"
        model = EsmFold2Model.from_pretrained(config["model"]["directory"], device="cuda", esmc_precision="bf16").eval()
        engine = config["model"].get("esmc_transformer_engine")
        if engine:
            from .transformer_engine import fuse_esmc_layers
            fuse_esmc_layers(model.esmc, engine)
        for target in missing:
            extract_without_folding(model, root, target, config)
