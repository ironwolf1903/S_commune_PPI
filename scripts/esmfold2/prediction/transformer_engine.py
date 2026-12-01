"""Optional BF16 kernels for the checkpoint's bundled ESMC."""

from importlib.metadata import version
import os
import sys

from ..common import INSTALLATION


def runtime_paths(engine_version):
    root = INSTALLATION / "transformer_engine_runtime" / engine_version
    libs = list(root.glob("nvidia/*/lib/libcublasLt.so.13"))
    if len(libs) != 1 or not (root / "transformer_engine/__init__.py").is_file():
        raise RuntimeError(
            f"Missing Transformer Engine {engine_version} runtime at {root}. "
            "Run scripts/esmfold2/setup/install_optimizations.sh --transformer-engine."
        )
    return root, libs[0].parent


def activate_runtime(engine_version):
    """Start Python with the private cuBLAS on the loader path before importing Torch."""
    if not engine_version:
        return
    root, libs = runtime_paths(engine_version)
    paths = {"PYTHONPATH": root, "LD_LIBRARY_PATH": libs}
    environment = os.environ.copy()
    for name, path in paths.items():
        current = environment.get(name, "").split(os.pathsep)
        if current[0] != str(path):
            environment[name] = os.pathsep.join([str(path), *(value for value in current if value)])
    if any(environment[name] != os.environ.get(name) for name in paths):
        os.execve(sys.executable, sys.orig_argv, environment)


def _load_fused(original, fused):
    """Transfer the checkpoint's packed tensors without duplicating their storage."""
    import torch

    incompatible = fused.load_state_dict(original.state_dict(), strict=False, assign=True)
    if incompatible.unexpected_keys or set(incompatible.missing_keys) - {"_extra_state"}:
        raise RuntimeError(f"ESMC fused layer does not match the checkpoint: {incompatible}")
    fused.requires_grad_(False)
    fused.eval()
    if any(parameter.is_meta or parameter.dtype != torch.bfloat16 for parameter in fused.parameters()):
        raise RuntimeError("ESMC fused layer did not receive all BF16 checkpoint parameters")
    return fused


def _skip_initialization(_):
    pass


def fuse_esmc_layers(esmc, engine_version):
    """Enable fused LayerNorm projections after the native CPU-first checkpoint load."""
    import torch
    import transformer_engine.pytorch as te
    from esm.models.esmc.layers import EsmcLayerNormLinear, EsmcLayerNormMLP

    if version("transformer-engine-torch") != engine_version:
        raise RuntimeError("Loaded Transformer Engine extension does not match the configured version")
    blocks = esmc.transformer.blocks
    if not blocks:
        raise RuntimeError("The checkpoint has no ESMC transformer blocks")
    for block in blocks:
        qkv, ffn = block.attn.layernorm_qkv, block.ffn
        if not isinstance(qkv, EsmcLayerNormLinear) or not isinstance(ffn, EsmcLayerNormMLP):
            raise RuntimeError("Unsupported native ESMC block layout for Transformer Engine")
        device = qkv.weight.device
        if device.type != "cuda" or qkv.weight.dtype != torch.bfloat16:
            raise RuntimeError("Transformer Engine requires the bundled ESMC loaded on CUDA in BF16")
        out_features, in_features = qkv.weight.shape
        block.attn.layernorm_qkv = _load_fused(
            qkv, te.LayerNormLinear(in_features, out_features, eps=qkv.eps, bias=False,
                                   params_dtype=torch.bfloat16, device=device,
                                   init_method=_skip_initialization))
        block.ffn = _load_fused(
            ffn, te.LayerNormMLP(ffn.hidden_size, ffn.ffn_hidden_size, eps=ffn.eps,
                                bias=False, activation="swiglu", params_dtype=torch.bfloat16,
                                device=device, init_method=_skip_initialization,
                                output_layer_init_method=_skip_initialization))
    return len(blocks)
