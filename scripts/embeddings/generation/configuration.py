"""Lightweight model selection shared by generation, analysis and launchers."""
from copy import deepcopy
import re


def resolve_generation(root):
    """Select model options and expand model placeholders without loading ML libraries."""
    root = deepcopy(root)
    embedding = root["embedding"]
    if not isinstance(embedding, dict):
        raise ValueError("embedding must be a mapping")
    model = embedding.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("embedding.model must be a mapping")
    backend = model.get("backend", "prott5")
    if not isinstance(backend, str) or backend not in {"prott5", "esmc"}:
        raise ValueError("embedding.model.backend must be prott5 or esmc")
    if "options" in model:
        if set(model) - {"backend", "options"}:
            raise ValueError("With model.options, place model settings inside the selected backend block")
        options = model["options"]
        if not isinstance(options, dict) or set(options) - {"prott5", "esmc"}:
            raise ValueError("model.options accepts prott5 and esmc mappings")
        selected = options.get(backend)
        if not isinstance(selected, dict) or "backend" in selected:
            raise ValueError(f"model.options.{backend} must contain model settings")
        embedding["model"] = {"backend": backend, **selected}
    cache_name = embedding["model"].get("cache_name", backend)
    if not isinstance(cache_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", cache_name):
        raise ValueError("embedding.model.cache_name must be a safe directory name")
    inputs = embedding.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("embedding.inputs must be a mapping")
    for name, item in inputs.items():
        if not isinstance(item, dict):
            raise ValueError(f"embedding.inputs.{name} must be a mapping")
        if isinstance(item.get("output_dir"), str):
            item["output_dir"] = (item["output_dir"]
                                  .replace("{backend}", backend)
                                  .replace("{cache_name}", cache_name))
    return root
