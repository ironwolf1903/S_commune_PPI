"""Discovery of canonical AF3 predictions, shared by QC and conversion."""

from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from af3_workflow_common import AF3WorkflowError

LOGGER = logging.getLogger(__name__)
MODEL_SUFFIX = "_model.cif"
SEED_SAMPLE_DIRECTORY = re.compile(r"^seed-\d+_sample-\d+$")
ConversionError = AF3WorkflowError


@dataclass(frozen=True)
class ModelInput:
    structure_id: str
    job_directory: Path
    cif_path: Path


def structure_id_from_cif(path: str | Path) -> str:
    """Remove only the canonical ``_model.cif`` suffix from a filename."""

    name = Path(path).name
    if not name.endswith(MODEL_SUFFIX):
        raise ConversionError(
            f"model filename does not end with {MODEL_SUFFIX!r}: {name}"
        )
    structure_id = name[: -len(MODEL_SUFFIX)]
    if not structure_id or structure_id in {".", ".."}:
        raise ConversionError(f"invalid empty structure ID derived from: {name}")
    if any(character in structure_id for character in ("\t", "\n", "\r")):
        raise ConversionError(f"structure ID contains a tab or newline: {name}")
    return structure_id


def discover_model_cifs(
    af3_output_dirs: Sequence[str | Path],
    *,
    process_top_ranked_only: bool = True,
    fail_on_missing_model_cif: bool = True,
    fail_on_duplicate_structure_ids: bool = True,
) -> list[ModelInput]:
    """Discover deterministic AF3 model inputs across one or more roots.

    With the normal top-ranked policy, every direct child of an AF3 output
    root is treated as one job directory. Only ``*_model.cif`` files directly
    inside that directory are eligible; seed/sample descendants are excluded.
    A configured root that itself directly contains a model is also accepted
    as a single job directory.
    """

    discovered: list[ModelInput] = []
    missing_jobs: list[Path] = []
    for raw_root in af3_output_dirs:
        root = Path(raw_root).expanduser().resolve(strict=False)
        if not root.is_dir():
            raise ConversionError(f"AF3 output directory not found: {root}")

        if process_top_ranked_only:
            root_models = sorted(root.glob(f"*{MODEL_SUFFIX}"))
            if root_models:
                if len(root_models) != 1:
                    raise ConversionError(
                        f"AF3 job directory has multiple root-level model CIFs: {root}"
                    )
                discovered.append(
                    ModelInput(
                        structure_id_from_cif(root_models[0]), root, root_models[0]
                    )
                )
                continue

            job_directories = sorted(
                path
                for path in root.iterdir()
                if path.is_dir() and not SEED_SAMPLE_DIRECTORY.fullmatch(path.name)
            )
            for job_directory in job_directories:
                models = sorted(job_directory.glob(f"*{MODEL_SUFFIX}"))
                if not models:
                    missing_jobs.append(job_directory)
                    continue
                if len(models) != 1:
                    raise ConversionError(
                        "AF3 job directory has multiple root-level model CIFs: "
                        f"{job_directory}"
                    )
                model = models[0]
                discovered.append(
                    ModelInput(structure_id_from_cif(model), job_directory, model)
                )
        else:
            for model in sorted(root.rglob(f"*{MODEL_SUFFIX}")):
                discovered.append(
                    ModelInput(structure_id_from_cif(model), model.parent, model)
                )

    if missing_jobs:
        rendered = "\n  ".join(str(path) for path in missing_jobs)
        message = (
            f"AF3 job directories are missing a root-level *_model.cif:\n  {rendered}"
        )
        if fail_on_missing_model_cif:
            raise ConversionError(message)
        LOGGER.warning(message)

    if not discovered:
        raise ConversionError("no AF3 model CIFs were discovered")

    by_id: dict[str, list[Path]] = {}
    for item in discovered:
        by_id.setdefault(item.structure_id, []).append(item.cif_path)
    duplicates = {key: value for key, value in by_id.items() if len(value) > 1}
    if duplicates:
        details = "; ".join(
            f"{structure_id}: {', '.join(str(path) for path in paths)}"
            for structure_id, paths in sorted(duplicates.items())
        )
        if fail_on_duplicate_structure_ids:
            raise ConversionError(f"duplicate structure IDs detected: {details}")
        # A shared output filename still makes duplicates intrinsically unsafe.
        raise ConversionError(
            "duplicate structure IDs cannot be written without collision even when "
            f"validation.fail_on_duplicate_structure_ids=false: {details}"
        )
    return sorted(discovered, key=lambda item: (item.structure_id, str(item.cif_path)))
