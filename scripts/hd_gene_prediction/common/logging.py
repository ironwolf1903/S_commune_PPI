"""Shared console and per-run file logging for all pipeline stages."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def configure_stage_logging(
    stage_root: Path,
    stage: str,
    level: str,
    *,
    dry_run: bool = False,
) -> Path | None:
    """Configure a concise stream and a durable log for non-dry runs.

    ``HD_PIPELINE_LOG`` lets an sbatch wrapper and Python agree on the exact
    diagnostic path. Interactive runs receive the same layout automatically.
    """

    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_path: Path | None = None
    if not dry_run:
        configured = os.environ.get("HD_PIPELINE_LOG")
        if configured:
            log_path = Path(configured).expanduser().resolve()
        else:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            job_id = re.sub(
                r"[^A-Za-z0-9_.-]", "_",
                os.environ.get("SLURM_JOB_ID", "interactive"),
            )
            log_path = (
                stage_root / "logs" / stage / f"run_{timestamp}_{job_id}.log"
            )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )
    if log_path is not None:
        logging.getLogger("hd_gene_prediction").info("Pipeline log: %s", log_path)
    return log_path


__all__ = ["configure_stage_logging"]
