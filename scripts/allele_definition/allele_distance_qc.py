"""Compatibility facade for the internal distance-QC module."""

import sys
from pathlib import Path

MODULE_ROOT = str(Path(__file__).resolve().parent)
if MODULE_ROOT not in sys.path:
    sys.path.insert(0, MODULE_ROOT)

from allele_definition.distance_qc import *  # noqa: F401,F403
