#!/usr/bin/env python3
"""Stable command-line and import facade for allele definition.

Implementation modules live in :mod:`allele_definition`; this file remains the
single public Python entry point so existing jobs and downstream imports do not
change.
"""

import sys
from pathlib import Path

MODULE_ROOT = str(Path(__file__).resolve().parent)
if MODULE_ROOT not in sys.path:
    sys.path.insert(0, MODULE_ROOT)

from allele_definition.pipeline import *  # noqa: F401,F403
from allele_definition.pipeline import _allocate_novel_ids, main
from allele_definition.pattern_plots import (  # compatibility for tested helpers
    _balanced_jaccard,
    _circular_allele_order,
)


if __name__ == "__main__":
    raise SystemExit(main())
