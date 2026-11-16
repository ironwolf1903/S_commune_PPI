"""Shared models and utilities for modular HD gene-prediction stages."""

from .models import (
    AlignmentFilterResult,
    CandidateMember,
    CandidateNeighborhood,
    CandidateSelectionResult,
    CandidateWorkUnitResult,
    FastaRecord,
    FileProvenance,
    GeneCandidate,
    MiniprotAlignment,
    NeighborhoodMember,
    WorkUnit,
    WorkUnitResult,
)
from .paths import (
    LAYOUT_VERSION,
    PIPELINE_STAGE_NAMES,
    SCHEMA_VERSION,
    PipelinePaths,
    SampleContigPaths,
    pipeline_root,
)

__all__ = [
    "AlignmentFilterResult",
    "CandidateMember",
    "CandidateNeighborhood",
    "CandidateSelectionResult",
    "CandidateWorkUnitResult",
    "FastaRecord",
    "FileProvenance",
    "GeneCandidate",
    "MiniprotAlignment",
    "NeighborhoodMember",
    "WorkUnit",
    "WorkUnitResult",
    "LAYOUT_VERSION",
    "PIPELINE_STAGE_NAMES",
    "SCHEMA_VERSION",
    "PipelinePaths",
    "SampleContigPaths",
    "pipeline_root",
]
