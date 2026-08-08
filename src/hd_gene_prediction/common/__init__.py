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
    HintGroup,
    HintWorkUnitResult,
    MiniprotAlignment,
    NeighborhoodMember,
    ProteinHint,
    WorkUnit,
    WorkUnitResult,
)
from .paths import (
    LAYOUT_VERSION,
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
    "HintGroup",
    "HintWorkUnitResult",
    "MiniprotAlignment",
    "NeighborhoodMember",
    "ProteinHint",
    "WorkUnit",
    "WorkUnitResult",
    "LAYOUT_VERSION",
    "SCHEMA_VERSION",
    "PipelinePaths",
    "SampleContigPaths",
    "pipeline_root",
]
