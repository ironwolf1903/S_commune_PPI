"""Canonical sample-centric paths for the modular HD prediction pipeline.

Every stage uses this module instead of assembling paths independently. The
configured root is normalized to one authoritative ``hd_gene_prediction``
directory and each FASTA record receives an isolated sample/locus/contig tree.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .fasta import safe_identifier

PIPELINE_DIRECTORY = "hd_gene_prediction"
LAYOUT_VERSION = "sample_centric_v1"
SCHEMA_VERSION = "2.0"
STAGE_NAMES = ("01_miniprot", "02_candidates", "03_hints", "04_prediction")
PIPELINE_STAGE_NAMES = (*STAGE_NAMES, "05_rename_and_save")


def pipeline_root(configured_root: Path) -> Path:
    """Return the authoritative pipeline root.

    Args:
        configured_root: Configured output directory. A path already named
            ``hd_gene_prediction`` is accepted; otherwise that name is added.

    Returns:
        Absolute normalized pipeline output root.
    """
    root = configured_root.expanduser().resolve()
    return root if root.name == PIPELINE_DIRECTORY else root / PIPELINE_DIRECTORY


def safe_component(value: str, label: str) -> str:
    """Sanitize one hierarchy component and reject empty labels.

    Args:
        value: Raw component value.
        label: Field name used in errors.

    Returns:
        Filesystem-safe component.

    Raises:
        ValueError: If ``value`` is empty.
    """
    if not value or not value.strip():
        raise ValueError(f"{label} must be nonempty")
    return safe_identifier(value)


def collision_safe_component(value: str, label: str) -> str:
    """Return a sanitized component with a stable raw-value hash suffix.

    Args:
        value: Raw component value.
        label: Field name used in errors.

    Returns:
        Collision-resistant filesystem component.
    """
    sanitized = safe_component(value, label)
    if sanitized == value:
        return sanitized
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"{sanitized}__{digest}"


@dataclass(frozen=True)
class PipelinePaths:
    """Expose shared root-level pipeline locations.

    Args:
        root: Authoritative ``hd_gene_prediction`` root.
    """

    root: Path

    @classmethod
    def from_configured_root(cls, configured_root: Path) -> "PipelinePaths":
        """Build paths from a configured output location.

        Args:
            configured_root: YAML-resolved output directory.

        Returns:
            Normalized path model.
        """
        return cls(pipeline_root(configured_root))

    @property
    def samples(self) -> Path:
        """Return the sample hierarchy root."""
        return self.root / "samples"

    @property
    def samples_root(self) -> Path:
        """Return the sample hierarchy root."""
        return self.samples

    @property
    def manifests(self) -> Path:
        """Return the global stage-manifest directory."""
        return self.root / "manifests"

    @property
    def manifests_root(self) -> Path:
        """Return the global stage-manifest directory."""
        return self.manifests

    @property
    def summaries(self) -> Path:
        """Return the global summary directory."""
        return self.root / "summaries"

    @property
    def summaries_root(self) -> Path:
        """Return the global summary directory."""
        return self.summaries

    @property
    def qc(self) -> Path:
        """Return the shared stage-organized QC directory."""
        return self.root / "qc"

    @property
    def qc_root(self) -> Path:
        """Return the shared stage-organized QC directory."""
        return self.qc

    @property
    def final(self) -> Path:
        """Return the global final-output directory."""
        return self.root / "final"

    @property
    def final_root(self) -> Path:
        """Return the global final-output directory."""
        return self.final

    @property
    def pipeline_manifest(self) -> Path:
        """Return the top-level pipeline manifest path."""
        return self.root / "pipeline_manifest.json"

    @property
    def resolved_config(self) -> Path:
        """Return the shared resolved-configuration audit path."""
        return self.root / "run_config.resolved.yaml"

    def stage_manifest(self, stage: str) -> Path:
        """Return the authoritative manifest path for one stage.

        Args:
            stage: One of the canonical stage names.

        Returns:
            Global stage manifest path.

        Raises:
            ValueError: If ``stage`` is unknown.
        """
        if stage not in PIPELINE_STAGE_NAMES:
            raise ValueError(f"Unknown HD pipeline stage: {stage}")
        return self.manifests / f"{stage}.json"

    def contig(self, sample: str, locus: str, contig_key: str) -> "SampleContigPaths":
        """Build the canonical path model for one immutable work unit.

        Args:
            sample: Explicit biological sample label.
            locus: Explicit mating-type sublocus.
            contig_key: Deterministic collision-safe record key.

        Returns:
            Per-contig path model.
        """
        return SampleContigPaths(self.root, sample, locus, contig_key)


@dataclass(frozen=True)
class SampleContigPaths:
    """Expose all compact output paths belonging to one FASTA record.

    Args:
        output_root: Authoritative pipeline root or its configured parent.
        sample: Exact biological sample label.
        locus: Exact biological locus label.
        contig_key: Deterministic collision-safe record key.
    """

    output_root: Path
    sample: str
    locus: str
    contig_key: str

    @property
    def pipeline_root(self) -> Path:
        """Return the normalized pipeline root."""
        return pipeline_root(self.output_root)

    @property
    def samples_root(self) -> Path:
        """Return the shared sample hierarchy root."""
        return self.pipeline_root / "samples"

    @property
    def sample_root(self) -> Path:
        """Return the current sample directory."""
        return self.samples_root / collision_safe_component(self.sample, "sample")

    @property
    def locus_root(self) -> Path:
        """Return the current locus directory."""
        if self.locus not in {"mat_Aa", "mat_Ab"}:
            raise ValueError(f"Unsupported locus directory: {self.locus!r}")
        return self.sample_root / self.locus

    @property
    def contig_root(self) -> Path:
        """Return ``samples/<sample>/<locus>/<contig_key>``."""
        return self.locus_root / collision_safe_component(
            self.contig_key, "contig_key"
        )

    @property
    def manifests_root(self) -> Path:
        """Return the global stage-manifest directory."""
        return self.pipeline_root / "manifests"

    @property
    def summaries_root(self) -> Path:
        """Return the global summary directory."""
        return self.pipeline_root / "summaries"

    @property
    def final_root(self) -> Path:
        """Return the global final-output directory."""
        return self.pipeline_root / "final"

    @property
    def contig_manifest(self) -> Path:
        """Return the sole authoritative per-contig state file."""
        return self.contig_root / "contig_manifest.json"

    @property
    def miniprot_dir(self) -> Path:
        """Return the compact stage-01 output directory."""
        return self.contig_root / "01_miniprot"

    @property
    def candidates_dir(self) -> Path:
        """Return the compact stage-02 output directory."""
        return self.contig_root / "02_candidates"

    @property
    def hints_dir(self) -> Path:
        """Return the compact stage-03 output directory."""
        return self.contig_root / "03_hints"

    @property
    def prediction_dir(self) -> Path:
        """Return the compact stage-04 output directory."""
        return self.contig_root / "04_prediction"

    def stage_dir(self, stage: str) -> Path:
        """Return the output directory for a canonical stage.

        Args:
            stage: Canonical stage name.

        Returns:
            Per-contig stage directory.

        Raises:
            ValueError: If ``stage`` is unknown.
        """
        mapping = {
            "01_miniprot": self.miniprot_dir,
            "02_candidates": self.candidates_dir,
            "03_hints": self.hints_dir,
            "04_prediction": self.prediction_dir,
        }
        try:
            return mapping[stage]
        except KeyError as exc:
            raise ValueError(f"Unknown HD pipeline stage: {stage}") from exc
