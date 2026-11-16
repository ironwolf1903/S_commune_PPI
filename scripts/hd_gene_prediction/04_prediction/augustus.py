"""Small, explicit AUGUSTUS command model for Stage 04."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


VALID_STRANDS = frozenset({"both", "forward", "backward"})


def resolve_installed_species(
    requested: str, config_root: Path | None = None
) -> str:
    """Resolve only a case-only installed species-directory difference.

    AUGUSTUS species identifiers are directory names and are case-sensitive.
    The pipeline's scientific default remains ``schco3``; installations that
    contain exactly one case-insensitive match (for example ``Schco3``) use
    that spelling without substituting a different species model.
    """

    if config_root is None:
        configured = os.environ.get("AUGUSTUS_CONFIG_PATH")
        if not configured:
            return requested
        config_root = Path(configured)
    species_root = config_root.expanduser().resolve() / "species"
    if (species_root / requested).is_dir():
        return requested
    if not species_root.is_dir():
        return requested
    matches = sorted(
        path.name for path in species_root.iterdir()
        if path.is_dir() and path.name.casefold() == requested.casefold()
    )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous installed AUGUSTUS species for {requested!r}: {matches}"
        )
    return matches[0] if matches else requested


@dataclass(frozen=True)
class AugustusOptions:
    """Scientifically meaningful AUGUSTUS inference choices.

    Transcript sampling is deliberately not a setting: production inference
    is deterministic and always passes ``--alternatives-from-sampling=false``.
    """

    species: str = "schco3"
    strand: str = "both"
    extrinsic_config: Path | None = None
    alternatives_from_evidence: bool = False
    softmasking: bool = True

    def validate(self, *, require_extrinsic_file: bool = False) -> None:
        """Validate values, optionally requiring the extrinsic file on disk."""

        if not self.species.strip():
            raise ValueError("augustus.species must be nonempty")
        if self.strand not in VALID_STRANDS:
            values = ", ".join(sorted(VALID_STRANDS))
            raise ValueError(f"augustus.strand must be one of: {values}")
        if not isinstance(self.alternatives_from_evidence, bool):
            raise ValueError(
                "augustus.alternatives_from_evidence must be true or false"
            )
        if not isinstance(self.softmasking, bool):
            raise ValueError("augustus.softmasking must be true or false")
        if require_extrinsic_file:
            if self.extrinsic_config is None:
                raise ValueError("augustus.extrinsic_config is required")
            if not self.extrinsic_config.is_file():
                raise FileNotFoundError(
                    "AUGUSTUS extrinsic configuration does not exist: "
                    f"{self.extrinsic_config}"
                )


def bool_arg(value: bool) -> str:
    """Return AUGUSTUS's lowercase Boolean spelling."""

    return "true" if value else "false"


def build_augustus_command(
    executable: Path,
    input_fasta: Path,
    hints_gff: Path,
    options: AugustusOptions,
    *,
    use_hints: bool,
) -> list[str]:
    """Build one transparent AUGUSTUS invocation for one complete record."""

    options.validate(require_extrinsic_file=False)
    command = [
        str(executable),
        f"--species={options.species}",
        f"--strand={options.strand}",
        "--gff3=on",
        "--UTR=off",
        "--alternatives-from-sampling=false",
        "--alternatives-from-evidence="
        f"{bool_arg(options.alternatives_from_evidence)}",
        "--protein=on",
        f"--softmasking={int(options.softmasking)}",
    ]
    if use_hints:
        if options.extrinsic_config is None:
            raise ValueError(
                "augustus.extrinsic_config is required when hints are used"
            )
        command.extend((
            f"--hintsfile={hints_gff}",
            f"--extrinsicCfgFile={options.extrinsic_config}",
        ))
    command.append(str(input_fasta))
    return command


__all__ = [
    "AugustusOptions",
    "VALID_STRANDS",
    "bool_arg",
    "build_augustus_command",
    "resolve_installed_species",
]
