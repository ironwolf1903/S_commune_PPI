"""Compatibility exports for the shared docking PDB implementation."""

from scripts.docking.structure import (  # noqa: F401
    AA,
    atoms,
    contacts_and_air,
    energies,
    normalize_pdb,
    pdb_lines,
)

__all__ = ["AA", "atoms", "contacts_and_air", "energies", "normalize_pdb", "pdb_lines"]
