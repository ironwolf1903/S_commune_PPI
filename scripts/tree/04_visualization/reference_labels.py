"""Keep original reference gene names explicit in deduplicated tree labels.

Reference gene names are read from the original FASTA identifier, never inferred
from an assigned allele or its HD class. A shared exact-sequence tip may carry
more than one reference name, so the collection helper retains every unique name.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import re


_REFERENCE_GENE = re.compile(
    r"(?:^|_)(?:ref_(?:ncbi|uniprot)|cand_manual)_([A-Z]\d+)(?:_|$)",
    flags=re.IGNORECASE,
)
_SHORT_GENE = re.compile(r"([A-Z])(\d+)")


def short_reference_name(identifier: str) -> str:
    """Extract a catalogued gene name, or keep an unrecognized ID unchanged.

    Supported original headers contain ``ref_ncbi_Y1``, ``ref_uniprot_Y1``
    or ``cand_manual_Y1`` (also for the other gene letters). Do not interpret an
    allele number, accession, or HD-copy suffix as an original gene name.
    """
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Reference protein identifier must be a nonempty string")
    identifier = identifier.strip()
    match = _REFERENCE_GENE.search(identifier)
    return match[1].upper() if match else identifier


def _name_key(name: str) -> tuple:
    match = _SHORT_GENE.fullmatch(name)
    return (0, match[1], int(match[2]), name) if match else (1, name)


def reference_names(rows: Iterable[Mapping[str, str]]) -> list[str]:
    """Return deterministic, unique original names from reference members only.

    The caller should pass all source rows for one allele/variant membership,
    not merely its last row: predicted records can otherwise hide a reference
    after exact-sequence deduplication. Unknown reference identifiers are kept in
    full so an unfamiliar naming convention cannot silently mislabel a protein.
    """
    names = set()
    for row in rows:
        if row.get("role") != "reference":
            continue
        identifier = row.get("original_protein_id")
        if not identifier:
            raise ValueError("Reference row is missing original_protein_id")
        names.add(short_reference_name(identifier))
    return sorted(names, key=_name_key)
