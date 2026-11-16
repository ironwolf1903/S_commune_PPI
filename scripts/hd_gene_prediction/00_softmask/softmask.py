"""Reuse RepeatMasker annotations without modifying either source tree."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from hd_gene_prediction.common.fasta import iter_raw_fasta
from hd_gene_prediction.common.provenance import sha256_file


@dataclass(frozen=True)
class RepeatInterval:
    record: str
    start: int
    end: int
    name: str
    family: str
    strand: str

def parse_repeatmasker(path: Path, lengths: dict[str, int]) -> list[RepeatInterval]:
    """Parse .out (class/family retained), converting 1-based closed to BED."""
    result = []
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields or not fields[0].isdigit():
                if (not fields or fields[0] in {"SW", "score", "There"}
                        or line.startswith("#")):
                    continue
                raise ValueError(f"{path}:{number}: unexpected RepeatMasker row")
            if len(fields) < 14 or fields[8] not in {"+", "C", "-"}:
                raise ValueError(f"{path}:{number}: malformed RepeatMasker row")
            record, start, end = fields[4], int(fields[5]) - 1, int(fields[6])
            if record not in lengths or not 0 <= start < end <= lengths[record]:
                raise ValueError(f"{path}:{number}: incompatible repeat coordinates")
            result.append(RepeatInterval(record, start, end, fields[9], fields[10],
                                         "+" if fields[8] == "+" else "-"))
    return sorted(result, key=lambda r: (r.record, r.start, r.end, r.name))


def softmask(sequence: str, intervals: list[RepeatInterval]) -> str:
    """Apply case-only masking; original gaps/ambiguities stay uppercase."""
    bases = bytearray(sequence.upper(), "ascii")
    for item in intervals:
        if not 0 <= item.start < item.end <= len(bases):
            raise ValueError("Repeat outside sequence")
        for index in range(item.start, item.end):
            if bases[index] in b"ACGT":
                bases[index] += 32
    return bases.decode("ascii")


def verify_hardmask(originals, masked) -> None:
    """Require matching records, lengths and all known unmasked nucleotides."""
    if len(originals) != len(masked):
        raise ValueError("RepeatMasker FASTA record count mismatch")
    for (i, header, original), (j, other_header, other) in zip(originals, masked):
        if i != j or header.split()[0] != other_header.split()[0]:
            raise ValueError("RepeatMasker FASTA record identity mismatch")
        if len(original) != len(other):
            raise ValueError("RepeatMasker FASTA length mismatch")
        source = original.upper()
        for match in re.finditer(r"[^NX]+", other.upper()):
            if source[match.start():match.end()] != match.group():
                raise ValueError("RepeatMasker FASTA nucleotide mismatch")


def load_prepared_masks(path: Path) -> tuple[dict, dict]:
    """Verify preparation provenance and return masks keyed by original identity."""
    manifest = json.loads(path.read_text())
    if manifest.get("stage") != "00_softmask" or manifest.get("status") != "completed":
        raise ValueError("Softmask preparation is not complete")
    records, annotations = {}, {}
    for item in manifest["files"]:
        for entry in (item["source"], item["annotations"], item["hardmasked"], item["output"]):
            if sha256_file(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"Softmask input/output changed: {entry['path']}")
        for index, header, sequence in iter_raw_fasta(Path(item["output"]["path"])):
            key = (str(Path(item["source"]["path"]).resolve()), index)
            expected = item["records"][index - 1]
            if (header.split()[0] != expected["record"] or
                    hashlib.sha256(sequence.upper().encode()).hexdigest() != expected["sequence_sha256"]):
                raise ValueError("Prepared mask changed sequence identity")
            records[key] = sequence
            annotations[key] = tuple(r for r in item["repeats"] if r["record"] == expected["record"])
    return records, annotations
