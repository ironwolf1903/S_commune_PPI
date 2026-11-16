"""Tests for deterministic, non-merging FASTA record identifiers."""

from __future__ import annotations

import csv
import importlib.util
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "utils" / "assign_unique_fasta_ids.py"
SPEC = importlib.util.spec_from_file_location("assign_unique_fasta_ids", SCRIPT)
assert SPEC and SPEC.loader
UNIQUE_IDS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = UNIQUE_IDS
SPEC.loader.exec_module(UNIQUE_IDS)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    sequence: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith(">"):
            if header is not None:
                records.append((header, "".join(sequence)))
            header = raw_line[1:]
            sequence = []
        else:
            sequence.append(raw_line.strip())
    if header is not None:
        records.append((header, "".join(sequence)))
    return records


def test_in_place_assignment_never_merges_records(tmp_path: Path) -> None:
    aa = tmp_path / "matAa" / "mat_Aa.curated.faa"
    ab = tmp_path / "matAb" / "mat_Ab.curated.faa"
    aa.parent.mkdir()
    ab.parent.mkdir()
    duplicate_id = "Aax_HD1_pred_augustus_g1_p1_ScOne_F_SAMN1"
    aa.write_text(
        f">{duplicate_id}\nMPEPTIDE\n"
        f">{duplicate_id}\nDIFFERENT\n"
        f">{duplicate_id}\nMPEPTIDE\n",
        encoding="utf-8",
    )
    ab.write_text(
        ">Abx_HD2_pred_augustus_g2_p2_ScTwo_R_SAMN2\nMPEPTIDE\n",
        encoding="utf-8",
    )
    original_aa = aa.read_text(encoding="utf-8")
    original_sequences = [sequence for _, sequence in read_fasta(aa)] + [
        sequence for _, sequence in read_fasta(ab)
    ]

    args = UNIQUE_IDS.build_parser().parse_args(
        [
            "--root", str(tmp_path),
            "--pair", str(aa), str(aa),
            "--pair", str(ab), str(ab),
            "--manifest", "manifest.tsv",
            "--summary", "summary.json",
            "--archive-dir", "archive",
            "--in-place",
            "--overwrite",
        ]
    )
    UNIQUE_IDS.run(args)

    output_records = read_fasta(aa) + read_fasta(ab)
    output_ids = [header.split()[0] for header, _ in output_records]
    assert len(output_records) == 4
    assert len(set(output_ids)) == 4
    assert [sequence for _, sequence in output_records] == original_sequences
    assert all(re.search(r"__hash_[0-9a-f]{32}$", item) for item in output_ids)

    with (tmp_path / "manifest.tsv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    assert len(manifest) == 4
    assert len({row["new_id"] for row in manifest}) == 4
    assert {row["original_id_occurrences"] for row in manifest[:3]} == {"3"}
    assert sum(path.read_text(encoding="utf-8") == original_aa for path in (tmp_path / "archive").rglob("mat_Aa.curated.faa")) == 1


def test_record_hash_is_deterministic_for_same_occurrence() -> None:
    first = UNIQUE_IDS.record_digest("matAa/a.faa", 7, "header", "MPEPTIDE", 16)
    second = UNIQUE_IDS.record_digest("matAa/a.faa", 7, "header", "MPEPTIDE", 16)
    different_occurrence = UNIQUE_IDS.record_digest(
        "matAa/a.faa", 8, "header", "MPEPTIDE", 16
    )
    assert first == second
    assert first != different_occurrence
    assert re.fullmatch(r"[0-9a-f]{32}", first)


def test_downstream_parsers_ignore_terminal_hash_for_biological_fields() -> None:
    from scripts.embeddings.analysis.shared import common as analysis_common

    allele_script = ROOT / "scripts" / "allele_definition" / "define_alleles.py"
    allele_spec = importlib.util.spec_from_file_location("define_alleles_hash_test", allele_script)
    assert allele_spec and allele_spec.loader
    alleles = importlib.util.module_from_spec(allele_spec)
    sys.modules[allele_spec.name] = alleles
    allele_spec.loader.exec_module(alleles)

    base_id = "Aax_HD1_pred_augustus_g1_p1_ScMF_interai1_R_SAMN10864781"
    hashed_id = f"{base_id}__hash_{'a' * 32}"

    embedding_parsed = analysis_common.parse_stage05_identifier(hashed_id)
    allele_parsed = alleles.parse_prediction_id(hashed_id)

    assert embedding_parsed.protein_id == hashed_id
    assert embedding_parsed.strain == "ScMF_interai1"
    assert embedding_parsed.instance == "ai1"
    assert embedding_parsed.sample == "SAMN10864781"
    assert allele_parsed.strain_token == "ScMF_interai1"
    assert allele_parsed.instance == "ai1"
    assert allele_parsed.sample == "SAMN10864781"
