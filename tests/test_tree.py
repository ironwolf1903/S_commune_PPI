"""Focused tests for the YAML-driven MAFFT/IQ-TREE utility."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "tree" / "build_tree.py"
SPEC = importlib.util.spec_from_file_location("build_tree", SCRIPT)
assert SPEC and SPEC.loader
TREE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = TREE
SPEC.loader.exec_module(TREE)


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.write_text(
        "".join(f">{identifier}\n{sequence}\n" for identifier, sequence in records),
        encoding="utf-8",
    )


def write_config(tmp_path: Path, fastas: list[Path], **changes: object) -> Path:
    payload = {
        "inputs": {"fastas": [str(path) for path in fastas]},
        "output": {"directory": str(tmp_path / "out"), "prefix": "hd_tree"},
        "mafft": {"executable": "mafft", "mode": "auto"},
        "iqtree": {
            "executable": "auto",
            "model": "MFP",
            "bootstrap_replicates": 1000,
            "alrt_replicates": 1000,
            "threads": "AUTO",
        },
        "validation": {"fail_on_duplicate_ids": True, "minimum_sequences": 3},
        "execution": {"overwrite": False},
        "logging": {"level": "INFO"},
    }
    for dotted, value in changes.items():
        section, key = dotted.split("__", 1)
        payload[section][key] = value
    config = tmp_path / "tree.yaml"
    config.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config


def manifest_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def test_yaml_accepts_one_and_multiple_fastas(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    write_fasta(first, [("one", "MPEPTIDE")])
    write_fasta(second, [("two", "MSEQUENCE")])
    one = TREE.load_config(write_config(tmp_path, [first]))
    assert one["inputs"]["fastas"] == [str(first)]
    multiple = TREE.load_config(write_config(tmp_path, [first, second]))
    assert multiple["inputs"]["fastas"] == [str(first), str(second)]


def test_yaml_rejects_zero_fastas_and_unknown_keys(tmp_path: Path) -> None:
    config = write_config(tmp_path, [])
    with pytest.raises(TREE.TreeError, match="one or more"):
        TREE.load_config(config)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["mafft"]["invented_switch"] = True
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(TREE.TreeError, match="unknown keys"):
        TREE.load_config(config)


def test_multiple_fastas_combined_in_deterministic_order(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    write_fasta(first, [("zeta", "MAAA"), ("alpha", "MBBB")])
    write_fasta(second, [("middle", "MCCC")])
    records, duplicates = TREE.load_fasta_collection([str(first), str(second)])
    assert duplicates == []
    assert [record.sequence_id for record in records] == ["zeta", "alpha", "middle"]
    assert [record.input_order for record in records] == [1, 2, 3]
    headers = [
        line[1:] for line in TREE.render_combined_fasta(records).splitlines()
        if line.startswith(">")
    ]
    assert headers == ["zeta", "alpha", "middle"]


def test_duplicate_id_across_files_reports_both_sources(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    write_fasta(first, [("same", "MAAA")])
    write_fasta(second, [("same", "MBBB")])
    with pytest.raises(TREE.FastaValidationError) as captured:
        TREE.load_fasta_collection([str(first), str(second)], True)
    message = str(captured.value)
    assert "duplicate ID='same'" in message
    assert str(first) in message
    assert str(second) in message


def test_empty_fasta_and_minimum_sequences_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.faa"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(TREE.FastaValidationError, match="no sequence records"):
        TREE.read_fasta(empty)
    small = tmp_path / "small.faa"
    write_fasta(small, [("one", "MAAA"), ("two", "MBBB")])
    records = TREE.read_fasta(small)
    with pytest.raises(TREE.FastaValidationError, match="found 2, require at least 3"):
        TREE.validate_minimum_sequences(records, 3)


def test_sequence_manifest_retains_fasta_provenance(tmp_path: Path) -> None:
    first = tmp_path / "first.faa"
    second = tmp_path / "second.faa"
    write_fasta(first, [("one", "MAAA")])
    write_fasta(second, [("two", "MBBBB")])
    records, _ = TREE.load_fasta_collection([str(first), str(second)])
    rows = manifest_rows(TREE.render_manifest(records))
    assert rows == [
        {
            "sequence_id": "one", "source_fasta": str(first),
            "sequence_length_aa": "4", "input_order": "1",
        },
        {
            "sequence_id": "two", "source_fasta": str(second),
            "sequence_length_aa": "5", "input_order": "2",
        },
    ]


def test_mafft_auto_command_is_exact(tmp_path: Path) -> None:
    combined = tmp_path / "hd_tree.input.faa"
    assert TREE.build_mafft_command("/tools/mafft", "auto", combined) == [
        "/tools/mafft", "--auto", str(combined)
    ]


def test_alignment_validation_catches_missing_sequence(tmp_path: Path) -> None:
    source = tmp_path / "input.faa"
    alignment = tmp_path / "aligned.faa"
    write_fasta(source, [("one", "MAAA"), ("two", "MBBB")])
    records = TREE.read_fasta(source)
    write_fasta(alignment, [("one", "MA-A")])
    with pytest.raises(TREE.TreeError, match="missing=.*two"):
        TREE.validate_alignment(alignment, records)


def test_alignment_validation_requires_equal_lengths(tmp_path: Path) -> None:
    source = tmp_path / "input.faa"
    alignment = tmp_path / "aligned.faa"
    write_fasta(source, [("one", "MAAA"), ("two", "MBBB")])
    records = TREE.read_fasta(source)
    write_fasta(alignment, [("one", "MA-A"), ("two", "MBB--")])
    with pytest.raises(TREE.TreeError, match="equal lengths"):
        TREE.validate_alignment(alignment, records)


def test_iqtree_auto_prefers_iqtree2_then_falls_back() -> None:
    both = {"iqtree2": "/tools/iqtree2", "iqtree": "/tools/iqtree"}
    assert TREE.resolve_iqtree_executable("auto", both.get) == "/tools/iqtree2"
    fallback = {"iqtree": "/tools/iqtree"}
    assert TREE.resolve_iqtree_executable("auto", fallback.get) == "/tools/iqtree"


def test_iqtree_command_passes_model_support_and_threads(tmp_path: Path) -> None:
    alignment = tmp_path / "hd_tree.aligned.faa"
    prefix = tmp_path / "hd_tree"
    command = TREE.build_iqtree_command(
        "/tools/iqtree2", alignment, prefix, "Q.MAMMAL+F+R5", 1000, 1000, 8
    )
    assert command == [
        "/tools/iqtree2", "-s", str(alignment), "-m", "Q.MAMMAL+F+R5",
        "-B", "1000", "--alrt", "1000", "-T", "8",
        "--prefix", str(prefix),
    ]


@pytest.mark.parametrize("bootstrap", [0, None])
def test_zero_or_null_bootstrap_is_omitted(tmp_path: Path, bootstrap: int | None) -> None:
    command = TREE.build_iqtree_command(
        "iqtree2", tmp_path / "a.faa", tmp_path / "tree", "MFP",
        bootstrap, 0, "AUTO",
    )
    assert "-B" not in command
    assert "--alrt" not in command


def test_auto_threads_use_slurm_allocation_and_explicit_threads_are_capped() -> None:
    assert TREE.resolve_threads("AUTO", {"SLURM_CPUS_PER_TASK": "8"}) == 8
    assert TREE.resolve_threads(16, {"SLURM_CPUS_PER_TASK": "8"}) == 8
    assert TREE.resolve_threads("AUTO", {}) == "AUTO"


def test_pipeline_writes_audits_and_uses_aligned_fasta_for_iqtree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fasta = tmp_path / "proteins.faa"
    write_fasta(fasta, [("one", "MAAA"), ("two", "MBBB"), ("three", "MCCC")])
    config = TREE.load_config(
        write_config(tmp_path, [fasta], iqtree__bootstrap_replicates=0,
                     iqtree__alrt_replicates=0)
    )
    monkeypatch.setattr(TREE, "resolve_executable", lambda configured: "/fake/mafft")
    monkeypatch.setattr(
        TREE, "resolve_iqtree_executable", lambda configured: "/fake/iqtree2"
    )
    monkeypatch.setattr(TREE, "executable_version", lambda executable: "test-version")

    def fake_mafft(command: list[str], alignment: Path, log: Path) -> int:
        alignment.write_text(Path(command[-1]).read_text(encoding="utf-8"), encoding="utf-8")
        log.write_text("mock MAFFT\n", encoding="utf-8")
        return 0

    observed_iqtree: list[str] = []

    def fake_iqtree(command: list[str], runner_log: Path) -> int:
        observed_iqtree.extend(command)
        runner_log.write_text("mock IQ-TREE\n", encoding="utf-8")
        prefix = Path(command[command.index("--prefix") + 1])
        Path(str(prefix) + ".treefile").write_text("(one,two,three);\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(TREE, "run_mafft", fake_mafft)
    monkeypatch.setattr(TREE, "run_iqtree", fake_iqtree)
    summary = TREE.run_pipeline(config)
    output = tmp_path / "out"
    assert summary["status"] == "completed"
    assert summary["alignment_sequence_count"] == 3
    assert summary["alignment_length"] == 4
    assert observed_iqtree[observed_iqtree.index("-s") + 1] == str(
        output / "hd_tree.aligned.faa"
    )
    assert (output / "hd_tree.input.faa").is_file()
    assert (output / "hd_tree.sequence_manifest.tsv").is_file()
    assert (output / "run_config.resolved.yaml").is_file()
    assert (output / "run_summary.json").is_file()


def test_sbatch_activates_iqtree_and_uses_fixed_config_without_arguments() -> None:
    text = (ROOT / "scripts" / "tree" / "run_tree.sh").read_text(encoding="utf-8")
    assert "conda activate iqtree" in text
    assert 'CONFIG_PATH="${PROJECT_ROOT}/configs/tree.yaml"' in text
    assert "if [[ $# -ne 0 ]]" in text
    assert "CONFIG=$1" not in text
    assert '"$@"' not in text
    assert 'python scripts/tree/build_tree.py --config "${CONFIG_PATH}"' in text
    assert "--gres=gpu" not in text
