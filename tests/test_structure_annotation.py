"""Focused tests for AF3-to-PDB conversion and DSSP normalization."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from Bio.PDB import MMCIFIO
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = (
    ROOT
    / "scripts"
    / "structure_annotation"
    / "dssp"
    / "conversion.py"
)
DSSP_PATH = ROOT / "scripts" / "structure_annotation" / "dssp" / "run_dssp.py"
DSSP_SCRIPT = DSSP_PATH.with_name("run_dssp.sh")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CONVERSION = load_module("structure_pdb_conversion", CONVERTER_PATH)
DSSP = load_module("structure_dssp", DSSP_PATH)


def write_cif(
    path: Path,
    *,
    chain_id: str = "A",
    residue_numbers: tuple[int, ...] = (1, 2),
) -> None:
    structure = Structure(path.stem)
    model = Model(0)
    structure.add(model)
    chain = Chain(chain_id)
    model.add(chain)
    serial = 1
    for residue_offset, residue_number in enumerate(residue_numbers):
        residue = Residue((" ", residue_number, " "), "ALA", " ")
        chain.add(residue)
        for atom_name, element, coordinate_offset in (
            ("N", "N", 0.0),
            ("CA", "C", 1.0),
            ("C", "C", 2.0),
            ("O", "O", 3.0),
        ):
            residue.add(
                Atom(
                    atom_name,
                    np.array(
                        [
                            residue_offset * 4.0 + coordinate_offset,
                            float(residue_offset),
                            0.0,
                        ],
                        dtype=float,
                    ),
                    90.0,
                    1.0,
                    " ",
                    f"{atom_name:>4}",
                    serial,
                    element=element,
                )
            )
            serial += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(str(path))


def config_payload(tmp_path: Path, roots: list[Path]) -> dict[str, Any]:
    return {
        "stage": "dssp",
        "inputs": {"af3_output_dirs": [str(path) for path in roots]},
        "paths": {
            "structure_dir": str(tmp_path / "annotation" / "dssp" / "structures"),
            "temporary_dir": str(tmp_path / "annotation" / "dssp" / "tmp"),
            "dssp_raw_dir": str(tmp_path / "annotation" / "dssp" / "raw"),
            "dssp_table_dir": str(tmp_path / "annotation" / "dssp" / "tables"),
            "dssp_manifest_dir": str(tmp_path / "annotation" / "dssp" / "manifests"),
        },
        "conversion": {"process_top_ranked_only": True, "overwrite": False},
        "dssp": {"executable": "mkdssp", "overwrite": False},
        "validation": {
            "fail_on_duplicate_structure_ids": True,
            "fail_on_missing_model_cif": True,
            "fail_on_conversion_error": True,
            "fail_on_dssp_error": True,
        },
        "logging": {
            "level": "INFO",
            "log_file": str(tmp_path / "annotation" / "dssp.log"),
        },
    }


def load_test_config(tmp_path: Path, roots: list[Path]) -> dict[str, Any]:
    config_path = tmp_path / "structure.yaml"
    config_path.write_text(
        yaml.safe_dump(config_payload(tmp_path, roots), sort_keys=False),
        encoding="utf-8",
    )
    return DSSP.load_config(config_path, "dssp")


def conversion_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "inputs": config["inputs"],
        "paths": {
            "pdb_output_dir": config["paths"]["structure_dir"],
            "pdb_manifest_dir": config["paths"]["dssp_manifest_dir"],
        },
        "conversion": config["conversion"],
        "validation": config["validation"],
    }


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def dssp_line(
    index: int,
    residue_number: int,
    chain: str,
    amino_acid: str,
    code: str,
    accessibility: int,
) -> str:
    characters = list(" " * 120)

    def place(start: int, end: int, value: str) -> None:
        rendered = f"{value:>{end - start}}"
        characters[start:end] = rendered

    place(0, 5, str(index))
    place(5, 10, str(residue_number))
    characters[10] = " "
    characters[11] = chain
    characters[13] = amino_acid
    characters[16] = code
    place(34, 38, str(accessibility))
    place(38, 45, "0")
    place(46, 50, "0.0")
    place(50, 56, "0")
    place(57, 61, "0.0")
    place(61, 67, "0")
    place(68, 72, "0.0")
    place(72, 78, "0")
    place(79, 83, "0.0")
    place(103, 109, "-60.0")
    place(109, 115, "-45.0")
    return "".join(characters) + "\n"


def dssp_output(*codes: str) -> str:
    lines = ["HEADER TEST\n", "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC\n"]
    for index, code in enumerate(codes, start=1):
        lines.append(dssp_line(index, index, "A", "A", code, 53))
    return "".join(lines)


def test_top_ranked_discovery_ignores_seed_sample_and_supports_roots(
    tmp_path: Path,
) -> None:
    first_root = tmp_path / "batch1"
    second_root = tmp_path / "batch2"
    first = first_root / "job_alpha" / "job_alpha_model.cif"
    second = second_root / "job_beta" / "job_beta_model.cif"
    seed = (
        first_root
        / "job_alpha"
        / "seed-7_sample-0"
        / "job_alpha_seed-7_sample-0_model.cif"
    )
    for path in (first, second, seed):
        write_cif(path)

    discovered = CONVERSION.discover_model_cifs([first_root, second_root])
    assert [item.structure_id for item in discovered] == ["job_alpha", "job_beta"]
    assert [item.cif_path for item in discovered] == [first, second]


def test_structure_id_removes_only_model_suffix() -> None:
    name = "Aa4_HD1_pred_augustus_g284_p284_ScJCM22674_R_GCA_001599475_model.cif"
    assert CONVERSION.structure_id_from_cif(name) == name.removesuffix("_model.cif")


def test_duplicate_structure_ids_across_roots_are_detected(tmp_path: Path) -> None:
    roots = [tmp_path / "one", tmp_path / "two"]
    for root in roots:
        write_cif(root / "job" / "same_model.cif")
    with pytest.raises(CONVERSION.ConversionError, match="duplicate structure IDs"):
        CONVERSION.discover_model_cifs(roots)


def test_conversion_preserves_chain_numbering_count_atoms_and_source(
    tmp_path: Path,
) -> None:
    cif = tmp_path / "batch" / "target" / "target_model.cif"
    write_cif(cif, chain_id="A", residue_numbers=(5, 7))
    original = cif.read_bytes()
    item = CONVERSION.ModelInput("target", cif.parent, cif)
    result = CONVERSION.convert_one(item, tmp_path / "pdb")
    pdb = tmp_path / "pdb" / "target.pdb"

    assert cif.read_bytes() == original
    assert any(line.startswith("ATOM  ") for line in pdb.read_text().splitlines())
    assert result.manifest_row["residue_count_cif"] == 2
    assert result.manifest_row["residue_count_pdb"] == 2
    assert [row["pdb_chain_id"] for row in result.mapping_rows] == ["A", "A"]
    assert [row["pdb_residue_number"] for row in result.mapping_rows] == [5, 7]
    assert [row["sequence_index"] for row in result.mapping_rows] == [1, 2]
    assert {row["mapping_status"] for row in result.mapping_rows} == {"identity"}


def test_long_cif_chain_is_explicitly_mapped(tmp_path: Path) -> None:
    cif = tmp_path / "batch" / "target" / "target_model.cif"
    write_cif(cif, chain_id="protein_chain", residue_numbers=(1,))
    result = CONVERSION.convert_one(
        CONVERSION.ModelInput("target", cif.parent, cif), tmp_path / "pdb"
    )
    assert result.manifest_row["mapping_required"] == "true"
    assert result.mapping_rows[0]["cif_chain_id"] == "protein_chain"
    assert result.mapping_rows[0]["pdb_chain_id"] == "A"
    assert result.mapping_rows[0]["mapping_status"] == "chain_remapped"


def test_conversion_run_writes_mapping_and_manifest(tmp_path: Path) -> None:
    root = tmp_path / "batch"
    write_cif(root / "target" / "target_model.cif")
    config = load_test_config(tmp_path, [root])
    summary = CONVERSION.run_conversion(conversion_config(config))
    assert summary == {"discovered": 1, "converted": 1, "skipped": 0, "failed": 0}
    mapping = read_tsv(
        Path(config["paths"]["dssp_manifest_dir"]) / "pdb_residue_mapping.tsv"
    )
    manifest = read_tsv(
        Path(config["paths"]["dssp_manifest_dir"])
        / "pdb_conversion_manifest.tsv"
    )
    assert len(mapping) == 2
    assert manifest[0]["conversion_status"] == "converted"


def test_strict_shared_yaml_rejects_unknown_keys(tmp_path: Path) -> None:
    root = tmp_path / "batch"
    root.mkdir()
    payload = config_payload(tmp_path, [root])
    payload["dssp"]["invented"] = True
    config_path = tmp_path / "structure.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(DSSP.StructureAnnotationError, match="unknown keys"):
        DSSP.load_config(config_path, "dssp")


def test_converted_pdb_discovery_and_version_specific_command(tmp_path: Path) -> None:
    pdb_dir = tmp_path / "pdb"
    pdb_dir.mkdir()
    (pdb_dir / "b.pdb").write_text("ATOM\n", encoding="utf-8")
    (pdb_dir / "a.pdb").write_text("ATOM\n", encoding="utf-8")
    assert [path.name for path in DSSP.discover_pdbs(pdb_dir)] == ["a.pdb", "b.pdb"]
    assert DSSP.build_dssp_command("mkdssp", pdb_dir / "a.pdb", (4, 4, 0)) == [
        "mkdssp",
        "--output-format=dssp",
        str(pdb_dir / "a.pdb"),
    ]
    assert DSSP.build_dssp_command("mkdssp", pdb_dir / "a.pdb", (3, 0, 0)) == [
        "mkdssp",
        str(pdb_dir / "a.pdb"),
    ]


@pytest.mark.parametrize("code", ["H", "G", "I"])
def test_helix_codes(code: str) -> None:
    assert DSSP.simplified_secondary_structure(code) == "helix"


@pytest.mark.parametrize("code", ["E", "B"])
def test_strand_codes(code: str) -> None:
    assert DSSP.simplified_secondary_structure(code) == "strand"


@pytest.mark.parametrize("code", ["T", "S", "", " ", "-", "P"])
def test_coil_codes(code: str) -> None:
    assert DSSP.simplified_secondary_structure(code) == "coil"


def test_dssp_mapping_preserves_raw_code_and_uses_full_residue_key(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "target.dssp"
    raw.write_text(dssp_output("H"), encoding="utf-8")
    mapping = {
        ("target", "A", 1, ""): {
            "sequence_index": "17",
        }
    }
    rows = DSSP.parse_and_map_dssp(raw, "target", mapping)
    assert rows[0]["sequence_index"] == 17
    assert rows[0]["dssp_code"] == "H"
    assert rows[0]["secondary_structure_class"] == "helix"
    assert rows[0]["absolute_accessibility"] == 53
    assert rows[0]["relative_accessibility"] == "0.500000"


def test_annotation_run_produces_aggregate_table(tmp_path: Path) -> None:
    root = tmp_path / "batch"
    write_cif(root / "target" / "target_model.cif")
    config = load_test_config(tmp_path, [root])
    raw = dssp_output("H", "E")

    def fake_runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, "mkdssp version 4.4.0\n", "")
        return subprocess.CompletedProcess(command, 0, raw, "")

    summary = DSSP.run_pipeline(config, runner=fake_runner)
    assert summary == {
        "discovered": 1,
        "converted": 1,
        "conversion_skipped": 0,
        "annotated": 1,
        "dssp_skipped": 0,
        "failed": 0,
    }
    assert not Path(config["paths"]["temporary_dir"]).exists()
    assert (Path(config["paths"]["structure_dir"]) / "target.pdb").exists()
    master = read_tsv(
        Path(config["paths"]["dssp_table_dir"]) / "dssp_all_residues.tsv"
    )
    assert [row["secondary_structure_class"] for row in master] == [
        "helix",
        "strand",
    ]
    assert [row["sequence_index"] for row in master] == ["1", "2"]


def test_failed_dssp_command_does_not_create_successful_table(tmp_path: Path) -> None:
    cif = tmp_path / "batch" / "target" / "target_model.cif"
    write_cif(cif, residue_numbers=(1,))
    conversion = CONVERSION.convert_one(
        CONVERSION.ModelInput("target", cif.parent, cif), tmp_path / "pdb"
    )
    mapping = {
        ("target", "A", 1, ""): {"sequence_index": "1"},
    }

    def failed_runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 2, "", "bad structure")

    with pytest.raises(DSSP.DSSPError, match="exited with code 2"):
        DSSP.annotate_one(
            conversion.manifest_row["output_pdb"],
            tmp_path / "raw",
            tmp_path / "tables",
            "mkdssp",
            (4, 4, 0),
            mapping,
            runner=failed_runner,
        )
    assert not (tmp_path / "tables" / "target.dssp.tsv").exists()
    assert not (tmp_path / "raw" / "target.dssp").exists()


def test_merged_dssp_wrapper_is_a_fixed_cpu_job() -> None:
    dssp = DSSP_SCRIPT.read_text(encoding="utf-8")
    assert "#SBATCH --partition=biohpc_gen_normal" in dssp
    assert "#SBATCH --gres=gpu" not in dssp
    assert "configs/structure_annotation/dssp.yaml" in dssp
    assert '"${DSSP_ENV:-dssp}"' in dssp
