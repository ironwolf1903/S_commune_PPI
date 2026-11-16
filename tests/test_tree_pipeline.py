"""Staged allele-tree data contracts; no production inference on login nodes."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np
import pytest
import yaml
from Bio import Phylo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.tree.shared.common import DEFAULTS, load_config, parse_identifier, read_fasta, selected_classes


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "tree" / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREP = load_module("tree_prepare", "01_prepare/prepare_inputs.py")
ALIGN = load_module("tree_align", "02_alignment/align_proteins.py")
INFER = load_module("tree_infer", "03_inference/infer_trees.py")


def member(identifier, allele="Aa2", sequence="ACDEFG", role="predicted", hd_class="AaHD1"):
    return dict(original_protein_id=identifier, assigned_protein_id=identifier, allele=allele,
        sublocus="mat_" + hd_class[:2], hd_type=hd_class[2:], hd_class=hd_class,
        role=role, sequence=sequence, residue_h5="cached.h5", residue_dataset="proteins/test",
        source_dataset="test")


def test_identifier_and_selected_classes():
    assert parse_identifier("AaNOVEL002_HD1_pred_augustus_test__hash_abcd") == ("AaNOVEL002", "AaHD1")
    assert parse_identifier("AbNOVEL004_HD1-2_pred_augustus_test") == ("AbNOVEL004", "AbHD1")
    assert parse_identifier("Ab6_HD2.1_ref_ncbi_R6") == ("Ab6", "AbHD2")
    with pytest.raises(ValueError, match="Cannot parse"):
        parse_identifier("CcHD1")
    assert selected_classes(DEFAULTS) == ["AaHD1", "AaHD2"]


def test_config_strict_unknown_keys_and_fraction_validation(tmp_path):
    path = tmp_path / "pipeline.yaml"
    payload = dict(inputs=dict(embedding_config="generation.yaml", allele_assignments="assignments.tsv"),
                   output=dict(directory="outputs"))
    path.write_text(yaml.safe_dump(payload))
    config = load_config(path)
    assert config["preparation"]["region"] == "full_length"
    assert config["output"]["directory"] == str(tmp_path / "outputs")
    payload["mafft"] = {}
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(path)
    del payload["mafft"]
    payload["inference"] = dict(site_filter=dict(minimum_occupancy=5))
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="fraction"):
        load_config(path)


@pytest.mark.parametrize("auto_threads", [False, True, "true", 1, None])
def test_config_inference_auto_threads_requires_boolean(tmp_path, auto_threads):
    path = tmp_path / "pipeline.yaml"
    payload = dict(inputs=dict(embedding_config="generation.yaml", allele_assignments="assignments.tsv"),
                   output=dict(directory="outputs"), inference=dict(auto_threads=auto_threads))
    path.write_text(yaml.safe_dump(payload))
    if isinstance(auto_threads, bool):
        assert load_config(path)["inference"]["auto_threads"] is auto_threads
    else:
        with pytest.raises(ValueError, match="inference.auto_threads must be a boolean"):
            load_config(path)


def test_config_inference_rejects_unknown_thread_option(tmp_path):
    path = tmp_path / "pipeline.yaml"
    payload = dict(inputs=dict(embedding_config="generation.yaml", allele_assignments="assignments.tsv"),
                   output=dict(directory="outputs"), inference=dict(automatic_threads=True))
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="unknown keys.*automatic_threads"):
        load_config(path)


@pytest.mark.parametrize("auto_threads", [False, True])
def test_inference_command_cpu_budget_and_scientific_options(monkeypatch, tmp_path, auto_threads):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    options = copy.deepcopy(DEFAULTS["inference"])
    options["auto_threads"] = auto_threads
    tree_input, prefix = tmp_path / "input.faa", tmp_path / "iqtree"
    command = INFER.inference_command(options, "iqtree3", tree_input, prefix)
    expected_threads = ["-T", "AUTO", "--threads-max", "16"] if auto_threads else ["-T", "16"]
    assert command == ["iqtree3", "-s", str(tree_input), "-st", "AA", "-m", "MFP",
        *expected_threads, "-seed", "42", "--prefix", str(prefix), "--redo", "--keep-ident",
        "-B", "1000", "--alrt", "1000"]
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    with pytest.raises(ValueError, match="exceeds Slurm allocation"):
        INFER.inference_command(options, "iqtree3", tree_input, prefix)


def test_exact_dedup_preserves_cross_allele_memberships_and_counts():
    records = [member("Aa2_HD1_first"), member("Aa2_HD1_second"),
               member("Aa3_HD1_third", allele="Aa3"),
               member("Aa2_HD1_variant", sequence="ACDEFA")]
    catalog, leaves, membership = PREP.deduplicate(records)
    assert len(leaves) == 2
    shared = next(row for row in leaves if row["sequence"] == "ACDEFG")
    assert shared["n_sequences"] == 3
    assert shared["alleles"] == "Aa2;Aa3"
    aa2 = [row for row in membership if row["leaf_id"] == shared["leaf_id"] and row["allele"] == "Aa2"]
    aa3 = [row for row in membership if row["leaf_id"] == shared["leaf_id"] and row["allele"] == "Aa3"]
    assert len(aa2) == 2 and aa2[0]["allele_sequence_count"] == 2
    assert aa3[0]["allele_sequence_count"] == 1
    assert ".v" in aa2[0]["label"] and ".v" not in aa3[0]["label"]
    assert PREP.deduplicate(list(reversed(records))) == (catalog, leaves, membership)


def test_dedup_never_crosses_hd_classes_or_merges_outgroup_identity():
    records = [member("Aa2_HD1_one"), member("Aa2_HD2_one", hd_class="AaHD2")]
    assert len(PREP.deduplicate(records)[1]) == 2
    with pytest.raises(ValueError, match="outgroup is identical"):
        PREP.deduplicate([records[0], member("CcHD1", allele="", role="outgroup")])


def test_dedup_can_be_disabled_but_never_merges_invalid_sequences():
    records = [member("Aa2_HD1_one"), member("Aa2_HD1_two")]
    assert len(PREP.deduplicate(records, enabled=False)[1]) == 2
    with pytest.raises(ValueError, match="gap/stop/invalid"):
        PREP.deduplicate([member("Aa2_HD1_stop", sequence="M-XX*")])


def test_assignment_join_uses_exact_original_id_and_assigned_name():
    original = "Aax_HD1_pred_augustus_one__hash_abcdef"
    renamed = "Aa7_HD1_pred_augustus_one__hash_abcdef"
    source = member(original)
    row = dict(original_protein_id=original, renamed_protein_id=renamed,
               assigned_allele="Aa7", inferred_sublocus="mat_Aa", hd_type="HD1")
    joined = PREP.join_assignments({original: source}, [row], {"AaHD1", "AaHD2"}, False)
    assert joined[0]["original_protein_id"] == original
    assert joined[0]["assigned_protein_id"] == renamed
    assert joined[0]["allele"] == "Aa7"
    with pytest.raises(ValueError, match="missing from embedding cache"):
        PREP.join_assignments({}, [row], {"AaHD1", "AaHD2"}, False)
    with pytest.raises(ValueError, match="disagrees"):
        PREP.join_assignments({original: source}, [row | dict(assigned_allele="Aa8")], {"AaHD1"}, False)
    assert PREP.join_assignments({}, [row | dict(assigned_allele="")], {"AaHD1"}, False) == []


def test_alignment_validates_complete_coverage_residues_and_gap_masks():
    original = {"p1": "ACD", "p2": "AD"}
    aligned = {"p1": "ACD", "p2": "A-D"}
    indices = ALIGN.validate_alignment(aligned, original)
    np.testing.assert_array_equal(indices, [[0, 1, 2], [0, -1, 1]])
    with pytest.raises(ValueError, match="changed amino acids"):
        ALIGN.validate_alignment({"p1": "ACD", "p2": "A-C"}, original)
    with pytest.raises(ValueError, match="exactly all unique"):
        ALIGN.validate_alignment({"p1": "ACD"}, original)


def test_alignment_quality_occupancy_and_ambiguity():
    qc = ALIGN.alignment_quality({"p1": "ACX-", "p2": "A---"})
    assert [row["occupancy"] for row in qc] == [1, .5, .5, 0]
    assert qc[2]["ambiguous_fraction"] == 1
    assert qc[0]["normalized_entropy"] == 0


def test_vcmsa_adapter_tensor_shapes_padding_and_stable_order(tmp_path):
    _, leaves, _ = PREP.deduplicate([member("Aa2_HD1_first", sequence="ACD"),
                                   member("Aa3_HD1_second", allele="Aa3", sequence="AD")])
    arrays = [np.full((len(row["sequence"]), 4), index + 1, dtype=np.float32) for index, row in enumerate(leaves)]
    aliases, fasta, embeddings = ALIGN.write_vcmsa_inputs(leaves, arrays, tmp_path)
    assert list(aliases) == ["P000000", "P000001"]
    assert list(read_fasta(fasta)) == list(aliases)
    with embeddings.open("rb") as handle:
        cache = pickle.load(handle)
    assert cache["aa_embeddings"].shape == (2, 3, 4)
    assert cache["sequence_embeddings"].shape == (2, 4)
    for index, leaf in enumerate(leaves):
        length = len(leaf["sequence"])
        np.testing.assert_array_equal(cache["aa_embeddings"][index, :length], arrays[index])
        assert not cache["aa_embeddings"][index, length:].any()
        np.testing.assert_array_equal(cache["sequence_embeddings"][index], arrays[index].mean(axis=0))


def make_h5(path, identifier, sequence, values, model="test-model"):
    with h5py.File(path, "w") as handle:
        node = handle.create_dataset("proteins/test", data=values)
        node.attrs.update(protein_id=identifier, original_sequence=sequence, model_name=model)


def test_cached_embeddings_require_exact_identity_sequence_and_residue_shape(tmp_path):
    path = tmp_path / "cache.h5"
    leaf = dict(leaf_id="test", representative_original_id="original", sequence="ACD",
                residue_h5=str(path), residue_dataset="proteins/test")
    make_h5(path, "original", "ACD", np.ones((3, 4)))
    arrays, provenance = ALIGN.load_residue_arrays([leaf])
    assert arrays[0].shape == (3, 4) and provenance["dimension"] == 4
    make_h5(path, "original", "ACE", np.ones((3, 4)))
    with pytest.raises(ValueError, match="sequence differs"):
        ALIGN.load_residue_arrays([leaf])
    make_h5(path, "original", "ACD", np.ones((5, 4)))
    with pytest.raises(ValueError, match="shape mismatch"):
        ALIGN.load_residue_arrays([leaf])
    make_h5(path, "different", "ACD", np.ones((3, 4)))
    with pytest.raises(ValueError, match="ID mismatch"):
        ALIGN.load_residue_arrays([leaf])


def test_cached_embeddings_refuse_mixed_models(tmp_path):
    leaves = []
    for index in range(2):
        path = tmp_path / f"cache{index}.h5"
        make_h5(path, str(index), "ACD", np.ones((3, 4)), model=f"model{index}")
        leaves.append(dict(leaf_id=str(index), representative_original_id=str(index), sequence="ACD",
            residue_h5=str(path), residue_dataset="proteins/test"))
    with pytest.raises(ValueError, match="same embedding model"):
        ALIGN.load_residue_arrays(leaves)


def test_tree_filter_preserves_master_and_audits_columns():
    master = {"p1": "ACX-", "p2": "A---"}
    original = copy.deepcopy(master)
    quality = ALIGN.alignment_quality(master)
    filtered, audit = INFER.filter_alignment(master, quality, dict(minimum_occupancy=.5, maximum_ambiguous_fraction=.5))
    assert master == original
    assert filtered == {"p1": "AC", "p2": "A-"}
    assert [row["retained"] for row in audit] == [True, True, False, False]


def test_tree_filter_never_silently_drops_empty_outgroups():
    master = {"ingroup1": "AA--", "ingroup2": "AA--", "outgroup": "--AA"}
    with pytest.raises(ValueError, match="removes all informative residues"):
        INFER.filter_alignment(master, ALIGN.alignment_quality(master),
            dict(minimum_occupancy=.6, maximum_ambiguous_fraction=1))


def test_single_outgroup_root_preserves_leaf_distances(tmp_path):
    source, rooted = tmp_path / "unrooted.nwk", tmp_path / "rooted.nwk"
    source.write_text("((a:1,b:2):3,(c:2,out:4):1);")
    original = Phylo.read(source, "newick")
    info = INFER.root_tree(source, rooted, ["out"], True)
    result = Phylo.read(rooted, "newick")
    assert info["rooted"] and info["outgroups_monophyletic"]
    for left in ("a", "b", "c", "out"):
        for right in ("a", "b", "c", "out"):
            assert result.distance(left, right) == pytest.approx(original.distance(left, right))


def test_multiple_outgroup_monophyly_uses_unrooted_split_not_arbitrary_root(tmp_path):
    source, rooted = tmp_path / "unrooted.nwk", tmp_path / "rooted.nwk"
    source.write_text("(out1:1,out2:1,(a:1,b:1):1);")
    info = INFER.root_tree(source, rooted, ["out1", "out2"], True)
    assert info["rooted"] and info["outgroups_monophyletic"]


def test_nonmonophyletic_outgroups_are_never_forced(tmp_path):
    source, rooted = tmp_path / "unrooted.nwk", tmp_path / "rooted.nwk"
    source.write_text("((a:1,out1:1):1,(b:1,out2:1):1);")
    info = INFER.root_tree(source, rooted, ["out1", "out2"], True)
    assert not info["rooted"] and not info["outgroups_monophyletic"]
    assert "refusing forced rooting" in info["warning"]
    with pytest.raises(ValueError, match="missing"):
        INFER.root_tree(source, rooted, ["missing"], True)


def test_absent_outgroup_does_not_silently_midpoint_root(tmp_path):
    source, rooted = tmp_path / "unrooted.nwk", tmp_path / "rooted.nwk"
    source.write_text("((a:1,b:1):1,(c:1,d:1):1);")
    info = INFER.root_tree(source, rooted, [], True)
    assert not info["rooted"] and "No explicit outgroup" in info["warning"]


def test_outgroup_overlap_guard_rejects_too_little_shared_sequence():
    rows = INFER.outgroup_alignment_support({"a": "AAAA----", "b": "AAAA----", "out": "---AAAAA"}, ["out"],
        dict(minimum_shared_ingroup_sites=3, minimum_shared_fraction=.5))
    assert rows[0]["shared_canonical_sites"] == 1
    assert not rows[0]["passes_minimum_overlap"]
