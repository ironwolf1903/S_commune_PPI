"""Scientific input identity, alias safety and chain-boundary contracts."""
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from esmfold2.common import parse_id, write_tsv, target_directory
from esmfold2.preparation.catalogue import deduplicate, make_pairs


def item(name, allele="Ab1", cluster="AbH1C01", sequence="ACDE", hd="HD1", source="predicted", slot=1):
    return {"protein_id": name, "allele": allele, "cluster_label": cluster,
            "sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "hd_type": hd, "hd_class": "Ab" + hd, "sublocus": "Ab", "source": source,
            "gene_slot": slot, "hd_gene": f"{hd}_{slot}", "length": len(sequence)}


def test_exact_dedup_requires_both_allele_and_cluster():
    records = [item("pred"), item("ref", source="reference"),
               item("different_allele", allele="Ab4"), item("different_cluster", cluster="AbH1C02"),
               item("different_sequence", sequence="ACDF"), item("fragment", sequence="ACD")]
    targets, mapping = deduplicate(records)
    assert len(targets) == 5 and len(mapping) == 6
    shared = next(t for t in targets if t["member_count"] == 2)
    assert shared["protein_id"] == "ref"
    assert shared["predicted_count"] == shared["reference_count"] == 1
    reversed_targets, reversed_map = deduplicate(list(reversed(records)))
    assert targets == reversed_targets and mapping == reversed_map
    assert len({t["relative_directory"] for t in targets}) == 5


def test_conflicting_slot_cannot_be_silently_collapsed():
    with pytest.raises(ValueError, match="different gene slots"):
        deduplicate([item("a"), item("b", slot=2)])


@pytest.mark.parametrize("token", ["HD1.2", "HD1-2"])
def test_numbered_headers(token):
    metadata = parse_id(f"Ab6_{token}_ref_T6", "reference")
    assert metadata["gene_slot"] == 2 and metadata["hd_type"] == "HD1"


def test_multimer_aliases_and_chain_identity(tmp_path):
    targets, _ = deduplicate([item("pred"), item("ref", source="reference"),
                              item("partner", hd="HD2", cluster="AbH2C02", sequence="FGHI")])
    path = tmp_path / "pairs.tsv"
    write_tsv(path, [{"pair_id": "test", "protein_a": "partner", "protein_b": "pred",
                      "expected_label": "unknown"}],
              ["pair_id", "protein_a", "protein_b", "expected_label"])
    pairs = make_pairs(targets, path, 20)
    assert [(c["chain_id"], c["protein_id"]) for c in pairs[0]["chains"]] == [("A", "ref"), ("B", "partner")]
    assert pairs[0]["sequence"] == "ACDEFGHI"
    assert pairs[0]["sequence_sha256"] != hashlib.sha256(b"ACDEFGHI").hexdigest()
    with pytest.raises(ValueError, match="Combined complex length"):
        make_pairs(targets, path, 4)
    with pytest.raises(ValueError, match="requires"):
        make_pairs(targets, None, 20)


def test_reversed_pair_is_rejected(tmp_path):
    targets, _ = deduplicate([item("a"), item("b", hd="HD2", cluster="AbH2C01")])
    path = tmp_path / "pairs.tsv"
    write_tsv(path, [{"pair_id": "first", "protein_a": "a", "protein_b": "b"},
                    {"pair_id": "reversed", "protein_a": "b", "protein_b": "a"}],
              ["pair_id", "protein_a", "protein_b"])
    with pytest.raises(ValueError, match="Duplicate deduplicated pair"):
        make_pairs(targets, path, 20)


def test_safe_paths(tmp_path):
    with pytest.raises(ValueError, match="Unsafe"):
        target_directory(tmp_path, {"relative_directory": "../../escape"})
