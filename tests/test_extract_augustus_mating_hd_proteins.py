from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1]
    / "src/preprocessing/genbank/extract_augustus_mating_hd_proteins.py"
)
SPEC = importlib.util.spec_from_file_location("extract_augustus_mating_hd_proteins", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
extractor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extractor
SPEC.loader.exec_module(extractor)

try:
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import CompoundLocation, FeatureLocation, SeqFeature
    from Bio.SeqRecord import SeqRecord
except ImportError:  # pragma: no cover - depends on the active environment.
    SeqIO = None


def bio_required() -> None:
    if SeqIO is None:
        raise unittest.SkipTest("Biopython is required for GenBank extraction tests")


class GenBankExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        bio_required()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def source(self, length: int = 30, strain: str = "GCA_001599475", locus: str = "mat_Aa", note: str | None = None):
        return SeqFeature(
            FeatureLocation(0, length),
            type="source",
            qualifiers={
                "organism": ["Schizophyllum commune"],
                "strain": [strain],
                "mol_type": ["genomic DNA"],
                "note": [note or f"locus={locus}; scaffold=ctg1; reverse_complemented=no"],
            },
        )

    def cds(self, location, gene: str = "g775", product: str = "mating type protein HD2 (Augustus, HMM-supported)", note: str = "source=Augustus de novo prediction; model=Schco3 (Robin Ohm)", **qualifiers):
        data = {"gene": [gene], "product": [product], "note": [note]}
        data.update({key: [str(value)] for key, value in qualifiers.items()})
        return SeqFeature(location, type="CDS", qualifiers=data)

    def record(self, seq: str = "ATGAAATAA", locus: str = "mat_Aa", features=None, strain: str = "GCA_001599475"):
        rec = SeqRecord(Seq(seq), id=f"{strain}_{locus}", name="ctg1", description="")
        rec.annotations["molecule_type"] = "DNA"
        rec.features = [self.source(len(seq), strain=strain, locus=locus)]
        if features:
            rec.features.extend(features)
        return rec

    def write_genbank(self, path: Path, records) -> None:
        with path.open("w", encoding="utf-8") as handle:
            SeqIO.write(records, handle, "genbank")

    def reverse_complement_compound_record(self, coding_sequence: str, locus: str = "mat_Ab"):
        first = coding_sequence[:300]
        second = coding_sequence[300:700]
        third = coding_sequence[700:]
        intron = "ccc"
        genomic = (
            str(Seq(first).reverse_complement())
            + intron
            + str(Seq(second).reverse_complement())
            + intron
            + str(Seq(third).reverse_complement())
        )
        first_end = len(first)
        second_start = first_end + len(intron)
        second_end = second_start + len(second)
        third_start = second_end + len(intron)
        third_end = third_start + len(third)
        location = CompoundLocation([
            FeatureLocation(0, first_end, strand=-1),
            FeatureLocation(second_start, second_end, strand=-1),
            FeatureLocation(third_start, third_end, strand=-1),
        ])
        return self.record(genomic, locus=locus, features=[self.cds(location, gene="g166")], strain="SAMN10864781")

    def test_parses_strain_from_source_feature(self) -> None:
        meta = extractor.parse_source_metadata(self.record())
        self.assertEqual(meta.strain, "GCA_001599475")

    def test_parses_locus_mat_aa(self) -> None:
        self.assertEqual(extractor.parse_source_metadata(self.record(locus="mat_Aa")).locus, "mat_Aa")

    def test_parses_locus_mat_ab(self) -> None:
        self.assertEqual(extractor.parse_source_metadata(self.record(locus="mat_Ab")).locus, "mat_Ab")

    def test_parses_multiline_source_note_reconstructed_by_biopython(self) -> None:
        rec = self.record(locus="mat_Ab")
        rec.features[0].qualifiers["note"] = ["locus=mat_Ab; scaffold=BCGZ01000002.1; scaffold_positions=1-30; reverse_complemented=yes"]
        path = self.root / "wrapped.gbk"
        self.write_genbank(path, [rec])
        parsed = next(SeqIO.parse(str(path), "genbank"))
        self.assertEqual(extractor.parse_source_metadata(parsed).locus, "mat_Ab")

    def test_qualifying_augustus_hd1_cds(self) -> None:
        feature = self.cds(FeatureLocation(0, 9), gene="g774", product="mating type protein HD1")
        self.assertTrue(extractor.detect_augustus_source(feature))
        self.assertEqual(extractor.parse_mating_hd_product(feature)[1], "HD1")

    def test_qualifying_augustus_hd2_cds(self) -> None:
        feature = self.cds(FeatureLocation(0, 9), gene="g775")
        self.assertEqual(extractor.parse_mating_hd_product(feature)[1], "HD2")

    def test_excludes_miniprot_hd_products(self) -> None:
        feature = self.cds(FeatureLocation(0, 9), note="source=miniprot")
        self.assertFalse(extractor.detect_augustus_source(feature))

    def test_excludes_augustus_hypothetical_products(self) -> None:
        feature = self.cds(FeatureLocation(0, 9), product="hypothetical protein")
        self.assertEqual(extractor.parse_mating_hd_product(feature), (False, "", "hypothetical protein"))

    def test_product_with_augustus_hmm_suffix_matches(self) -> None:
        feature = self.cds(FeatureLocation(0, 9), product="mating type protein HD1 (Augustus, HMM-supported)")
        self.assertEqual(extractor.parse_mating_hd_product(feature)[1], "HD1")

    def test_forward_single_exon_cds(self) -> None:
        rec = self.record(features=[self.cds(FeatureLocation(0, 9, strand=1))])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "a.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")
        self.assertEqual(proteins[0].strand, "+")

    def test_reverse_complement_cds(self) -> None:
        rec = self.record("TTATTTCAT", features=[self.cds(FeatureLocation(0, 9, strand=-1))])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "a.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")
        self.assertEqual(proteins[0].strand, "-")

    def test_forward_join_cds(self) -> None:
        location = CompoundLocation([FeatureLocation(0, 3, strand=1), FeatureLocation(6, 9, strand=1), FeatureLocation(12, 15, strand=1)])
        rec = self.record("ATGcccAAAcccTAA", features=[self.cds(location)])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "join.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")

    def test_complement_join_cds(self) -> None:
        location = CompoundLocation([FeatureLocation(0, 3, strand=-1), FeatureLocation(6, 9, strand=-1), FeatureLocation(12, 15, strand=-1)])
        rec = self.record("CATcccTTTcccTTA", features=[self.cds(location)])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "cjoin.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")

    def test_biopython_handles_1_based_genbank_coordinates(self) -> None:
        rec = self.record("CATGAAATAAC", features=[self.cds(FeatureLocation(1, 10, strand=1))])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "coords.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")

    def test_codon_start_is_respected(self) -> None:
        rec = self.record("CATGAAATAA", features=[self.cds(FeatureLocation(0, 10, strand=1), codon_start=2)])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "codon.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MK")

    def test_transl_table_qualifier_is_used(self) -> None:
        rec = self.record("ATGTGATAA", features=[self.cds(FeatureLocation(0, 9, strand=1), transl_table=4)])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "table.gbk", 1, False)
        self.assertEqual(proteins[0].sequence, "MW")

    def test_removes_one_terminal_stop(self) -> None:
        rec = self.record(features=[self.cds(FeatureLocation(0, 9, strand=1))])
        proteins, *_ = extractor.process_genbank_record(rec, self.root / "stop.gbk", 1, False)
        self.assertEqual(proteins[0].terminal_stop_removed, 1)
        self.assertEqual(proteins[0].sequence, "MK")

    def test_detects_internal_stops(self) -> None:
        rec = self.record("ATGTAACCC", features=[self.cds(FeatureLocation(0, 9, strand=1))])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "internal.gbk", 1, False)
        self.assertEqual(proteins, [])
        self.assertIn("internal stop", issues[0])
        self.assertEqual(rows[0]["internal_stop_positions"], "2")

    def test_forward_1325_nt_cds_is_trimmed_to_1323_nt(self) -> None:
        seq = ("ATG" * 441) + "AA"
        rec = self.record(seq, features=[self.cds(FeatureLocation(0, len(seq), strand=1), gene="g1325")])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "trim1325.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].length_after_codon_start, 1325)
        self.assertEqual(proteins[0].terminal_trimmed_nt, 2)
        self.assertEqual(proteins[0].translated_cds_length, 1323)
        self.assertEqual(rows[0]["status"], "extracted_with_terminal_nt_trim")

    def test_reverse_complement_compound_911_nt_cds_is_trimmed_to_909_nt(self) -> None:
        coding = ("ATG" * 303) + "AA"
        rec = self.reverse_complement_compound_record(coding)
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "trim911.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].strand, "-")
        self.assertEqual(proteins[0].length_after_codon_start, 911)
        self.assertEqual(proteins[0].terminal_trimmed_nt, 2)
        self.assertEqual(proteins[0].translated_cds_length, 909)
        self.assertEqual(rows[0]["terminal_trimmed_nt"], 2)

    def test_2758_nt_cds_is_trimmed_to_2757_nt(self) -> None:
        seq = ("ATG" * 919) + "A"
        rec = self.record(seq, features=[self.cds(FeatureLocation(0, len(seq), strand=1), gene="g2758")])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "trim2758.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].terminal_trimmed_nt, 1)
        self.assertEqual(proteins[0].translated_cds_length, 2757)
        self.assertEqual(rows[0]["cds_remainder"], 1)

    def test_terminal_trimming_occurs_after_codon_start(self) -> None:
        seq = "C" + ("ATG" * 441) + "AA"
        rec = self.record(seq, features=[self.cds(FeatureLocation(0, len(seq), strand=1), gene="gcs", codon_start=2)])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "codontrim.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].original_extracted_cds_length, 1326)
        self.assertEqual(proteins[0].codon_start_trimmed_nt, 1)
        self.assertEqual(proteins[0].length_after_codon_start, 1325)
        self.assertEqual(proteins[0].terminal_trimmed_nt, 2)
        self.assertEqual(rows[0]["translated_cds_length"], 1323)

    def test_negative_strand_trim_removes_3_prime_end_of_extracted_cds(self) -> None:
        coding = "ATGAAA" + "CC"
        rec = self.record(str(Seq(coding).reverse_complement()), features=[self.cds(FeatureLocation(0, len(coding), strand=-1), gene="gminus")])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "minus.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].sequence, "MK")
        self.assertEqual(proteins[0].terminal_trimmed_nt, 2)
        self.assertEqual(rows[0]["status"], "extracted_with_terminal_nt_trim")

    def test_terminal_stop_removed_after_terminal_nt_trimming(self) -> None:
        seq = ("ATG" * 440) + "TAA" + "AA"
        rec = self.record(seq, features=[self.cds(FeatureLocation(0, len(seq), strand=1), gene="gstop")])
        proteins, _rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "stoptrim.gbk", 1, False)
        self.assertEqual(issues, [])
        self.assertEqual(proteins[0].terminal_trimmed_nt, 2)
        self.assertEqual(proteins[0].terminal_stop_removed, 1)
        self.assertEqual(len(proteins[0].sequence), 440)

    def test_internal_stops_still_error_after_terminal_nt_trimming(self) -> None:
        seq = "ATGTAA" + ("ATG" * 439) + "AA"
        rec = self.record(seq, features=[self.cds(FeatureLocation(0, len(seq), strand=1), gene="ginternal")])
        proteins, rows, _summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "internaltrim.gbk", 1, False)
        self.assertEqual(proteins, [])
        self.assertIn("internal stop", issues[0])
        self.assertEqual(rows[0]["terminal_trimmed_nt"], 2)
        self.assertEqual(rows[0]["translation_status"], "internal_stop")

    def test_terminal_nt_trimming_outputs_fasta_report_and_log_fields(self) -> None:
        aa_seq = ("ATG" * 441) + "AA"
        ab_seq = ("ATG" * 919) + "A"
        aa = self.root / "aa.gbk"
        ab = self.root / "ab.gbk"
        self.write_genbank(aa, [self.record(aa_seq, locus="mat_Aa", features=[self.cds(FeatureLocation(0, len(aa_seq), strand=1), gene="gAa")], strain="SAA")])
        self.write_genbank(ab, [self.record(ab_seq, locus="mat_Ab", features=[self.cds(FeatureLocation(0, len(ab_seq), strand=1), gene="gAb")], strain="SAB")])
        output = self.root / "out"
        log_file = self.root / "extract.log"
        with contextlib.redirect_stdout(io.StringIO()):
            status = extractor.main([
                "--input-genbank", str(aa),
                "--input-genbank", str(ab),
                "--output-dir", str(output),
                "--write-report",
                "--log-file", str(log_file),
            ])
        self.assertEqual(status, 0)
        self.assertTrue((output / "mat_Aa.faa").is_file())
        self.assertTrue((output / "mat_Ab.faa").is_file())
        report = (output / "genbank_hd_extraction_report.tsv").read_text(encoding="utf-8")
        self.assertIn("terminal_trimmed_nt", report)
        self.assertIn("extracted_with_terminal_nt_trim", report)
        self.assertIn("\t2\t1323\t", report)
        self.assertIn("\t1\t2757\t", report)
        log_text = log_file.read_text(encoding="utf-8")
        self.assertIn("removed 2 nucleotide(s) from the CDS 3-prime end", log_text)
        self.assertIn("final_translated_cds_length=1323", log_text)

    def test_file_with_no_qualifying_genes(self) -> None:
        rec = self.record(features=[self.cds(FeatureLocation(0, 9), product="glycosyltransferase family 8 protein")])
        proteins, rows, summary, issues, _meta = extractor.process_genbank_record(rec, self.root / "none.gbk", 1, False)
        self.assertEqual(proteins, [])
        self.assertEqual(issues, [])
        self.assertEqual(summary.status, "no_qualifying_augustus_hd")
        self.assertEqual(rows[-1]["status"], "no_qualifying_augustus_hd")

    def test_strain_with_only_mat_aa_recovered(self) -> None:
        result = extractor.RunResult(proteins=[], strains_seen={"S1"}, files_seen_by_strain={"S1": {"mat_Aa"}})
        protein = extractor.ExtractedProtein(self.root / "a.gbk", "r", "S1", "mat_Aa", "g1", "HD1", "+", "[0:9](+)", "MK", "mating type protein HD1", 1, 1, 9, 2, 1)
        result.proteins.append(protein)
        result.recovered_by_strain_locus[("S1", "mat_Aa")] = [protein]
        path = self.root / "recovery.tsv"
        extractor.write_strain_recovery(path, result)
        text = path.read_text(encoding="utf-8")
        self.assertIn("S1\ttrue\tfalse\ttrue\tfalse", text)

    def test_strain_with_only_mat_ab_recovered(self) -> None:
        result = extractor.RunResult(strains_seen={"S2"}, files_seen_by_strain={"S2": {"mat_Ab"}})
        protein = extractor.ExtractedProtein(self.root / "b.gbk", "r", "S2", "mat_Ab", "g1", "HD2", "+", "[0:9](+)", "MK", "mating type protein HD2", 1, 1, 9, 2, 1)
        result.proteins.append(protein)
        result.recovered_by_strain_locus[("S2", "mat_Ab")] = [protein]
        path = self.root / "recovery.tsv"
        extractor.write_strain_recovery(path, result)
        self.assertIn("S2\tfalse\ttrue\tfalse\ttrue", path.read_text(encoding="utf-8"))

    def test_strain_with_both_loci_recovered(self) -> None:
        result = extractor.RunResult(strains_seen={"S3"}, files_seen_by_strain={"S3": {"mat_Aa", "mat_Ab"}})
        aa = extractor.ExtractedProtein(self.root / "aa.gbk", "r", "S3", "mat_Aa", "g1", "HD1", "+", "[0:9](+)", "MK", "mating type protein HD1", 1, 1, 9, 2, 1)
        ab = extractor.ExtractedProtein(self.root / "ab.gbk", "r", "S3", "mat_Ab", "g2", "HD2", "+", "[0:9](+)", "MK", "mating type protein HD2", 1, 1, 9, 2, 1)
        result.proteins.extend([aa, ab])
        result.recovered_by_strain_locus[("S3", "mat_Aa")] = [aa]
        result.recovered_by_strain_locus[("S3", "mat_Ab")] = [ab]
        path = self.root / "recovery.tsv"
        extractor.write_strain_recovery(path, result)
        self.assertIn("S3\ttrue\ttrue\ttrue\ttrue", path.read_text(encoding="utf-8"))

    def test_repeated_identical_protein_is_skipped(self) -> None:
        p1 = extractor.ExtractedProtein(self.root / "one.gbk", "r", "S", "mat_Aa", "g1", "HD1", "+", "loc1", "MK", "mating type protein HD1", 1, 1, 9, 2, 1)
        p2 = extractor.ExtractedProtein(self.root / "two.gbk", "r", "S", "mat_Aa", "g1", "HD1", "+", "loc2", "MK", "mating type protein HD1", 1, 1, 9, 2, 1)
        result = extractor.RunResult(proteins=[p1, p2])
        extractor.validate_duplicates(result, False)
        self.assertEqual(result.proteins, [p1])
        self.assertEqual(result.duplicate_skips, 1)

    def test_conflicting_duplicate_protein_is_reported(self) -> None:
        p1 = extractor.ExtractedProtein(self.root / "one.gbk", "r", "S", "mat_Aa", "g1", "HD1", "+", "loc1", "MK", "mating type protein HD1", 1, 1, 9, 2, 1)
        p2 = extractor.ExtractedProtein(self.root / "two.gbk", "r", "S", "mat_Aa", "g1", "HD1", "+", "loc2", "MR", "mating type protein HD1", 1, 1, 9, 2, 1)
        result = extractor.RunResult(proteins=[p1, p2])
        extractor.validate_duplicates(result, False)
        self.assertIn("conflicting duplicate", result.issues[0])

    def test_overlapping_input_directories_are_deduplicated(self) -> None:
        first = self.root / "inputs"
        nested = first / "nested"
        nested.mkdir(parents=True)
        gbk = nested / "same.gbk"
        gbk.write_text("", encoding="utf-8")
        files = extractor.discover_genbank_files([first, nested], [], recursive=True)
        self.assertEqual(files, [gbk.resolve()])

    def test_gzip_compressed_genbank_input(self) -> None:
        path = self.root / "input.gbk.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            SeqIO.write([self.record(features=[self.cds(FeatureLocation(0, 9, strand=1))])], handle, "genbank")
        result = extractor.process_genbank_file(path, 1, False, False)
        self.assertEqual(result.proteins[0].sequence, "MK")

    def test_atomic_cleanup_after_failure(self) -> None:
        rec1 = self.record(features=[self.cds(FeatureLocation(0, 9, strand=1), gene="g1")], strain="S")
        rec2 = self.record("ATGCGATAA", features=[self.cds(FeatureLocation(0, 9, strand=1), gene="g1")], strain="S")
        one = self.root / "one.gbk"
        two = self.root / "two.gbk"
        self.write_genbank(one, [rec1])
        self.write_genbank(two, [rec2])
        output = self.root / "out"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = extractor.main([
                "--input-genbank", str(one),
                "--input-genbank", str(two),
                "--output-dir", str(output),
            ])
        self.assertEqual(status, 1)
        self.assertFalse((output / "mat_Aa.faa").exists())
        self.assertFalse(list(output.glob("tmp*")))


if __name__ == "__main__":
    unittest.main()
