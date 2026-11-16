"""Regression tests for PI mask reuse, disjoint arrays and collected HMM QC."""
import copy
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/hd_gene_prediction/00_softmask"))
sys.path.insert(0, str(ROOT / "scripts/hd_gene_prediction/04_prediction"))
from softmask import RepeatInterval, parse_repeatmasker, softmask, verify_hardmask, load_prepared_masks
from prepare_softmask import prepare
from validation import FullLengthThresholds, assign_hd_type, auxiliary_model_keys, AuxiliaryEvidence, DomainFragment, build_protein_validation
from hmmer import HmmHit, full_sequence_metrics, discover_homeodomain_models
from hd_gene_prediction.common.array_jobs import partition_units, prepare_plan, verify_plan, worker_keys
from hd_gene_prediction.common.provenance import sha256_file
import test_hd_prediction_stage as prediction_fixture
import test_hd_miniprot_stage as miniprot_fixture
STAGE = prediction_fixture.STAGE


def test_softmask_boundaries_preserve_sequence_and_gaps():
    intervals = [RepeatInterval("c", 0, 4, "TE", "LTR/Gypsy", "-"),
                 RepeatInterval("c", 3, 6, "TE2", "DNA", "+"),
                 RepeatInterval("c", 6, 9, "(AT)n", "Simple_repeat", "+")]
    original = "ACNGTAccc"
    result = softmask(original, intervals)
    assert result == "acNgtaccc"
    assert result.upper() == original.upper()
    with pytest.raises(ValueError):
        softmask(original, [replace(intervals[0], end=20)])


def test_repeatmasker_reverse_and_clipped_coordinates(tmp_path):
    path = tmp_path / "sample.out"
    path.write_text(" SW perc\nscore div\n\n100 0 0 0 ctg:900-1000 1 3 (97) C TE DNA (0) 9 1 1\n")
    repeats = parse_repeatmasker(path, {"ctg:900-1000": 100})
    assert (repeats[0].start, repeats[0].end, repeats[0].strand) == (0, 3, "-")
    # RepeatMasker coordinates are record-local even when the ID embeds a clip.
    assert softmask("A" * 100, repeats).startswith("aaaAAA")
    with pytest.raises(ValueError):
        parse_repeatmasker(path, {"different": 100})


def test_preparation_read_only_and_provenance_invalidates(tmp_path):
    regions, pi, output = tmp_path / "regions", tmp_path / "pi", tmp_path / "output"
    regions.mkdir()
    source = regions / "S.fasta"
    source.write_text(">ctg sample=S locus=mat_Aa clipped\nACGTACGTNN\n")
    reports = pi / "mat_Aa" / "S"
    reports.mkdir(parents=True)
    report = reports / "S.fasta.out"
    report.write_text("SW perc\nscore div\n10 0 0 0 ctg 2 4 (6) + TE DNA 1 3 (0) 1\n")
    hard = reports / "S.fasta.masked"
    hard.write_text(">ctg sample=S locus=mat_Aa clipped\nANNNACGTNN\n")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"inputs": {"fasta_globs": [str(source)], "annotations_root": str(pi)}, "output_root": str(output)}))
    hashes = {p: sha256_file(p) for p in (source, report, hard)}
    manifest = prepare(config)
    masks, repeats = load_prepared_masks(manifest)
    assert masks[(str(source), 1)] == "AcgtACGTNN"
    assert hashes == {p: sha256_file(p) for p in hashes}
    report.write_text(report.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="changed"):
        load_prepared_masks(manifest)


def test_hardmask_incompatible_bases_fail():
    original = [(1, "c", "ACGT")]
    verify_hardmask(original, [(1, "c", "ANNT")])
    for invalid in ([(1, "c", "ANNG")], [(1, "other", "ACGT")], [(1, "c", "ACG")]):
        with pytest.raises(ValueError):
            verify_hardmask(original, invalid)


def test_array_partitions_are_disjoint_and_frozen(tmp_path):
    weights = {"a": 900, "b": 500, "c": 300, "d": 20}
    groups = partition_units(weights, 2)
    assert sorted(k for g in groups for k in g) == sorted(weights)
    assert all(len(group) <= 2 for group in groups)
    assert groups == partition_units(dict(reversed(list(weights.items()))), 2)
    path = tmp_path / "plan.json"
    plan = prepare_plan(path, "stage", weights, 2, {"input": "hash"})
    assert plan["work_units_per_task"] == 2
    assert plan["work_unit_count"] == 4
    assert plan["task_count"] == 2
    assert worker_keys(plan, 0) == set(groups[0])
    verify_plan(path, "stage", weights, {"input": "hash"})
    with pytest.raises(ValueError):
        verify_plan(path, "stage", weights, {"input": "changed"})
    with pytest.raises(ValueError):
        worker_keys(plan, 99)
    with pytest.raises(FileExistsError):
        prepare_plan(path, "stage", weights, 2, {})


def test_ranking_metric_changes_assignment_and_ties_stay_unresolved():
    args = dict(hd1_evalue=1e-12, hd2_evalue=1e-20)
    thresholds = FullLengthThresholds(20, 20)
    assert assign_hd_type(70, 60, thresholds, **args).assignment == "HD1"
    assert assign_hd_type(70, 60, thresholds, ranking_metric="evalue", **args).assignment == "HD2"
    assert assign_hd_type(70, 60, thresholds, ranking_metric="evalue", hd1_evalue=0, hd2_evalue=0).assignment == "HD_unk"
    assert assign_hd_type(10, 15, thresholds, ranking_metric="evalue", **args).assignment == "HD_unk"


def test_full_sequence_metrics_are_distinct_from_domain_metrics():
    hit = HmmHit("p", "full_hd1", "HD1", 1e-30, 100, 1e-8, 30, 1, 2, 1, 10, 20, 30, 200, 100)
    assert full_sequence_metrics([hit, replace(hit, domain_index=2, domain_score=40)]) == (100, 1e-30)


def test_real_homeodomain_matrix_has_requested_exclusions():
    models = discover_homeodomain_models(ROOT / "hmmer/hmms/component/Homeodomain")
    assert len(models) == 6
    assert models["homeodomain_pfam"].minimum_score == 22.9
    assert models["homeodomain_cath"].maximum_domain_evalue == 1e-5
    assert set(auxiliary_model_keys("mat_Aa", "HD1", models)) == {"aa_hd1_nterm", "degenerate_hd1_homeodomain"}
    aa2 = set(auxiliary_model_keys("mat_Aa", "HD2", models))
    assert len(aa2) == 5 and "homeodomain_kn" not in aa2 and "degenerate_hd1_homeodomain" not in aa2
    for hd in ("HD1", "HD2"):
        assert set(auxiliary_model_keys("mat_Ab", hd, models)) == set(models) - {"degenerate_hd1_homeodomain"}


@pytest.mark.parametrize("nterm_end,expected", [(100, True), (130, False)])
def test_aa_nterm_order_and_pre_hd_length(nterm_end, expected):
    assignment = assign_hd_type(70, 10, FullLengthThresholds(20, 20))
    evidence = {
        "aa_hd1_nterm": AuxiliaryEvidence("aa_hd1_nterm", "PF12731", 40, 21.4, True, (DomainFragment(10, nterm_end, 40, best_evalue=1e-8),)),
        "degenerate_hd1_homeodomain": AuxiliaryEvidence("degenerate_hd1_homeodomain", "deg_hd1", 25, 0, True, (DomainFragment(106, 180, 25, best_evalue=1e-7),)),
    }
    result = build_protein_validation(sample="S", contig="c", candidate_id="a", protein_id="p", mat_sublocus="mat_Aa", assignment=assignment, auxiliary=evidence)
    assert result.pre_hd_length == 105
    assert result.nterm_before_homeodomain is expected
    assert result.hd_assignment == "HD1"
    assert result.validation_status == ("PASS" if expected else "PASS_WITH_WARNINGS")


def test_augustus_worker_does_not_run_hmm_qc(tmp_path):
    fixture = prediction_fixture.PredictionStageTests()
    fixture.setUp()
    try:
        unit = replace(fixture.unit, masked_sequence=fixture.sequence.lower())
        cfg = copy.deepcopy(STAGE.DEFAULT_CONFIG)
        cfg["pipeline"]["output_root"] = str(tmp_path)
        cfg["augustus"]["extrinsic_config"] = str(tmp_path / "extrinsic.cfg")
        def command(stage, argv, stdout, stderr):
            stdout.write_text("##gff-version 3\n")
            stderr.write_text("")

        with patch.object(STAGE, "run_command", side_effect=command), patch.object(STAGE, "parse_augustus_gff", return_value=[fixture.prediction()]), patch.object(STAGE, "validate_predictions") as qc:
            result = STAGE.process_work_unit(unit, cfg, Path("augustus"))
        qc.assert_not_called()
        assert result.predictions and not result.validations
        assert "--softmasking=1" in result.commands[0]["argv"]
        assert unit.input_fasta.read_text().splitlines()[1].islower()
    finally:
        fixture.tearDown()


def test_receipt_rejects_changed_raw_prediction(tmp_path):
    fixture = prediction_fixture.PredictionStageTests()
    fixture.setUp()
    try:
        unit = fixture.unit
        directory = STAGE.record_dir(tmp_path, unit)
        directory.mkdir(parents=True)
        STAGE.write_single_record_fasta(unit)
        (directory / "augustus.raw.gff3").write_text("##gff-version 3\n")
        (directory / "augustus.stderr.txt").write_text("")
        result = STAGE.PredictionWorkUnitResult(unit.record_key, "no_augustus_predictions")
        STAGE.write_prediction_receipt(tmp_path, unit, result, "signature")
        assert STAGE.load_prediction_receipt(tmp_path, unit, "signature").status == "no_augustus_predictions"
        (directory / "augustus.raw.gff3").write_text("changed")
        with pytest.raises(ValueError):
            STAGE.load_prediction_receipt(tmp_path, unit, "signature")
    finally:
        fixture.tearDown()


def test_array_collection_requires_all_workers_and_plots_before_qc(tmp_path, monkeypatch):
    """Exercise real plan/receipts, provenance and plotting with mock external tools."""
    fixture = prediction_fixture.PredictionStageTests()
    fixture.setUp()
    try:
        unit = fixture.unit
        cfg = STAGE.load_config(ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml")
        root = tmp_path / "hd_gene_prediction"
        cfg["pipeline"]["output_root"] = str(root)
        cfg["plots"]["output_root"] = str(tmp_path / "plots")
        cfg["execution"]["total_cpus"] = 2
        cfg["array"].update(work_units_per_task=1, max_concurrent_tasks=1, workers_per_task=2)
        source_config = tmp_path / "config.yaml"
        source_config.write_text(yaml.safe_dump(cfg))
        for name in ("hints_manifest", "softmask_manifest"):
            manifest = tmp_path / f"{name}.json"
            manifest.write_text("{}")
            cfg["upstream"][name] = str(manifest)
        plan = tmp_path / "plan.json"
        events = []
        monkeypatch.delenv("AUGUSTUS_CONFIG_PATH", raising=False)
        monkeypatch.delenv("HD_PIPELINE_LOG", raising=False)
        monkeypatch.setattr(STAGE, "configure_stage_logging", lambda *a, **kw: None)
        monkeypatch.setattr(STAGE, "load_config", lambda p: copy.deepcopy(cfg))
        monkeypatch.setattr(STAGE, "validate_upstream_manifest", lambda *a, **kw: {})
        monkeypatch.setattr(STAGE, "load_work_units", lambda *a: {unit.record_key: unit})
        monkeypatch.setattr("softmask.load_prepared_masks", lambda p: (
            {(str(unit.source_fasta), 1): unit.sequence.lower()},
            {(str(unit.source_fasta), 1): ()}))
        monkeypatch.setattr(STAGE, "resolve_executable", lambda *a: Path("/mock/executable"))
        monkeypatch.setattr(STAGE, "executable_version", lambda *a, **kw: "test-version")
        monkeypatch.setattr(STAGE, "parse_augustus_gff", lambda *a: [fixture.prediction()])

        def command(stage, argv, stdout, stderr):
            events.append("augustus")
            stdout.write_text("##gff-version 3\n")
            stderr.write_text("")

        def qc(*a, **kw):
            assert events[-1] == "plot"
            assert (root / "04_prediction/collected/collection.json").is_file()
            events.append("qc")
            return [fixture.validated()], [], []

        real_plot = STAGE.generate_plots

        def plot(*a, **kw):
            paths = real_plot(*a, **kw)
            assert paths and all(p.is_file() for p in paths)
            events.append("plot")
            return paths

        monkeypatch.setattr(STAGE, "run_command", command)
        monkeypatch.setattr(STAGE, "validate_predictions", qc)
        monkeypatch.setattr(STAGE, "generate_plots", plot)

        def run(phase):
            arguments = STAGE.parse_cli(["--config", str(source_config), "--phase", phase,
                                         "--array-plan", str(plan), "--array-index", "0"])
            return STAGE.run_stage(source_config, arguments)

        assert run("prepare") == 0
        with pytest.raises(FileNotFoundError):
            run("collect")
        assert events == []
        assert run("worker") == 0
        assert events == ["augustus"]
        assert run("collect") == 0
        assert events == ["augustus", "plot", "qc"]
        manifest = json.loads((root / "manifests/04_prediction.json").read_text())
        assert manifest["status"] == "completed"
        assert manifest["summary"]["final_HD"] == 1
        assert manifest["summary"]["plots_generated"] == 1
        assert manifest["summary"]["selected_candidates"] == 1
        assert manifest["summary"]["candidates_with_augustus_prediction"] == 1
        assert manifest["inputs"]["softmask_manifest"]["sha256"]
        assert (root / "qc/04_prediction/full_hd1_hd2_scores.png").is_file()
        assert (root / "qc/04_prediction/protein_length_by_hd_class.pdf").is_file()
        assert (root / "qc/04_prediction/candidate_prediction_recovery.png").is_file()
        assert (root / "summaries/candidate_prediction_qc.tsv").is_file()
        for entry in manifest["outputs"]["required_files"]:
            assert sha256_file(root / entry["path"]) == entry["sha256"]
    finally:
        fixture.tearDown()


def test_shell_manifest_summary(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"summary": {"augustus_predictions": 3, "HD_unk": 1}}))
    script = ROOT / "scripts/hd_gene_prediction/slurm_common.sh"
    result = subprocess.run(["bash", "-c", 'source "$1"; HD_STAGE_MANIFEST="$2"; hd_print_manifest_summary',
                             "test", str(script), str(manifest)], text=True, capture_output=True, check=True)
    assert "Predictions produced: 3" in result.stdout
    assert "Candidates unresolved: 1" in result.stdout
    assert result.stderr == ""


def test_miniprot_array_collects_without_reexecuting_or_accepting_missing_tasks(tmp_path, monkeypatch):
    stage = miniprot_fixture.STAGE
    root = tmp_path / "hd_gene_prediction"
    regions = tmp_path / "regions.fasta"
    regions.write_text(">c1 sample=S locus=mat_Aa\nATGATG\n>c2 sample=S locus=mat_Ab\nATGATGATG\n")
    queries = tmp_path / "query.faa"
    queries.write_text(">q\nMMM\n")
    cfg = copy.deepcopy(stage.DEFAULT_CONFIG)
    cfg["pipeline"]["output_root"] = str(root)
    cfg["inputs"].update(fasta_globs=[str(regions)], query_fastas=[str(queries)])
    cfg["execution"]["total_cpus"] = 2
    cfg["array"].update(work_units_per_task=1, max_concurrent_tasks=1, workers_per_task=2)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(stage, "configure_stage_logging", lambda *a, **kw: None)
    monkeypatch.setattr(stage, "discover_executable", lambda *a: Path("/mock/miniprot"))
    monkeypatch.setattr(stage, "executable_version", lambda *a: "test-version")
    commands = []

    def command(argv, stdout, stderr, **kw):
        commands.append(argv)
        stdout.parent.mkdir(parents=True, exist_ok=True)
        stdout.write_text("##gff-version 3\n" if "--gff" in argv else "")
        stderr.write_text("")

    monkeypatch.setattr(stage, "run_subprocess", command)
    plan = tmp_path / "plan.json"

    def run(phase, index=0):
        args = stage.build_parser().parse_args(["--config", str(config), "--phase", phase,
                                                "--array-plan", str(plan),
                                                "--array-index", str(index)])
        return stage.run_stage(config, args)

    assert run("prepare") == 0
    frozen_query = plan.with_suffix(".queries.faa")
    query_hash = sha256_file(frozen_query)
    with pytest.raises(FileExistsError):
        run("prepare")
    assert sha256_file(frozen_query) == query_hash
    assert run("worker", 0) == 0
    with pytest.raises(FileNotFoundError):
        run("collect")
    assert len(commands) == 2
    assert run("worker", 1) == 0
    assert run("collect") == 0
    assert len(commands) == 4  # index + alignment for each record, never collector
    manifest = json.loads((root / "manifests/01_miniprot.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["summary"]["work_units_no_hit"] == 2


def test_production_array_settings_match_docking_style_and_cpu_allocations(monkeypatch):
    from hd_gene_prediction.common.execution import resolve_cpu_allocation

    miniprot = miniprot_fixture.STAGE.load_config(
        ROOT / "configs/hd_gene_prediction/stage_yamls/miniprot.yaml")
    prediction = STAGE.load_config(
        ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml")
    assert miniprot["array"] == {
        "work_units_per_task": 128,
        "max_concurrent_tasks": 4,
        "workers_per_task": 8,
    }
    assert prediction["array"] == {
        "work_units_per_task": 80,
        "max_concurrent_tasks": 6,
        "workers_per_task": 30,
    }
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    miniprot_allocation = resolve_cpu_allocation(
        miniprot["execution"]["total_cpus"],
        miniprot["miniprot"]["threads"],
        miniprot["array"]["workers_per_task"],
        999,
    )
    assert miniprot_allocation.maximum_parallel_work_units == 8
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "20")
    prediction_allocation = resolve_cpu_allocation(
        prediction["execution"]["total_cpus"],
        1,
        prediction["array"]["workers_per_task"],
        999,
    )
    assert prediction_allocation.maximum_parallel_work_units == 20


def test_hd_array_launcher_reads_yaml_without_environment_overrides():
    launcher = (ROOT / "scripts/hd_gene_prediction/submit_array.sh").read_text()
    for key in ("work_units_per_task", "max_concurrent_tasks", "workers_per_task"):
        assert key in launcher
    assert "HD_ARRAY_TASKS" not in launcher
    assert "HD_ARRAY_CONCURRENCY" not in launcher
    assert '"--array=0-$((COUNT - 1))%${CONCURRENCY}"' in launcher


def test_cohort_runs_both_full_models_then_routes_each_class(tmp_path, monkeypatch):
    fixture = prediction_fixture.PredictionStageTests()
    fixture.setUp()
    try:
        cfg = STAGE.load_config(ROOT / "configs/hd_gene_prediction/stage_yamls/prediction.yaml")
        models = STAGE.model_configs(cfg)
        predictions = [fixture.prediction(f"p{i}") for i in range(1, 5)]
        candidates, contexts = {}, {}
        for i, prediction in enumerate(predictions):
            locus = "mat_Aa" if i < 2 else "mat_Ab"
            candidate = dict(fixture.unit.candidates[0], inferred_sublocus=locus, original_sublocus=locus)
            candidates[prediction.prediction_id] = candidate
            contexts[prediction.prediction_id] = replace(fixture.unit, locus=locus, candidates=(candidate,))
        observed = {}

        def hmm(executable, model, fasta, directory, cpu):
            ids = [line[1:] for line in fasta.read_text().splitlines() if line.startswith(">")]
            observed[model.key] = set(ids)
            hits = []
            if model.key.startswith("full_"):
                for protein in ids:
                    preferred = "full_hd1" if protein in {"p1", "p3"} else "full_hd2"
                    score = 100 if model.key == preferred else 10
                    hits.append(HmmHit(protein, model.key, model.key, 1e-30, score, 1e-10, score,
                                       1, 1, 1, 10, 1, 10, 120, 100))
            return ["mock"], hits, {}

        monkeypatch.setattr(STAGE, "run_hmm_model", hmm)
        validations, hits, alerts = STAGE.validate_predictions(
            fixture.unit, predictions, candidates, models, Path("mock"), tmp_path, 1, [],
            context_by_prediction=contexts)
        assert list(observed)[:2] == ["full_hd1", "full_hd2"]
        assert observed["full_hd1"] == observed["full_hd2"] == {"p1", "p2", "p3", "p4"}
        # Both Aa N-terminal profiles scan the full candidate cohort for the
        # new comparison plots; only the class-specific evidence matrix below
        # influences validation.
        assert observed["aa_hd1_nterm"] == {"p1", "p2", "p3", "p4"}
        assert observed["aa_hd2_nterm"] == {"p1", "p2", "p3", "p4"}
        assert observed["degenerate_hd1_homeodomain"] == {"p1"}
        assert observed["homeodomain_kn"] == {"p3", "p4"}
        for key in ("homeodomain_pfam", "homeodomain_smart", "homeodomain_cath", "homeodomain_superfamily"):
            assert observed[key] == {"p2", "p3", "p4"}
        assert [v.validation.final_class for v in validations] == ["AaHD1", "AaHD2", "AbHD1", "AbHD2"]
        assert all(v.validation.validation_status == "PASS_WITH_WARNINGS" for v in validations)
    finally:
        fixture.tearDown()
