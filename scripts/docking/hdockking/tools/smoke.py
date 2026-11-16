"""A real, small two-protein smoke run isolated from the production matrix."""
import argparse
import copy
import math
from pathlib import Path
import yaml

from ..core.common import Config, STAGES, proteins, read_tsv, write_tsv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/docking/hdockking/pipeline.yaml")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    source = Config(args.config)
    metadata = proteins(source)
    preferred = ["Aa3_HD1_ref_uniprot_Z3_Sc1-71_P37937",
                 "Aa1_HD2_ref_uniprot_Y1_Sc9-1_P37936Y1"]
    if not all(pid in metadata for pid in preferred):
        preferred = sorted(metadata)[:2]
    if len(preferred) != 2:
        raise ValueError("Smoke test requires at least two proteins")
    root = source.root / ("smoke_test_quick" if args.quick else "smoke_test")
    config_dir = root / "config"
    stage_dir = config_dir / "stage_yamls"
    stage_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(config_dir / "proteins.tsv", [metadata[pid] for pid in preferred])
    write_tsv(config_dir / "known_interactions.tsv", [],
              ["protein_a", "protein_b", "label", "source", "confidence"])
    root_doc = yaml.safe_load(source.path.read_text())
    root_doc.update(output_root=str(root / "results"),
                    inputs={"proteins": str(config_dir / "proteins.tsv"),
                            "known_interactions": str(config_dir / "known_interactions.tsv"),
                            "pesto": str(source.inputs["pesto"]),
                            "dssp": str(source.inputs["dssp"])})
    for stage in STAGES:
        document = yaml.safe_load(source.stage_files[stage].read_text())
        if stage == "02_docking":
            settings = document["settings"]
            settings["general"]["ncores"] = 2
            settings["pair_workers"] = 1
            settings["cleanup"]["retain_top_models"] = 1
            for module in settings["modules"]:
                if module["name"] == "rigidbody":
                    module["params"]["sampling"] = 1 if args.quick else 4
                if module["name"] == "seletop":
                    module["params"]["select"] = 1 if args.quick else 2
                if module["name"] == "clustfcc":
                    module["params"]["min_population"] = 1
                if args.quick and module["name"] == "flexref":
                    module["params"].update(nemsteps=50, mdsteps_rigid=50, mdsteps_cool1=50,
                                             mdsteps_cool2=50, mdsteps_cool3=50)
                if args.quick and module["name"] == "emref":
                    module["params"]["nemsteps"] = 50
            settings["scoring"]["top_models"] = 2
            settings["affinity"]["top_n"] = 2
        if stage == "03_analysis":
            document["settings"]["formats"] = ["png"]
        path = stage_dir / f"{stage}.yaml"
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        root_doc["stage_yamls"][stage] = str(path)
    path = config_dir / "pipeline.yaml"
    path.write_text(yaml.safe_dump(root_doc, sort_keys=False))
    config = Config(path)
    from ..stages.preprocessing import run_preprocessing
    from ..stages.docking import collect_docking, run_docking
    from ..stages.analysis import run_analysis
    run_preprocessing(config)
    run_docking(config, index=1)
    collect_docking(config)
    run_analysis(config)
    rows = read_tsv(config.stage("03_analysis") / "tables/pair_metrics.tsv")
    measured = [row for row in rows if row["protein_a"] != row["protein_b"]]
    assert len(measured) == 1 and measured[0]["docking_status"] == "completed"
    assert measured[0]["affinity_status"] == "completed"
    assert math.isfinite(float(measured[0]["delta_g_median"]))
    expected = -float(measured[0]["delta_g_median"]) * 4184 / (8.31446261815324 * 298.15 * math.log(10))
    assert math.isclose(float(measured[0]["pkd_median"]), expected)
    print(f"REAL HADDOCK/PRODIGY SMOKE PASSED: {config.stage('03_analysis') / 'tables/pair_metrics.tsv'}", flush=True)


if __name__ == "__main__":
    main()
