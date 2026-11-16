"""Stage 03: labeled docking metrics, plots, and report (no prediction)."""
from ..core.common import run_stage
from .docking import require_docking_collection
from .labels import generate_labels
from .plots import run_docking_plots
from .reports import assemble_docking, write_docking_reports


def run_analysis(config, force=False):
    inputs = [require_docking_collection(config), config.inputs["proteins"],
              config.inputs["known_interactions"]]

    def work(out):
        rows = assemble_docking(config)
        labels = generate_labels(config, out / "tables")
        by_pair = {row["pair_id"]: row for row in labels}
        for row in rows:
            row.update({key: value for key, value in by_pair[row["pair_id"]].items()
                        if key not in {"pair_id", "protein_a", "protein_b"}})
        plot_artifacts = run_docking_plots(config, out, rows)
        report_artifacts = write_docking_reports(out, rows)
        return list(dict.fromkeys([out / "tables/labels.tsv", *plot_artifacts, *report_artifacts]))

    run_stage(config, "03_analysis", inputs, work, force=force)
