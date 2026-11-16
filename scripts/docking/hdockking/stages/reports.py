"""Master pair assembly and deterministic stage-03 report layout."""
from collections import Counter

from ..core.common import atomic_text, manifest, proteins, read_json, read_tsv, write_json, write_tsv


def merge_table(rows, path):
    table = read_tsv(path, ["pair_id"])
    seen = set()
    for row in table:
        pid = row["pair_id"]
        if pid in seen or pid not in rows:
            raise ValueError(f"Duplicate/unrecognized pair_id {pid} in {path}")
        seen.add(pid)
        overlap = set(row) & set(rows[pid]) - {"pair_id"}
        conflicts = {key for key in overlap if str(row[key]) != str(rows[pid][key])}
        if conflicts:
            raise ValueError(f"Column collision {conflicts} in {path}")
        rows[pid].update({key: value for key, value in row.items() if key not in overlap})


def assemble_docking(config):
    metadata = proteins(config)
    rows = {row["pair_id"]: dict(row) for row in manifest(config)}
    for row in rows.values():
        for side in ["a", "b"]:
            for key, value in metadata[row["protein_" + side]].items():
                if key != "protein_id":
                    row[f"{key}_{side}"] = value
        status_path = config.stage("02_docking") / row["pair_id"] / "status.json"
        row["pair_transaction_status"] = (read_json(status_path).get("status") if status_path.exists()
                                          else "not_started")
        row["same_allele"] = bool(row["allele_a"] and row["allele_a"] == row["allele_b"] and
                                  row["sublocus_a"] and row["sublocus_a"] == row["sublocus_b"])
    merge_table(rows, config.stage("02_docking") / "pair_metrics.tsv")
    for row in rows.values():
        if row.get("docking_status"):
            row["pair_transaction_status"] = row["docking_status"]
    return list(rows.values())


def write_docking_reports(out, rows):
    tables = out / "tables"
    reports = out / "reports"
    write_tsv(tables / "pair_metrics.tsv", rows)
    counts = {key: dict(Counter(str(r.get(key, "missing")) for r in rows))
              for key in ["docking_status", "scoring_status", "affinity_status", "label",
                          "known_label", "label_kind"]}
    write_json(reports / "summary.json", {"pair_count": len(rows), "counts": counts})
    lines = ["# HADDOCK3 labeled docking analysis", "",
             f"Unordered pairs (including diagonal): {len(rows)}", "",
             "`tables/pair_metrics.tsv` contains metadata, explicit and rule-inferred labels, docking, cluster, contact, and affinity metrics.", "",
             "This stage performs descriptive analysis only. It does not fit a classifier or assign predictions.", "",
             "AIR violation counts are all-atom r^-6 geometry checks rather than CNS restraint energies.", ""]
    lines.extend(f"- {key}: {values}" for key, values in counts.items())
    atomic_text(reports / "report.md", "\n".join(lines) + "\n")
    atomic_text(reports / "README.md",
                "# Stage 03 output layout\n\n"
                "- `../tables/`: pair metrics, labels, plot indexes, and derived audit tables.\n"
                "- `../plots/heatmaps/`: interaction matrices.\n"
                "- `../plots/distributions/`: label-aware categorical distributions.\n"
                "- `../plots/relationships/`: metric-vs-metric plots colored by label evidence.\n"
                "- `../plots/convergence/`: cluster size and convergence plots.\n"
                "- `../plots/contacts/`: optional per-pair contact-frequency plots.\n"
                "- `../plots/self_nonself/`: affinity differences relative to self docking.\n"
                "- `summary.json` and `report.md`: run-level summaries.\n\n"
                "Green marks positives, red marks negatives, and gray marks unknowns. "
                "Explicit evidence uses circles; inferred rules use triangles; diamonds mean explicit evidence also supported by a rule.\n")
    return [tables / "pair_metrics.tsv", reports / "summary.json", reports / "report.md",
            reports / "README.md"]
