"""Explicit evidence and categorical biological rules for stage 03 analysis."""
from collections import defaultdict
import re
from ..core.common import manifest, pair_id, proteins, read_tsv, write_tsv


def hd_family(value):
    match = re.fullmatch(r"(HD[12])(?:\.\d+)?", value.upper())
    return match.group(1) if match else ""


def infer_label(a, b, settings, allele_hd_families=None):
    allele_hd_families = allele_hd_families or {}
    same_locus = bool(a["sublocus"] and b["sublocus"] and a["sublocus"] == b["sublocus"])
    same_allele = same_locus and bool(a["allele"] and b["allele"] and a["allele"] == b["allele"])
    ha, hb = hd_family(a["hd_type"]), hd_family(b["hd_type"])
    conditions = {
        "same_hd_type_negative": bool(ha and hb and ha == hb),
        "same_allele_negative": same_allele,
        "cross_sublocus_negative": bool(a["sublocus"] and b["sublocus"] and not same_locus),
        "singleton_allele_opposite_hd_positive": bool(
            ha and hb and ha != hb and same_locus and a["allele"] and b["allele"] and
            not same_allele and a["protein_id"] != b["protein_id"] and
            (len(allele_hd_families.get((a["sublocus"], a["allele"]), set())) == 1 or
             len(allele_hd_families.get((b["sublocus"], b["allele"]), set())) == 1)),
        "nonself_opposite_hd_positive": bool(ha and hb and ha != hb and same_locus and
                                              a["allele"] and b["allele"] and not same_allele and
                                              a["protein_id"] != b["protein_id"]),
    }
    for name in settings["rule_order"]:
        if name not in conditions:
            raise ValueError(f"Unrecognized labeling rule {name}")
        rule = settings["rules"][name]
        if rule["enabled"] and conditions[name]:
            return {"label": "positive" if name.endswith("positive") else "negative",
                    "label_source": "rule:" + name, "label_confidence": 1.0,
                    "label_kind": "inferred_rule"}
    return {"label": "unknown", "label_source": "unlabeled", "label_confidence": "", "label_kind": "unknown"}


def label_pairs(metadata, pairs, explicit, settings):
    allele_hd_families = defaultdict(set)
    for row in metadata.values():
        family = hd_family(row["hd_type"])
        if row["sublocus"] and row["allele"] and family:
            allele_hd_families[(row["sublocus"], row["allele"])].add(family)
    overrides = {}
    for row in explicit:
        a, b = row["protein_a"], row["protein_b"]
        if a not in metadata or b not in metadata:
            raise ValueError(f"Explicit interaction references missing protein: {a}, {b}")
        pid = pair_id(a, b)
        if pid in overrides:
            raise ValueError(f"Duplicate unordered explicit interaction: {a}, {b}")
        if row["label"] not in {"positive", "negative", "unknown"}:
            raise ValueError("Explicit labels must be positive, negative or unknown")
        confidence = float(row["confidence"])
        if not 0 <= confidence <= 1 or not row["source"].strip():
            raise ValueError("Explicit labels need confidence in [0,1] and a source")
        overrides[pid] = {"label": row["label"], "label_source": "explicit:" + row["source"],
                          "label_confidence": confidence, "label_kind": "explicit",
                          "label_notes": row.get("notes", "")}
    result = []
    for pair in pairs:
        a, b = metadata[pair["protein_a"]], metadata[pair["protein_b"]]
        inferred = infer_label(a, b, settings, allele_hd_families)
        label = overrides.get(pair["pair_id"], inferred)
        result.append({"pair_id": pair["pair_id"], "protein_a": pair["protein_a"],
                       "protein_b": pair["protein_b"], **label,
                       "known_label": label["label"] if label["label_kind"] == "explicit" else "unknown",
                       "training_label": label["label"],
                       "inferred_label": inferred["label"], "inferred_label_source": inferred["label_source"]})
    return result


def generate_labels(config, out):
    metadata, rows = proteins(config), manifest(config)
    settings = config["03_analysis"]["labels"]
    if set(settings["rule_order"]) != set(settings["rules"]):
        raise ValueError("rule_order must contain every configured rule exactly once")
    if any(type(rule.get("enabled")) is not bool for rule in settings["rules"].values()):
        raise ValueError("Each inferred rule requires an enabled boolean; inferred confidence is always 1.0")
    explicit = read_tsv(config.inputs["known_interactions"],
                        ["protein_a", "protein_b", "label", "source", "confidence"])
    labels = label_pairs(metadata, rows, explicit, settings)
    write_tsv(out / "labels.tsv", labels)
    return labels
