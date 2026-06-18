
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

HEADER_RE = re.compile(
    r"^(?P<locus>A[ab])(?P<allele>\d+)(?P<hd>HD[12](?:\.\d+)?|UNKNOWN_HD)_(?:(?P<var>Var\d+)_)?(?P<cluster>C\d{3,}(?:\.\d+)?)_(?P<rest>.+)$"
)

@dataclass(frozen=True)
class Protein:
    pid: str              # full FASTA header, without '>'
    locus: str            # Aa or Ab
    allele: str           # e.g. 1, 10
    allele_id: str        # e.g. Aa1, Ab10
    hd_slot: str          # HD1, HD1.1, HD2.2
    hd_class: str         # HD1 or HD2
    variant: str          # VarX or NA
    cluster: str          # Cxxx
    rest: str
    seq: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build an A-locus training interaction matrix from renamed A-alpha/A-beta FASTAs. "
            "Labels: 1 known/singleton-supported, 0 hard negative, TBP to be predicted."
        )
    )
    p.add_argument("--a-alpha-fasta", required=True, help="Curated renamed A-alpha FASTA")
    p.add_argument("--a-beta-fasta", required=True, help="Curated renamed A-beta FASTA")
    p.add_argument("--known-interactions", default=None, help="Optional TSV of literature-known interactions")
    p.add_argument("--long-out", required=True, help="Output long-form pair table TSV")
    p.add_argument("--matrix-out", default=None, help="Optional square matrix TSV with labels")
    p.add_argument("--protein-map-out", default=None, help="Optional parsed protein metadata TSV")
    p.add_argument("--include-self", action="store_true", help="Include diagonal self pairs in long table; matrix always contains diagonal")
    p.add_argument("--no-singleton-rule", action="store_true", help="Disable singleton-allele positive rule")
    p.add_argument("--unknown-label", default="TBP", help="Label for to-be-predicted pairs, default TBP")
    return p.parse_args()


def read_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    header: Optional[str] = None
    chunks: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip()
                chunks = []
            else:
                if header is None:
                    raise ValueError(f"Sequence before first FASTA header in {path} line {line_num}")
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def parse_header(header: str, seq: str) -> Protein:
    m = HEADER_RE.match(header)
    if not m:
        raise ValueError(
            "Could not parse renamed FASTA header. Expected format like "
            "Aa1HD2_Var10_C005_... or Ab10HD1.1_Var1_C001_...\n"
            f"Header: {header}"
        )
    locus = m.group("locus")
    allele = m.group("allele")
    hd_slot = m.group("hd")
    hd_class = "UNKNOWN" if hd_slot == "UNKNOWN_HD" else hd_slot.split(".", 1)[0]
    return Protein(
        pid=header,
        locus=locus,
        allele=allele,
        allele_id=f"{locus}{allele}",
        hd_slot=hd_slot,
        hd_class=hd_class,
        variant=m.group("var") or "NA",
        cluster=m.group("cluster"),
        rest=m.group("rest"),
        seq=seq,
    )


def load_proteins(paths: List[Path]) -> List[Protein]:
    proteins: List[Protein] = []
    seen = set()
    for path in paths:
        for header, seq in read_fasta(path):
            if header in seen:
                raise ValueError(f"Duplicate FASTA header across inputs: {header}")
            seen.add(header)
            proteins.append(parse_header(header, seq))
    return proteins


def norm_locus(x: str) -> str:
    x = str(x).strip()
    low = x.lower().replace("-", "").replace("_", "")
    if low in {"aa", "aalpha", "aα"}:
        return "Aa"
    if low in {"ab", "abeta", "aβ"}:
        return "Ab"
    return x


def norm_hd(x: str) -> str:
    x = str(x).strip().upper()
    if x.startswith("HD1"):
        return "HD1"
    if x.startswith("HD2"):
        return "HD2"
    return x


def load_known(path: Optional[Path]) -> Dict[Tuple[str, str], Tuple[str, str, str]]:
    """
    Returns pair_key -> (label, label_type, evidence).

    Supported TSV formats:
    1) Protein-level:
       protein_a protein_b label evidence
    2) Biological selector:
       locus_a allele_a hd_a locus_b allele_b hd_b label evidence
       where locus is Aa/Ab, allele is integer/string, hd is HD1/HD2.
       These are matched later via selector keys stored as e.g. Aa|3|HD1.
    """
    known: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
    if path is None:
        return known
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            return known
        fields = {f.strip() for f in reader.fieldnames}
        for row in reader:
            label = str(row.get("label", "1")).strip()
            evidence = str(row.get("evidence", "known_interaction")).strip() or "known_interaction"
            label_type = str(row.get("label_type", "literature_known" if label == "1" else "literature_negative")).strip()

            if {"protein_a", "protein_b"}.issubset(fields):
                a = row["protein_a"].strip()
                b = row["protein_b"].strip()
                known[tuple(sorted((a, b)))] = (label, label_type, evidence)
            elif {"locus_a", "allele_a", "hd_a", "locus_b", "allele_b", "hd_b"}.issubset(fields):
                a = f"{norm_locus(row['locus_a'])}|{row['allele_a'].strip()}|{norm_hd(row['hd_a'])}"
                b = f"{norm_locus(row['locus_b'])}|{row['allele_b'].strip()}|{norm_hd(row['hd_b'])}"
                known[tuple(sorted((a, b)))] = (label, label_type, evidence)
            else:
                raise ValueError(
                    "Known interactions TSV must contain either columns "
                    "protein_a, protein_b, label, evidence OR "
                    "locus_a, allele_a, hd_a, locus_b, allele_b, hd_b, label, evidence"
                )
    return known


def is_singleton_positive(a: Protein, b: Protein, allele_slots: Dict[str, set]) -> bool:
    if a.locus != b.locus:
        return False
    if a.allele_id == b.allele_id:
        return False
    if a.hd_class == b.hd_class:
        return False

    slots_a = allele_slots.get(a.allele_id, set())
    slots_b = allele_slots.get(b.allele_id, set())

    # Singleton means the allele has only one HD slot represented in the FASTA,
    # even if several _VarX_ sequence variants support that same slot.
    if len(slots_a) == 1 and a.hd_class != b.hd_class:
        return True
    if len(slots_b) == 1 and a.hd_class != b.hd_class:
        return True
    return False


def selector_key(p: Protein) -> str:
    return f"{p.locus}|{p.allele}|{p.hd_class}"


def decide_label(
    a: Protein,
    b: Protein,
    known: Dict[Tuple[str, str], Tuple[str, str, str]],
    allele_slots: Dict[str, set],
    unknown_label: str,
    singleton_rule: bool,
) -> Tuple[str, str, str]:
    # Known protein-level exact override.
    protein_key = tuple(sorted((a.pid, b.pid)))
    if protein_key in known:
        return known[protein_key]

    # Known biological selector override, e.g. Aa3HD1 x Aa4HD2.
    bio_key = tuple(sorted((selector_key(a), selector_key(b))))
    if bio_key in known:
        return known[bio_key]

    if a.pid == b.pid:
        return "0", "self_same_protein", "diagonal_self"

    if a.hd_class == "UNKNOWN" or b.hd_class == "UNKNOWN":
        return "EXCLUDE", "unknown_hd_assignment", "HD class could not be parsed/assigned"

    if a.locus != b.locus:
        return "0", "cross_sublocus_negative", "Aa_vs_Ab_not_predicted"

    if a.hd_class == b.hd_class:
        return "0", "same_hd_class_negative", "HD1_HD1_or_HD2_HD2"

    if a.allele_id == b.allele_id:
        return "0", "same_allele_self_negative", "same_operational_allele"

    if singleton_rule and is_singleton_positive(a, b, allele_slots):
        return "1", "singleton_rule_positive", "single_HD_gene_allele_expected_to_interact_with_opposite_HD_nonself"

    return unknown_label, "to_be_predicted", "valid_nonself_opposite_HD_no_known_label"


def write_protein_map(proteins: List[Protein], path: Path) -> None:
    fields = ["protein_id", "locus", "allele", "allele_id", "hd_slot", "hd_class", "variant", "cluster", "length"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for p in proteins:
            writer.writerow({
                "protein_id": p.pid,
                "locus": p.locus,
                "allele": p.allele,
                "allele_id": p.allele_id,
                "hd_slot": p.hd_slot,
                "hd_class": p.hd_class,
                "variant": p.variant,
                "cluster": p.cluster,
                "length": len(p.seq),
            })


def main() -> None:
    args = parse_args()
    proteins = load_proteins([Path(args.a_alpha_fasta), Path(args.a_beta_fasta)])
    proteins = sorted(proteins, key=lambda p: (p.locus, int(p.allele) if p.allele.isdigit() else p.allele, p.hd_class, p.hd_slot, p.cluster, p.variant, p.pid))
    known = load_known(Path(args.known_interactions) if args.known_interactions else None)

    allele_slots: Dict[str, set] = {}
    for p in proteins:
        allele_slots.setdefault(p.allele_id, set()).add(p.hd_slot)

    long_fields = [
        "protein_a", "protein_b",
        "locus_a", "locus_b", "allele_a", "allele_b", "allele_id_a", "allele_id_b",
        "hd_slot_a", "hd_slot_b", "hd_class_a", "hd_class_b",
        "variant_a", "variant_b", "cluster_a", "cluster_b",
        "label", "label_type", "evidence",
    ]

    pair_rows: List[Dict[str, str]] = []
    labels_for_matrix: Dict[Tuple[str, str], str] = {}

    pair_iter = combinations_with_replacement(proteins, 2) if args.include_self else ((a, b) for i, a in enumerate(proteins) for b in proteins[i+1:])

    for a, b in pair_iter:
        label, label_type, evidence = decide_label(
            a, b, known, allele_slots, args.unknown_label, singleton_rule=not args.no_singleton_rule
        )
        labels_for_matrix[(a.pid, b.pid)] = label
        labels_for_matrix[(b.pid, a.pid)] = label
        pair_rows.append({
            "protein_a": a.pid,
            "protein_b": b.pid,
            "locus_a": a.locus,
            "locus_b": b.locus,
            "allele_a": a.allele,
            "allele_b": b.allele,
            "allele_id_a": a.allele_id,
            "allele_id_b": b.allele_id,
            "hd_slot_a": a.hd_slot,
            "hd_slot_b": b.hd_slot,
            "hd_class_a": a.hd_class,
            "hd_class_b": b.hd_class,
            "variant_a": a.variant,
            "variant_b": b.variant,
            "cluster_a": a.cluster,
            "cluster_b": b.cluster,
            "label": label,
            "label_type": label_type,
            "evidence": evidence,
        })

    out_long = Path(args.long_out)
    out_long.parent.mkdir(parents=True, exist_ok=True)
    with out_long.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(pair_rows)

    if args.matrix_out:
        out_matrix = Path(args.matrix_out)
        out_matrix.parent.mkdir(parents=True, exist_ok=True)
        ids = [p.pid for p in proteins]
        with out_matrix.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["protein"] + ids)
            for row_id in ids:
                row = [row_id]
                for col_id in ids:
                    if row_id == col_id:
                        row.append("0")
                    else:
                        row.append(labels_for_matrix.get((row_id, col_id), args.unknown_label))
                writer.writerow(row)

    if args.protein_map_out:
        write_protein_map(proteins, Path(args.protein_map_out))

    counts: Dict[str, int] = {}
    for r in pair_rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1

    print("=" * 80)
    print("A-LOCUS TRAINING MATRIX SUMMARY")
    print("=" * 80)
    print(f"Proteins parsed:                 {len(proteins)}")
    print(f"Long-form pairs written:         {len(pair_rows)}")
    print(f"Known overrides loaded:          {len(known)}")
    print(f"Singleton rule enabled:          {not args.no_singleton_rule}")
    print("Label counts:")
    for label, n in sorted(counts.items(), key=lambda x: x[0]):
        print(f"  {label}: {n}")
    print(f"Long-form table:                 {args.long_out}")
    if args.matrix_out:
        print(f"Square matrix:                   {args.matrix_out}")
    if args.protein_map_out:
        print(f"Protein map:                     {args.protein_map_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
