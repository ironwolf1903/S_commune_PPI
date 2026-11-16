#!/usr/bin/env python3
"""Stage 00: prepare case-only repeat masks from read-only PI annotations."""
from __future__ import annotations

import argparse
import glob
import hashlib
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hd_gene_prediction.common.config import load_merged_config, resolve_path
from hd_gene_prediction.common.fasta import iter_raw_fasta, parse_header_metadata
from hd_gene_prediction.common.provenance import atomic_write_json, atomic_write_text, sha256_file, utc_timestamp
from hd_gene_prediction.common.logging import configure_stage_logging
from softmask import parse_repeatmasker, softmask, verify_hardmask

DEFAULTS = {"inputs": {"fasta_globs": [], "annotations_root": None}, "output_root": None}


def prepare(config_path: Path, *, dry_run: bool = False) -> Path:
    config = load_merged_config(config_path, DEFAULTS)
    output = resolve_path(config["output_root"], config_path)
    annotations = resolve_path(config["inputs"]["annotations_root"], config_path)
    if output == annotations or output.is_relative_to(annotations):
        raise ValueError("Output must not be inside the PI annotation tree")
    sources = sorted({Path(p).resolve() for pattern in config["inputs"]["fasta_globs"]
                      for p in glob.glob(str(resolve_path(pattern, config_path)))})
    if not sources:
        raise ValueError("No region FASTAs matched")
    configure_stage_logging(output, "00_softmask", "INFO", dry_run=dry_run)
    manifest = {"stage": "00_softmask", "version": 2, "status": "running",
                "started_at": utc_timestamp(), "files": [],
                "policy": "all supplied RepeatMasker intervals; case-only masking; original gaps preserved"}
    destination = output / "manifest.json"
    if not dry_run:
        atomic_write_json(destination, manifest)
    def entry(path):
        return {"path": str(path), "sha256": sha256_file(path)}
    destinations = set()
    for source in sources:
        originals = list(iter_raw_fasta(source))
        metadata = [parse_header_metadata(h)[1] for _, h, _ in originals]
        identities = {(m.get("sample"), m.get("locus")) for m in metadata}
        if len(identities) != 1:
            raise ValueError(f"Mixed sample/locus FASTA: {source}")
        sample, locus = identities.pop()
        if not sample or locus not in {"mat_Aa", "mat_Ab"} or Path(sample).name != sample:
            raise ValueError(f"Invalid sample/locus metadata: {source}")
        report = annotations / locus / sample / f"{sample}.fasta.out"
        hardmasked = report.with_suffix(".masked")
        verify_hardmask(originals, list(iter_raw_fasta(hardmasked)))
        lengths = {h.split()[0]: len(s) for _, h, s in originals}
        if len(lengths) != len(originals):
            raise ValueError(f"RepeatMasker mapping requires unique record IDs: {source}")
        repeats = parse_repeatmasker(report, lengths)
        target = output / locus / source.name
        if not target.parent.resolve().is_relative_to(output):
            raise ValueError("Softmask destination follows a directory symlink outside its output root")
        if target.resolve() == source or target in destinations:
            raise ValueError("Softmask destination collides with source or another output")
        destinations.add(target)
        lines, record_info = [], []
        for index, header, sequence in originals:
            record = header.split()[0]
            masked = softmask(sequence, [r for r in repeats if r.record == record])
            assert masked.upper() == sequence.upper()
            lines.append(">" + header)
            lines.extend(masked[i:i+80] for i in range(0, len(masked), 80))
            record_info.append({"index": index, "record": record, "length": len(sequence),
                                "sequence_sha256": hashlib.sha256(sequence.upper().encode()).hexdigest(),
                                "softmasked_bases": sum(c in "acgt" for c in masked)})
        info = {"source": entry(source), "annotations": entry(report),
                "hardmasked": entry(hardmasked), "records": record_info,
                "repeats": [asdict(r) for r in repeats]}
        if not dry_run:
            atomic_write_text(target, "\n".join(lines) + "\n")
            info["output"] = entry(target)
        manifest["files"].append(info)
    manifest.update(status="completed", completed_at=utc_timestamp(),
                    config={"path": str(config_path), "sha256": sha256_file(config_path)},
                    summary={"files": len(sources), "records": sum(len(f["records"]) for f in manifest["files"])})
    if not dry_run:
        atomic_write_json(destination, manifest)
    logging.info("Stage 00 %s: %s; output=%s", "validation" if dry_run else "completed", manifest["summary"], output)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    prepare(args.config.resolve(), dry_run=args.dry_run)
