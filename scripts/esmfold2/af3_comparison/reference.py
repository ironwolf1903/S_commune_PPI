import hashlib
import json
from pathlib import Path
from ..common import file_sha
from ..structures import matched_slice, read_structure, superposed_rmsd


def compare_reference(target, esm_cif, submitted, af3_root):
    row = {"protein_id": target["protein_id"], "status": "skipped", "reason": ""}
    if not target["af3_reference"]:
        row["reason"] = "not_a_reference_control"
        return row
    original = submitted.get(target["protein_id"])
    if original is None or original.get("build_status") != "success":
        row["reason"] = "not_in_successful_af3_submission"
        return row
    try:
        job = original["af3_job_name"]
        if Path(job).name != job:
            raise ValueError("Unsafe AF3 job name")
        af3_cif = Path(af3_root) / job / f"{job}_model.cif"
        data = json.loads(Path(original["raw_json_path"]).read_text())
        sequences = data["sequences"]
        if len(sequences) != 1:
            raise ValueError("AF3 submission is not monomeric")
        submitted_sequence = sequences[0]["protein"]["sequence"]
        if original["sequence_sha256"] != hashlib.sha256(
            submitted_sequence.encode()
        ).hexdigest():
            raise ValueError("AF3 submitted sequence hash mismatch")
        af3_seq, af3_ca, af3_plddt = read_structure(af3_cif.read_text())
        if af3_seq != submitted_sequence:
            raise ValueError("AF3 structure does not match its submission")
        esm_seq, esm_ca, esm_plddt = read_structure(Path(esm_cif).read_text())
        if esm_seq != target["sequence"]:
            raise ValueError("ESMFold2 structure does not match its submission")
        match = matched_slice(esm_seq, af3_seq)
        row.update({
            "status": "compared", "matched_start": match.start + 1, "matched_end": match.stop,
            "matched_residues": len(af3_seq),
            "ca_rmsd_A": superposed_rmsd(esm_ca[match], af3_ca),
            "esm_mean_plddt_matched": float(esm_plddt[match].mean()),
            "af3_mean_plddt_matched": float(af3_plddt.mean()),
            "esm_cif_sha256": file_sha(esm_cif), "af3_cif_sha256": file_sha(af3_cif),
            "af3_cif": str(af3_cif),
        })
    except (OSError, KeyError, ValueError) as exc:
        row["reason"] = str(exc)
    return row
