"""Monomer coordinate validation and sequence-matched structural comparisons."""
import io

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1


def read_chains(cif_text):
    structure = MMCIFParser(QUIET=True).get_structure("protein", io.StringIO(cif_text))
    models = list(structure)
    if len(models) != 1:
        raise ValueError("Expected exactly one model in mmCIF")
    chains = [(c.id, [r for r in c.get_residues() if r.id[0] == " "]) for c in models[0]]
    return [(name, *_residue_arrays(residues)) for name, residues in chains if residues]


def _residue_arrays(residues):
    sequence = "".join(seq1(r.resname, undef_code="X") for r in residues)
    if any("CA" not in r for r in residues):
        raise ValueError("Missing CA atoms")
    ca = np.asarray([r["CA"].coord for r in residues], dtype=np.float64)
    plddt = np.asarray([np.mean([a.bfactor for a in r]) for r in residues])
    if not np.isfinite(ca).all() or not np.isfinite(plddt).all() or (
        plddt.min() < 0 or plddt.max() > 100
    ):
        raise ValueError("Invalid coordinates or mmCIF pLDDT scale")
    return sequence, ca, plddt


def read_structure(cif_text):
    chains = read_chains(cif_text)
    if len(chains) != 1:
        raise ValueError("Expected exactly one protein chain")
    return chains[0][1:]


def confidence_metrics(plddt, pae, low=70, very_low=50):
    plddt, pae = np.asarray(plddt), np.asarray(pae)
    n = len(plddt)
    if pae.shape != (n, n) or not np.isfinite(pae).all() or (pae < 0).any():
        raise ValueError("PAE must be a finite nonnegative residue-by-residue matrix")
    return {
        "mean_plddt": float(plddt.mean()), "median_plddt": float(np.median(plddt)),
        "fraction_below_low": float(np.mean(plddt < low)),
        "fraction_below_very_low": float(np.mean(plddt < very_low)),
        "mean_offdiagonal_pae": float(pae[~np.eye(n, dtype=bool)].mean()) if n > 1 else 0.0,
    }


def ca_geometry(ca):
    from scipy.spatial.distance import pdist, squareform
    distance = squareform(pdist(ca))
    return {
        "ca_chain_breaks_over_4_5A": int(np.sum(np.linalg.norm(np.diff(ca, axis=0), axis=1) > 4.5)),
        "nonadjacent_ca_pairs_under_3A": int(np.sum(np.triu(distance < 3, k=2))),
    }


def matched_slice(full_sequence, af3_sequence):
    """Require an exact, unique contiguous match; never align unrelated IDs."""
    start = full_sequence.find(af3_sequence)
    if start < 0 or full_sequence.find(af3_sequence, start + 1) >= 0:
        raise ValueError("AF3 sequence is not a unique exact contiguous region of ESMFold2 input")
    return slice(start, start + len(af3_sequence))


def superposed_rmsd(first, second):
    """CA RMSD after least-squares rigid superposition (not a docking score)."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or len(first) < 3:
        raise ValueError("At least three matched CA positions are required")
    a, b = first - first.mean(0), second - second.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    aligned = a @ (u @ correction @ vt)
    return float(np.sqrt(np.mean(np.sum((aligned - b) ** 2, axis=1))))
